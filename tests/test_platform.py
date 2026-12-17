"""Comprehensive end-to-end pytest suite covering Auth, DB, PDFs, RAG, APIs, Email Notifications, Admin Dashboard, and UI."""

import io
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Redirect SQLite DB, uploads, and ChromaDB into tmp_path for clean test isolation."""
    db_file = tmp_path / "test_tracker.db"
    monkeypatch.setattr("config.DATA_DIR", tmp_path)
    monkeypatch.setattr("config.UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr("config.CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr("config.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("services.pdf_service.UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr("services.rag_service.CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr("knowledge_graph.OUTPUTS_DIR", tmp_path / "outputs")

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import database.db as db_mod

    test_engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    test_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, expire_on_commit=False)
    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", test_session_local)

    db_mod.init_db()
    yield


def _make_sample_pdf_bytes(lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setTitle("Knowledge Graph Gap Analysis Study")
    c.setAuthor("Alice Researcher, Bob Scientist")
    y = 780
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.showPage()
    c.save()
    return buf.getvalue()


def test_database_tables_health_and_url_normalization():
    from sqlalchemy import inspect
    import database.db as db_mod
    from config import normalize_database_url

    assert normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg2://u:p@host:5432/db"
    assert normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg2://u:p@host:5432/db"

    ok, detail = db_mod.check_db_health()
    assert ok is True and "sqlite" in detail.lower()

    tables = set(inspect(db_mod.engine).get_table_names())
    required_tables = {
        "Users",
        "User_Sessions",
        "Research_Papers",
        "Paper_Authors",
        "Paper_Categories",
        "Uploaded_Papers",
        "Uploaded_Files",
        "Research_Summaries",
        "Research_Keywords",
        "Research_Trends",
        "Search_History",
        "User_Activity_Logs",
        "Chat_History",
        "Notifications",
    }
    assert required_tables.issubset(tables)


def test_auth_registration_login_refresh_logout_and_reset():
    from services.auth_service import (
        authenticate_user,
        create_password_reset_token,
        logout_user,
        register_user,
        reset_password_with_token,
        verify_remember_token,
    )
    from services.notification_service import get_admin_activity_logs

    # 1. Register new user with mixed-case email -> normalized lowercase
    ok, _, u1 = register_user("Alice Researcher", "  Alice@Example.COM ", "alice_r", "Pass1234", "Pass1234")
    assert ok is True
    assert u1.email == "alice@example.com"
    assert u1.password_hash != "Pass1234"
    assert u1.password_hash.startswith("$2")

    # 2. Duplicate registration blocked (case-insensitive)
    ok_dup, msg_dup, _ = register_user("Alice Two", "alice@example.com", "alice_2", "Pass1234", "Pass1234")
    assert ok_dup is False and "already exists" in msg_dup.lower()

    # 3. Login with wrong password fails & logs failed attempt
    ok_bad, _, _, _ = authenticate_user("Alice@Example.COM", "WrongPass99", remember_me=False)
    assert ok_bad is False

    # 4. Login with correct credentials creates persistent User_Sessions token (survives refresh)
    ok_login, _, logged_user, token = authenticate_user("ALICE@example.com", "Pass1234", remember_me=True)
    assert ok_login is True and logged_user.id == u1.id and token is not None
    restored = verify_remember_token(token)
    assert restored is not None and restored.id == u1.id

    # 5. Logout invalidates session token
    logout_user(u1.id, signed_token=token)
    assert verify_remember_token(token) is None

    # 6. Password reset / existing account recovery
    ok_req, _, reset_code = create_password_reset_token("alice@example.com")
    assert ok_req is True and reset_code is not None
    ok_rst, _ = reset_password_with_token("alice@example.com", reset_code, "NewPass99", "NewPass99")
    assert ok_rst is True
    ok_new_login, _, _, _ = authenticate_user("alice@example.com", "NewPass99", remember_me=False)
    assert ok_new_login is True

    logs = get_admin_activity_logs(limit=50)
    event_types = {l["event_type"] for l in logs}
    assert {"Registration", "Failed Login", "Login", "Logout", "Password Reset Request", "Password Reset Complete"}.issubset(event_types)


def test_email_notifications_smtp_success_and_graceful_fallback(monkeypatch):
    from services.notification_service import get_admin_notifications, send_activity_notification

    # Case 1: SMTP not configured -> non-blocking skipped_no_smtp logged
    monkeypatch.setattr("services.notification_service.SMTP_USER", "")
    monkeypatch.setattr("services.notification_service.SMTP_PASSWORD", "")
    res_skip = send_activity_notification("Registration", "user@example.com", session_ref="reg-1", security_info="Test")
    assert res_skip["status"] == "skipped_no_smtp"

    # Case 2: SMTP configured & working -> sends email without secrets
    monkeypatch.setattr("services.notification_service.SMTP_USER", "sender@gmail.com")
    monkeypatch.setattr("services.notification_service.SMTP_PASSWORD", "app-pass-secret")
    monkeypatch.setattr("services.notification_service.ADMIN_NOTIFICATION_EMAIL", "gandhamproveen@gmail.com")

    sent_messages = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=10):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            pass

        def login(self, u, p):
            pass

        def send_message(self, msg):
            sent_messages.append(msg)

    monkeypatch.setattr("services.notification_service.smtplib.SMTP", FakeSMTP)
    res_sent = send_activity_notification("Login", "user@example.com", session_ref="sess-42", security_info="Login OK")
    assert res_sent["status"] == "sent"
    assert len(sent_messages) == 1
    assert sent_messages[0]["To"] == "gandhamproveen@gmail.com"
    body = sent_messages[0].get_content()
    assert "user@example.com" in body
    assert "app-pass-secret" not in body

    # Case 3: SMTP outage -> retries & logs failure without raising
    def broken_smtp(*args, **kwargs):
        raise OSError("SMTP connection refused")

    monkeypatch.setattr("services.notification_service.smtplib.SMTP", broken_smtp)
    monkeypatch.setattr("services.notification_service.SMTP_MAX_RETRIES", 2)
    res_fail = send_activity_notification("Logout", "user@example.com", session_ref="sess-42")
    assert res_fail["status"] == "failed" and res_fail["attempts"] == 2
    assert len(get_admin_notifications(limit=10)) >= 3


def test_user_data_isolation_and_pdf_binary_persistence():
    from services.auth_service import register_user
    from services.history_service import (
        delete_uploaded_paper,
        get_paper_pdf_bytes,
        get_user_papers,
        get_user_summaries,
        save_research_summary,
        save_uploaded_paper,
        update_paper_metadata,
    )

    _, _, u1 = register_user("User One", "u1@example.com", "user_one", "Pass1234", "Pass1234")
    _, _, u2 = register_user("User Two", "u2@example.com", "user_two", "Pass1234", "Pass1234")

    raw_pdf = _make_sample_pdf_bytes(["Private Research Paper", "Abstract: Persistent binary test."])
    pid = save_uploaded_paper(
        user_id=u1.id,
        filename="u1_paper.pdf",
        file_hash="abc123",
        file_path="/nonexistent/ephemeral/u1.pdf",  # Simulate wiped local disk on Render
        file_size=len(raw_pdf),
        page_count=1,
        full_text="Knowledge graph research paper.",
        pages=[{"page": 1, "text": "Knowledge graph research paper."}],
        metadata={"title": "User 1 Private Paper", "authors": ["Alice"]},
        file_bytes=raw_pdf,
    )
    save_research_summary(u1.id, pid, "User 1 Private Paper", "Summary text")

    assert "u1_paper.pdf" in get_user_papers(u1.id)
    assert get_user_papers(u2.id) == {}
    assert len(get_user_summaries(u1.id)) == 1
    assert get_user_summaries(u2.id) == []

    # PDF downloadable from PostgreSQL/DB even when disk file is gone
    assert get_paper_pdf_bytes(u1.id, pid) == raw_pdf
    assert get_paper_pdf_bytes(u2.id, pid) is None

    # Manual metadata edit
    assert update_paper_metadata(u1.id, pid, "Edited Title", ["Author X"], "New abstract", ["NLP"], 2025, "ICLR", "10.1/x", "Artificial Intelligence")
    assert get_user_papers(u1.id)["u1_paper.pdf"]["title"] == "Edited Title"

    assert delete_uploaded_paper(u1.id, pid) is True
    assert get_user_papers(u1.id) == {}


def test_pdf_validation_extraction_summary_analysis_and_gaps():
    from services.pdf_service import (
        build_comparison_table,
        calculate_trends,
        create_summary,
        detect_research_gaps,
        extract_pdf_data,
        extract_structured_analysis,
        validate_pdf_upload,
    )

    assert validate_pdf_upload("bad.txt", b"%PDF-1.4") is not None
    assert validate_pdf_upload("fake.pdf", b"not a pdf") is not None
    assert validate_pdf_upload("big.pdf", b"%PDF-" + b"0" * (26 * 1024 * 1024)) is not None

    pdf_bytes = _make_sample_pdf_bytes([
        "Knowledge Graph Gap Analysis Study",
        "Abstract",
        "The objective of this study is to evaluate knowledge graph construction from scientific papers.",
        "Keywords: Knowledge Graph, BERT, NLP",
        "1. Introduction",
        "We propose a natural language processing framework using BERT and Python on the benchmark dataset.",
        "Methodology",
        "Our proposed approach combines PyMuPDF extraction with transformer embeddings.",
        "Results",
        "Experimental results show our model outperforms baseline machine learning algorithms.",
        "Conclusion",
        "However, a major limitation is data scarcity and lack of standardization across heterogeneous data.",
        "Future research should explore author disambiguation and scalability for real-world deployment.",
    ])
    assert validate_pdf_upload("study.pdf", pdf_bytes) is None

    extracted = extract_pdf_data(pdf_bytes, "study.pdf")
    assert extracted["page_count"] == 1
    assert "Knowledge Graph" in extracted["title"]
    assert len(extracted["authors"]) == 2
    assert len(extracted["keywords"]) >= 1

    summary = create_summary(extracted["full_text"], number=3)
    assert len(summary) == 3

    analysis = extract_structured_analysis(
        extracted["pages"], extracted["full_text"], extracted["title"], extracted["authors"]
    )
    assert "BERT" in analysis["algorithms_used"]
    assert "Python" in analysis["technologies_used"]
    assert len(analysis["limitations"]) >= 1
    assert len(analysis["future_research_directions"]) >= 1

    gaps = detect_research_gaps(extracted["full_text"], pages=extracted["pages"])
    assert len(gaps) >= 2

    papers = {"study.pdf": {"text": extracted["full_text"], "page_texts": extracted["pages"]}}
    trends_df = calculate_trends(papers)
    assert trends_df.loc[0, "Knowledge Graph"] >= 1
    comp_df = build_comparison_table(papers)
    assert comp_df.shape[0] == 1


def test_rag_auto_reindex_and_grounded_retrieval():
    from services.auth_service import register_user
    from services.rag_service import answer_research_question, retrieve_relevant_chunks

    _, _, u = register_user("Rag User", "rag@example.com", "rag_user", "Pass1234", "Pass1234")
    papers_dict = {
        "rag_paper.pdf": {
            "id": 1,
            "text": "Transformer BERT PyTorch limitation small dataset size.",
            "page_texts": [
                {"page": 1, "text": "We evaluate Transformer and BERT architectures for biomedical knowledge graph extraction using PyTorch."},
                {"page": 2, "text": "A key limitation is small dataset size and lack of cross-domain standardization in evaluation benchmarks."},
            ],
        }
    }

    # Even without pre-indexing, ensure_papers_indexed rebuilds vectors from DB page_texts!
    hits = retrieve_relevant_chunks(u.id, "What limitation was reported?", top_k=2, papers_dict=papers_dict)
    assert len(hits) >= 1
    assert any(h["paper_title"] == "rag_paper.pdf" for h in hits)

    with patch("services.rag_service.call_llm_chat", return_value=(None, None, "AI offline")):
        res = answer_research_question(
            user_id=u.id,
            question="What limitation is mentioned?",
            mode="rag",
            selected_papers=["rag_paper.pdf"],
            papers_dict=papers_dict,
        )
    assert res["mode"] == "rag"
    assert len(res["citations"]) >= 1
    assert "rag_paper.pdf" in res["answer"]


def test_academic_api_normalization_and_analytics():
    from services.academic_api_service import deduplicate_papers
    from services.analytics_service import (
        apply_corpus_filters,
        build_unified_corpus,
        compute_author_analytics,
        compute_kpis,
        compute_trending_topics,
        compute_yearly_trends,
    )

    sample_api_papers = [
        {
            "external_id": "oa1",
            "title": "Large Language Models for Knowledge Graphs",
            "authors": ["Alice Smith", "Bob Jones"],
            "author_ids": [{"name": "Alice Smith", "id": "A1"}, {"name": "Bob Jones", "id": "B1"}],
            "publication_year": 2021,
            "abstract": "Study on large language models and knowledge graphs.",
            "journal_or_venue": "ACL",
            "doi": "10.1000/llm-kg",
            "citation_count": 45,
            "topics": ["Large Language Models", "Knowledge Graphs"],
            "research_field": "Artificial Intelligence",
            "source": "OpenAlex",
            "paper_url": "https://openalex.org/oa1",
            "pdf_url": "",
        },
        {
            "external_id": "oa2",
            "title": "Advances in Large Language Models and RAG",
            "authors": ["Alice Smith"],
            "author_ids": [{"name": "Alice Smith", "id": "A2"}],
            "publication_year": 2024,
            "abstract": "Retrieval-augmented generation with large language models.",
            "journal_or_venue": "NeurIPS",
            "doi": "10.1000/llm-rag",
            "citation_count": 120,
            "topics": ["Large Language Models"],
            "research_field": "Artificial Intelligence",
            "source": "Crossref",
            "paper_url": "https://doi.org/10.1000/llm-rag",
            "pdf_url": "https://example.org/paper.pdf",
        },
    ]

    deduped = deduplicate_papers(sample_api_papers)
    assert len(deduped) == 2

    corpus = build_unified_corpus({}, deduped)
    kpis = compute_kpis(corpus, total_gaps=3)
    assert kpis["total_publications"] == 2
    assert kpis["total_unique_authors"] == 3

    author_df, collab_graph = compute_author_analytics(corpus)
    assert len(author_df) == 3
    assert collab_graph.number_of_edges() == 1

    trending_df, meta = compute_trending_topics(corpus)
    assert meta["has_sufficient_history"] is True
    assert not trending_df.empty

    yearly_df, _ = compute_yearly_trends(corpus)
    assert list(yearly_df["Year"]) == [2021, 2024]
    assert len(apply_corpus_filters(corpus, year_range=(2023, 2025))) == 1


def test_knowledge_graph_and_exports(tmp_path):
    from knowledge_graph import build_knowledge_graph, filter_graph_by_query, save_knowledge_graph
    from services.export_service import (
        dataframe_to_csv_bytes,
        dataframe_to_excel_bytes,
        dataframe_to_pdf_bytes,
        text_report_to_pdf_bytes,
    )

    papers = {
        "kg_paper.pdf": {
            "title": "Knowledge Graph Construction with BERT",
            "authors": ["Jane Doe"],
            "text": "We construct a knowledge graph using BERT, Python, and Retrieval-Augmented Generation.",
            "topics": ["Knowledge Graphs"],
        }
    }
    graph = build_knowledge_graph(papers)
    assert graph.number_of_nodes() >= 5
    assert filter_graph_by_query(graph, "BERT").number_of_nodes() >= 2

    html_path = save_knowledge_graph(graph, output_file=str(tmp_path / "kg.html"))
    assert os.path.exists(html_path)

    df = pd.DataFrame([{"Paper": "kg_paper.pdf", "Score": 0.95}])
    assert len(dataframe_to_csv_bytes(df)) > 10
    assert dataframe_to_excel_bytes(df)[:2] == b"PK"
    assert dataframe_to_pdf_bytes("Test Report", df)[:4] == b"%PDF"
    assert text_report_to_pdf_bytes("Text Report", [{"heading": "H1", "body": "Body"}])[:4] == b"%PDF"


def test_streamlit_routes_protection_and_admin_dashboard():
    from streamlit.testing.v1 import AppTest
    from services.auth_service import register_user
    from services.history_service import save_research_paper_record, save_uploaded_paper

    app_path = str(PROJECT_ROOT / "app.py")

    # 1. Guest mode protects private pages
    at_guest = AppTest.from_file(app_path, default_timeout=30).run()
    assert len(at_guest.exception) == 0
    assert "Admin Activity Dashboard" not in at_guest.sidebar.radio[0].options
    at_guest.sidebar.radio[0].set_value("Main Dashboard").run()
    assert any("Authentication required" in w.value for w in at_guest.warning)

    # 2. Admin account (gandhamproveen@gmail.com) gets full access including Admin Activity Dashboard
    _, _, admin_user = register_user("G Praveen", "gandhamproveen@gmail.com", "pravs_143", "AdminPass123", "AdminPass123")
    assert admin_user.role == "Admin"

    save_uploaded_paper(
        user_id=admin_user.id,
        filename="demo.pdf",
        file_hash="hash1",
        file_path="/tmp/demo.pdf",
        file_size=123,
        page_count=1,
        full_text="Knowledge graph and large language model research gap and future work using BERT and Python.",
        pages=[{"page": 1, "text": "Knowledge graph and large language model research gap and future work using BERT and Python."}],
        metadata={"title": "Demo Paper", "authors": ["Demo Author"], "publication_year": 2024},
        file_bytes=b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF",
    )
    save_research_paper_record(
        user_id=admin_user.id,
        paper={
            "external_id": "ext1",
            "title": "Saved Demo Paper",
            "authors": ["Saved Author"],
            "publication_year": 2023,
            "abstract": "Machine learning and NLP study.",
            "topics": ["Machine Learning"],
            "research_field": "Artificial Intelligence",
            "source": "OpenAlex",
        },
    )

    at = AppTest.from_file(app_path, default_timeout=30).run()
    at.session_state["user_id"] = admin_user.id
    at.run()

    assert "Admin Activity Dashboard" in at.sidebar.radio[0].options

    pages_to_check = [
        "Home",
        "Login / Registration",
        "Main Dashboard",
        "Research Paper Explorer",
        "Upload Research Papers",
        "My Research Library",
        "Paper Summary",
        "Research Analysis",
        "Research Trends",
        "Trending Topics",
        "Research Gap Analysis",
        "ResearchMate AI Chatbot",
        "Paper Comparison",
        "Author Analytics",
        "Knowledge Graph",
        "Research History",
        "Saved Research",
        "User Profile",
        "Settings",
        "Admin Activity Dashboard",
    ]
    for page_name in pages_to_check:
        at.sidebar.radio[0].set_value(page_name).run()
        assert len(at.exception) == 0, f"Exception on page {page_name}: {[e.value for e in at.exception]}"
