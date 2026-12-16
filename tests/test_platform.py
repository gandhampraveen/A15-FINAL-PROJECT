"""Comprehensive pytest suite covering auth, DB isolation, PDF/gap/analytics, API normalization, RAG, exports, and Streamlit UI."""

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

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

    import database.models  # noqa: F401
    db_mod.Base.metadata.create_all(bind=test_engine)
    yield


def _make_sample_pdf_bytes(lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setTitle("Knowledge Graph Gap Analysis Study")
    c.setAuthor("Alice Researcher, Bob Scientist")
    y = 780
    for line in lines:
        c.drawString(50, y, line)
        y -= 20
    c.showPage()
    c.save()
    return buf.getvalue()


def test_registration_login_and_password_hashing():
    from services.auth_service import authenticate_user, register_user, verify_remember_token

    ok, _, u1 = register_user("Alice Researcher", "alice@example.com", "alice_r", "Pass1234", "Pass1234")
    assert ok is True
    assert u1.password_hash != "Pass1234"
    assert u1.password_hash.startswith("$2")

    # Duplicate email & username blocked
    ok_dup, msg_dup, _ = register_user("Alice Two", "alice@example.com", "alice_2", "Pass1234", "Pass1234")
    assert ok_dup is False and "email" in msg_dup.lower()

    ok_dup_u, msg_dup_u, _ = register_user("Alice Three", "alice3@example.com", "alice_r", "Pass1234", "Pass1234")
    assert ok_dup_u is False and "username" in msg_dup_u.lower()

    # Login + remember token
    ok_login, _, logged_user, token = authenticate_user("alice_r", "Pass1234", remember_me=True)
    assert ok_login is True and logged_user.id == u1.id and token is not None
    restored = verify_remember_token(token)
    assert restored is not None and restored.id == u1.id

    # Invalid password rejected
    ok_bad, _, _, _ = authenticate_user("alice@example.com", "WrongPass1", remember_me=False)
    assert ok_bad is False


def test_user_data_isolation_and_persistence():
    from services.auth_service import register_user
    from services.history_service import (
        get_user_papers,
        get_user_summaries,
        save_research_summary,
        save_uploaded_paper,
    )

    _, _, u1 = register_user("User One", "u1@example.com", "user_one", "Pass1234", "Pass1234")
    _, _, u2 = register_user("User Two", "u2@example.com", "user_two", "Pass1234", "Pass1234")

    pid = save_uploaded_paper(
        user_id=u1.id,
        filename="u1_paper.pdf",
        file_hash="abc123",
        file_path="/tmp/u1.pdf",
        file_size=100,
        page_count=1,
        full_text="Knowledge graph research paper.",
        pages=[{"page": 1, "text": "Knowledge graph research paper."}],
        metadata={"title": "User 1 Private Paper", "authors": ["Alice"]},
    )
    save_research_summary(u1.id, pid, "User 1 Private Paper", "Summary text")

    assert "u1_paper.pdf" in get_user_papers(u1.id)
    assert get_user_papers(u2.id) == {}
    assert len(get_user_summaries(u1.id)) == 1
    assert get_user_summaries(u2.id) == []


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

    pdf_bytes = _make_sample_pdf_bytes([
        "Knowledge Graph Gap Analysis Study",
        "The objective of this study is to evaluate knowledge graph construction from scientific papers.",
        "We propose a natural language processing framework using BERT and Python on the benchmark dataset.",
        "Experimental results show our model outperforms baseline machine learning algorithms.",
        "However, a major limitation is data scarcity and lack of standardization across heterogeneous data.",
        "Future research should explore author disambiguation and scalability for real-world deployment.",
    ])
    assert validate_pdf_upload("study.pdf", pdf_bytes) is None

    extracted = extract_pdf_data(pdf_bytes, "study.pdf")
    assert extracted["page_count"] == 1
    assert "Knowledge Graph" in extracted["title"]
    assert len(extracted["authors"]) == 2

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


def test_rag_chunking_indexing_and_grounded_retrieval():
    from services.auth_service import register_user
    from services.rag_service import answer_research_question, index_paper_in_rag, retrieve_relevant_chunks

    _, _, u = register_user("Rag User", "rag@example.com", "rag_user", "Pass1234", "Pass1234")
    pages = [
        {"page": 1, "text": "We evaluate Transformer and BERT architectures for biomedical knowledge graph extraction using PyTorch."},
        {"page": 2, "text": "A key limitation is small dataset size and lack of cross-domain standardization in evaluation benchmarks."},
    ]
    cnt = index_paper_in_rag(u.id, 1, "rag_paper.pdf", pages)
    assert cnt >= 2

    hits = retrieve_relevant_chunks(u.id, "What limitation was reported in the paper?", top_k=2)
    assert len(hits) >= 1
    assert any(h["paper_title"] == "rag_paper.pdf" for h in hits)

    with patch("services.rag_service.requests.post", side_effect=ConnectionError("Ollama offline")):
        res = answer_research_question(
            user_id=u.id,
            question="What limitation is mentioned?",
            mode="rag",
            selected_papers=["rag_paper.pdf"],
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
            "author_ids": [{"name": "Alice Smith", "id": "A2"}],  # Same name, different ID -> must not merge!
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
        # Duplicate DOI to test deduplication
        {
            "external_id": "cr1",
            "title": "Large Language Models for Knowledge Graphs",
            "authors": ["Alice Smith"],
            "publication_year": 2021,
            "abstract": "",
            "doi": "10.1000/llm-kg",
            "citation_count": None,
            "topics": [],
            "research_field": "Artificial Intelligence",
            "source": "Crossref",
            "paper_url": "",
            "pdf_url": "https://example.org/oa1.pdf",
        },
    ]

    deduped = deduplicate_papers(sample_api_papers)
    assert len(deduped) == 2
    assert deduped[0]["pdf_url"] == "https://example.org/oa1.pdf"

    corpus = build_unified_corpus({}, deduped)
    kpis = compute_kpis(corpus, total_gaps=3)
    assert kpis["total_publications"] == 2
    assert kpis["total_unique_authors"] == 3  # A1, B1, A2 remain distinct

    author_df, collab_graph = compute_author_analytics(corpus)
    assert len(author_df) == 3
    assert collab_graph.number_of_edges() == 1

    trending_df, meta = compute_trending_topics(corpus)
    assert meta["has_sufficient_history"] is True
    assert not trending_df.empty

    yearly_df, _ = compute_yearly_trends(corpus)
    assert list(yearly_df["Year"]) == [2021, 2024]

    filtered = apply_corpus_filters(corpus, year_range=(2023, 2025))
    assert len(filtered) == 1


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
    assert graph.number_of_edges() >= 4

    sub = filter_graph_by_query(graph, "BERT")
    assert sub.number_of_nodes() >= 2

    html_path = save_knowledge_graph(graph, output_file=str(tmp_path / "kg.html"))
    assert os.path.exists(html_path)

    df = pd.DataFrame([{"Paper": "kg_paper.pdf", "Score": 0.95}])
    assert len(dataframe_to_csv_bytes(df)) > 10
    assert dataframe_to_excel_bytes(df)[:2] == b"PK"
    assert dataframe_to_pdf_bytes("Test Report", df)[:4] == b"%PDF"
    assert text_report_to_pdf_bytes("Text Report", [{"heading": "H1", "body": "Body"}])[:4] == b"%PDF"


def test_streamlit_app_renders_and_protects_routes():
    from streamlit.testing.v1 import AppTest

    app_path = str(PROJECT_ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30).run()
    assert len(at.exception) == 0
    assert len(at.sidebar.radio[0].options) == 20

    # Protected route redirects to login when unauthenticated
    at.sidebar.radio[0].set_value("Main Dashboard").run()
    assert len(at.exception) == 0
    assert any("Authentication required" in w.value for w in at.warning)


def test_all_20_authenticated_pages_render_without_exceptions():
    from streamlit.testing.v1 import AppTest
    from services.auth_service import register_user
    from services.history_service import save_research_paper_record, save_uploaded_paper

    _, _, u = register_user("Demo User", "demo@example.com", "demo_user", "Pass1234", "Pass1234")
    save_uploaded_paper(
        user_id=u.id,
        filename="demo.pdf",
        file_hash="hash1",
        file_path="/tmp/demo.pdf",
        file_size=123,
        page_count=1,
        full_text="Knowledge graph and large language model research gap and future work using BERT and Python.",
        pages=[{"page": 1, "text": "Knowledge graph and large language model research gap and future work using BERT and Python."}],
        metadata={"title": "Demo Paper", "authors": ["Demo Author"], "publication_year": 2024},
    )
    save_research_paper_record(
        user_id=u.id,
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

    app_path = str(PROJECT_ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30).run()
    at.session_state["user_id"] = u.id
    at.run()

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
    ]
    for page_name in pages_to_check:
        at.sidebar.radio[0].set_value(page_name).run()
        assert len(at.exception) == 0, f"Exception on page {page_name}: {[e.value for e in at.exception]}"

