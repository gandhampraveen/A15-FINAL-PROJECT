"""UI modules for PDF Upload (with DB binary storage & manual metadata edit), Library, Summary, 12-Field Analysis, and Comparison."""

import hashlib
import os
import pandas as pd
import streamlit as st

from config import DEFAULT_OLLAMA_MODEL, MAX_UPLOAD_MB
from services.export_service import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    dataframe_to_pdf_bytes,
    text_report_to_pdf_bytes,
)
from services.history_service import (
    check_duplicate_upload_hash,
    delete_saved_research,
    delete_uploaded_paper,
    get_paper_pdf_bytes,
    get_saved_research,
    get_user_papers,
    mark_paper_indexed,
    record_paper_view,
    save_research_analysis,
    save_research_summary,
    save_uploaded_paper,
    update_paper_metadata,
)
from services.pdf_service import (
    build_comparison_table,
    classify_research_field,
    create_summary,
    extract_abstract,
    extract_nlp_topics,
    extract_pdf_data,
    extract_structured_analysis,
    save_user_pdf_file,
    validate_pdf_upload,
)
from services.rag_service import call_llm_chat, delete_paper_from_rag, index_paper_in_rag


def _sync_papers_to_session(user_id: int) -> dict:
    papers = get_user_papers(user_id)
    st.session_state["papers"] = papers
    return papers


def render_upload_page(user) -> None:
    st.subheader("📤 Upload Scientific Research Papers")
    st.caption(
        f"Supported format: PDF only (max {MAX_UPLOAD_MB} MB per file). "
        "Files and extracted content are stored persistently in the database under your private account."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF research papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uf in uploaded_files:
            raw_bytes = uf.getvalue()
            err = validate_pdf_upload(uf.name, raw_bytes)
            if err:
                st.error(err)
                continue

            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            dup_name = check_duplicate_upload_hash(user.id, file_hash)
            if dup_name:
                st.info(f"'{uf.name}' matches an already uploaded PDF ('{dup_name}'). Skipped duplicate upload.")
                continue

            existing_papers = st.session_state.get("papers", {})
            if uf.name in existing_papers:
                st.info(f"'{uf.name}' is already in your research library.")
                continue

            progress = st.progress(0, text=f"Validating '{uf.name}'...")
            try:
                progress.progress(25, text=f"Extracting text & sections from '{uf.name}' (PyMuPDF/pdfplumber)...")
                extracted = extract_pdf_data(raw_bytes, fallback_filename=uf.name)
                if not extracted["full_text"].strip():
                    progress.empty()
                    st.warning(f"No readable text found in '{uf.name}'. It may be a scanned image PDF.")
                    continue

                progress.progress(55, text=f"Saving PDF and metadata for '{uf.name}' to persistent storage...")
                saved_path, file_hash = save_user_pdf_file(user.id, uf.name, raw_bytes)
                topics = extracted.get("keywords") or extract_nlp_topics([extracted["full_text"][:5000]], top_k=6)
                field = classify_research_field(extracted["full_text"][:5000])
                abstract = extracted["sections"].get("abstract") or extract_abstract(extracted["pages"], extracted["full_text"])

                paper_id = save_uploaded_paper(
                    user_id=user.id,
                    filename=uf.name,
                    file_hash=file_hash,
                    file_path=saved_path,
                    file_size=len(raw_bytes),
                    page_count=extracted["page_count"],
                    full_text=extracted["full_text"],
                    pages=extracted["pages"],
                    metadata={
                        "title": extracted["title"],
                        "authors": extracted["authors"],
                        "abstract": abstract,
                        "sections": extracted["sections"],
                        "keywords": topics,
                        "publication_year": extracted["publication_year"],
                        "doi": extracted["doi"],
                        "topics": topics,
                        "research_field": field,
                        "source": "Uploaded PDF",
                    },
                    is_indexed=False,
                    file_bytes=raw_bytes,
                )

                progress.progress(85, text=f"Indexing '{uf.name}' into RAG vector search...")
                chunks_added = 0
                try:
                    chunks_added = index_paper_in_rag(
                        user_id=user.id,
                        paper_id=paper_id,
                        paper_title=uf.name,
                        pages=extracted["pages"],
                    )
                    if chunks_added > 0:
                        mark_paper_indexed(user.id, paper_id, True)
                except Exception as rag_err:
                    st.warning(f"PDF saved to database, but RAG indexing encountered an issue: {rag_err}")

                progress.progress(100, text="Upload complete!")
                st.success(f"Uploaded and persisted '{uf.name}' ({extracted['page_count']} pages, {chunks_added} RAG chunks).")
            except ValueError as val_err:
                progress.empty()
                st.error(str(val_err))
            except Exception as exc:
                progress.empty()
                st.error(f"Error processing '{uf.name}': {exc}")

        _sync_papers_to_session(user.id)

    papers = _sync_papers_to_session(user.id)
    st.write("### Your Uploaded Papers")
    if papers:
        for fname, p in papers.items():
            with st.expander(f"📄 {p.get('title') or fname} ({fname})"):
                st.write(
                    f"**Pages:** {p.get('pages', 0)} | **Size:** {p.get('file_size', 0):,} bytes | "
                    f"**DB Binary Stored:** {'Yes' if p.get('has_binary') else 'Disk'} | "
                    f"**RAG Indexed:** {'Yes' if p.get('is_indexed') else 'No'}"
                )
                st.write(f"**Authors:** {', '.join(p.get('authors') or []) or 'Not detected'}")
                st.write(f"**Domain:** {p.get('research_field', 'N/A')} | **Keywords:** {', '.join(p.get('topics') or []) or 'N/A'}")

                with st.form(f"edit_meta_{p['id']}"):
                    st.caption("Edit extracted metadata manually if automatic extraction missed any fields:")
                    e_title = st.text_input("Paper Title", value=p.get("title") or fname)
                    e_authors = st.text_input("Authors (comma-separated)", value=", ".join(p.get("authors") or []))
                    e_year = st.number_input("Publication Year (0 if unknown)", min_value=0, max_value=2035, value=int(p.get("publication_year") or 0))
                    e_venue = st.text_input("Journal / Conference", value=p.get("journal_or_venue") or "")
                    e_doi = st.text_input("DOI", value=p.get("doi") or "")
                    e_domain = st.selectbox(
                        "Research Domain",
                        ["Artificial Intelligence", "Computer Science", "Data Science", "Engineering", "Other"],
                        index=["Artificial Intelligence", "Computer Science", "Data Science", "Engineering", "Other"].index(
                            p.get("research_field") if p.get("research_field") in ["Artificial Intelligence", "Computer Science", "Data Science", "Engineering", "Other"] else "Computer Science"
                        ),
                    )
                    e_kw = st.text_input("Keywords (comma-separated)", value=", ".join(p.get("topics") or []))
                    e_abs = st.text_area("Abstract", value=p.get("abstract") or "")
                    if st.form_submit_button("💾 Save Metadata Updates"):
                        update_paper_metadata(
                            user_id=user.id,
                            paper_id=p["id"],
                            title=e_title,
                            authors=[a.strip() for a in e_authors.split(",") if a.strip()],
                            abstract=e_abs,
                            keywords=[k.strip() for k in e_kw.split(",") if k.strip()],
                            publication_year=int(e_year) if e_year > 0 else None,
                            journal_or_venue=e_venue,
                            doi=e_doi,
                            research_domain=e_domain,
                        )
                        _sync_papers_to_session(user.id)
                        st.success("Metadata updated in database.")
                        st.rerun()

                c_dl, c_del = st.columns(2)
                pdf_raw = get_paper_pdf_bytes(user.id, p["id"])
                if pdf_raw:
                    c_dl.download_button(
                        "⬇️ Download Original PDF",
                        data=pdf_raw,
                        file_name=fname,
                        mime="application/pdf",
                        key=f"dl_up_{p['id']}",
                    )
                if c_del.button(f"🗑️ Delete '{fname}'", key=f"del_up_{p['id']}"):
                    delete_paper_from_rag(user.id, p["id"])
                    if p.get("file_path") and os.path.exists(p["file_path"]):
                        try:
                            os.remove(p["file_path"])
                        except OSError:
                            pass
                    delete_uploaded_paper(user.id, p["id"])
                    _sync_papers_to_session(user.id)
                    st.rerun()
    else:
        st.info("No PDFs uploaded yet.")


def render_library_page(user) -> None:
    st.subheader("📚 My Research Library")
    papers = _sync_papers_to_session(user.id)
    saved = [s for s in get_saved_research(user.id) if s.get("in_library")]

    tab1, tab2 = st.tabs([f"Uploaded PDFs ({len(papers)})", f"Discovered Library Papers ({len(saved)})"])

    with tab1:
        if not papers:
            st.info("Upload PDF research papers to populate your library.")
        else:
            for fname, p in papers.items():
                st.markdown(
                    f"""
                    <div class="paper-card">
                        <strong>📄 {p.get('title') or fname}</strong><br>
                        <small>File: {fname} | Pages: {p.get('pages')} | Year: {p.get('publication_year') or 'N/A'} | Domain: {p.get('research_field')}</small><br>
                        <small>Authors: {', '.join(p.get('authors') or []) or 'Not detected'}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                c1, c2, c3, c4, c5 = st.columns(5)
                if c1.button("Summary", key=f"lib_sum_{p['id']}"):
                    record_paper_view(user.id, paper_id=p["id"])
                    st.session_state["selected_paper_name"] = fname
                    st.session_state["nav_page"] = "Paper Summary"
                    st.rerun()
                if c2.button("Analysis", key=f"lib_ana_{p['id']}"):
                    record_paper_view(user.id, paper_id=p["id"])
                    st.session_state["selected_paper_name"] = fname
                    st.session_state["nav_page"] = "Research Analysis"
                    st.rerun()
                if c3.button("Re-index RAG", key=f"lib_rag_{p['id']}"):
                    cnt = index_paper_in_rag(user.id, p["id"], fname, p.get("page_texts", []))
                    mark_paper_indexed(user.id, p["id"], cnt > 0)
                    st.success(f"Indexed {cnt} chunks.")
                pdf_raw = get_paper_pdf_bytes(user.id, p["id"])
                if pdf_raw:
                    c4.download_button(
                        "Download PDF",
                        data=pdf_raw,
                        file_name=fname,
                        mime="application/pdf",
                        key=f"lib_dl_{p['id']}",
                    )
                if c5.button("Remove", key=f"lib_del_{p['id']}"):
                    delete_paper_from_rag(user.id, p["id"])
                    delete_uploaded_paper(user.id, p["id"])
                    _sync_papers_to_session(user.id)
                    st.rerun()

    with tab2:
        if not saved:
            st.info("Use 'Research Paper Explorer' to discover real academic papers and add them to your library.")
        else:
            for item in saved:
                with st.expander(f"🌐 {item['title']} ({item.get('publication_year') or 'N/A'}) — {item.get('source')}"):
                    st.write(f"**Authors:** {', '.join(item.get('authors') or []) or 'Unavailable'}")
                    st.write(f"**Venue:** {item.get('journal_or_venue') or 'Unavailable'} | **DOI:** {item.get('doi') or 'Unavailable'} | **Citations:** {item.get('citation_count') if item.get('citation_count') is not None else 'Unavailable'}")
                    if item.get("abstract"):
                        st.write(item["abstract"])
                    links = []
                    if item.get("paper_url"):
                        links.append(f"[Paper URL]({item['paper_url']})")
                    if item.get("pdf_url"):
                        links.append(f"[Open-Access PDF]({item['pdf_url']})")
                    if links:
                        st.markdown(" | ".join(links))
                    if st.button("Remove from Library", key=f"rm_saved_{item['id']}"):
                        delete_saved_research(user.id, item["id"])
                        st.rerun()


def render_summary_page(user) -> None:
    st.subheader("📝 Research Paper Summary (Extractive + AI)")
    papers = _sync_papers_to_session(user.id)
    if not papers:
        st.warning("Please upload research papers first.")
        return

    keys = list(papers.keys())
    default_idx = keys.index(st.session_state["selected_paper_name"]) if st.session_state.get("selected_paper_name") in keys else 0
    selected_paper = st.selectbox("Select a research paper", keys, index=default_idx)
    p = papers[selected_paper]
    record_paper_view(user.id, paper_id=p["id"])

    num_sentences = st.slider("Extractive summary length (sentences)", min_value=3, max_value=12, value=5)
    summary = create_summary(p["text"], number=num_sentences)
    summary_joined = "\n\n".join(f"{i}. {s}" for i, s in enumerate(summary, 1))

    st.write("### Extractive Summary (Grounded in Paper Sentences)")
    for idx, sentence in enumerate(summary, 1):
        st.write(f"**{idx}.** {sentence}")

    st.markdown("---")
    st.write("### 🤖 AI Structured Summary")
    if st.button("Generate / Retry AI Summary", type="secondary"):
        prompt = (
            "Summarize this scientific paper strictly using the provided excerpt. "
            "Include Problem, Methodology, Key Findings, and Limitations. Do not invent facts.\n\n"
            f"PAPER TITLE: {p.get('title') or selected_paper}\n\n"
            f"CONTENT EXCERPT:\n{p['text'][:7000]}"
        )
        with st.spinner("Generating AI summary from extracted PDF text..."):
            ai_ans, provider, err = call_llm_chat(
                [{"role": "user", "content": prompt}],
                model=st.session_state.get("preferred_model", DEFAULT_OLLAMA_MODEL),
                temperature=0.2,
                max_tokens=700,
            )
        if ai_ans:
            st.session_state["last_ai_summary"] = ai_ans
            st.session_state["last_ai_summary_provider"] = provider
            save_research_summary(
                user_id=user.id,
                paper_id=p["id"],
                paper_title=p.get("title") or selected_paper,
                summary_text=ai_ans,
                summary_type=f"ai ({provider})",
            )
            st.success(f"AI summary generated ({provider}) and saved to history.")
        else:
            st.error(f"AI summary unavailable: {err} — You can configure an AI API key or retry later; extractive summary above remains available.")

    if st.session_state.get("last_ai_summary"):
        st.markdown(st.session_state["last_ai_summary"])

    c1, c2, c3, c4 = st.columns(4)
    if c1.button("💾 Save Extractive Summary", type="primary"):
        save_research_summary(
            user_id=user.id,
            paper_id=p["id"],
            paper_title=p.get("title") or selected_paper,
            summary_text=summary_joined,
            summary_type="extractive",
        )
        st.success("Summary saved to your Research History.")

    c2.download_button(
        "Download TXT",
        data=summary_joined,
        file_name=f"{selected_paper}_summary.txt",
        mime="text/plain",
    )
    c3.download_button(
        "Download PDF",
        data=text_report_to_pdf_bytes(
            f"Paper Summary: {p.get('title') or selected_paper}",
            [{"heading": "Key Summary Points", "body": summary_joined}],
        ),
        file_name=f"{selected_paper}_summary.pdf",
        mime="application/pdf",
    )
    summary_df = pd.DataFrame([{"Point": i, "Summary Sentence": s} for i, s in enumerate(summary, 1)])
    c4.download_button(
        "Download CSV",
        data=dataframe_to_csv_bytes(summary_df),
        file_name=f"{selected_paper}_summary.csv",
        mime="text/csv",
    )


def render_analysis_page(user) -> None:
    st.subheader("🔎 Structured Scientific Paper Analysis")
    papers = _sync_papers_to_session(user.id)
    if not papers:
        st.warning("Upload research papers first.")
        return

    keys = list(papers.keys())
    default_idx = keys.index(st.session_state["selected_paper_name"]) if st.session_state.get("selected_paper_name") in keys else 0
    selected_paper = st.selectbox("Select a paper", keys, index=default_idx)
    p = papers[selected_paper]
    record_paper_view(user.id, paper_id=p["id"])

    report = extract_structured_analysis(
        pages=p.get("page_texts", []),
        full_text=p.get("text", ""),
        title=p.get("title") or selected_paper,
        authors=p.get("authors") or [],
    )

    st.markdown(f"### {report['paper_title']}")
    st.caption(f"Source file: `{selected_paper}` | Pages: {p.get('pages', 'N/A')} | Domain: **{report['research_domain']}**")

    sections_display = [
        ("1. Paper Title", [report["paper_title"]]),
        ("2. Author Information", report["authors"]),
        ("3. Abstract", [report["abstract"]]),
        ("4. Introduction", [report["introduction"]]),
        ("5. Research Objectives", report["research_objectives"]),
        ("6. Problem Statement", report["problem_statement"]),
        ("7. Proposed Methodology", report["proposed_methodology"]),
        ("8. Algorithms Used", report["algorithms_used"]),
        ("9. Technologies Used", report["technologies_used"]),
        ("10. Dataset Information", report["dataset_information"]),
        ("11. Experimental Results", report["experimental_results"]),
        ("12. Conclusion", [report["conclusion"]]),
        ("13. Limitations", report["limitations"]),
        ("14. Future Research Directions", report["future_research_directions"]),
        ("15. Keywords & Concepts", report["keywords"]),
        ("16. References", [report["references"]]),
    ]

    pdf_sections = []
    export_rows = []
    for heading, items in sections_display:
        with st.expander(heading, expanded=heading in ("1. Paper Title", "2. Author Information", "3. Abstract", "5. Research Objectives")):
            if items:
                for it in items:
                    st.write(f"- {it}" if len(items) > 1 else it)
            else:
                st.info("Not explicitly detected in extracted PDF text.")
        body_text = "\n".join(f"- {it}" for it in items) if items else "Not detected"
        pdf_sections.append({"heading": heading, "body": body_text})
        export_rows.append({"Field": heading, "Extracted Content": "; ".join(items) if items else "Not detected"})

    export_df = pd.DataFrame(export_rows)
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("💾 Save Analysis to History", type="primary"):
        save_research_analysis(user.id, p["id"], report["paper_title"], report)
        st.success("Structured analysis saved to Research History.")
    c2.download_button(
        "Export PDF",
        data=text_report_to_pdf_bytes(f"Structured Research Report: {report['paper_title']}", pdf_sections),
        file_name=f"{selected_paper}_analysis.pdf",
        mime="application/pdf",
    )
    c3.download_button(
        "Export Excel",
        data=dataframe_to_excel_bytes(export_df, sheet_name="Paper Analysis"),
        file_name=f"{selected_paper}_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    c4.download_button(
        "Export CSV",
        data=dataframe_to_csv_bytes(export_df),
        file_name=f"{selected_paper}_analysis.csv",
        mime="text/csv",
    )


def render_comparison_page(user) -> None:
    st.subheader("⚖️ Research Paper Comparison")
    papers = _sync_papers_to_session(user.id)
    saved = get_saved_research(user.id)

    if not papers and not saved:
        st.warning("Upload research papers or save papers from Research Paper Explorer first.")
        return

    if papers:
        st.write("### Uploaded PDF Comparison")
        selected_uploads = st.multiselect(
            "Select uploaded papers to compare",
            options=list(papers.keys()),
            default=list(papers.keys())[:4],
        )
        if selected_uploads:
            subset = {k: papers[k] for k in selected_uploads}
            comp_df = build_comparison_table(subset)
            extra_rows = []
            for fname, p in subset.items():
                structured = extract_structured_analysis(
                    p.get("page_texts", []),
                    p.get("text", ""),
                    p.get("title") or fname,
                    p.get("authors") or [],
                )
                extra_rows.append({
                    "Authors": ", ".join(structured["authors"][:4]),
                    "Year": p.get("publication_year") or "N/A",
                    "Algorithms": ", ".join(structured["algorithms_used"]) or "Not detected",
                    "Limitations": " ".join(structured["limitations"][:2]) or "Not detected",
                })
            enriched_df = pd.concat([comp_df, pd.DataFrame(extra_rows)], axis=1)
            st.dataframe(enriched_df, width="stretch", hide_index=True)

            c1, c2, c3 = st.columns(3)
            c1.download_button("Download CSV", data=dataframe_to_csv_bytes(enriched_df), file_name="paper_comparison.csv", mime="text/csv")
            c2.download_button(
                "Download Excel",
                data=dataframe_to_excel_bytes(enriched_df, sheet_name="Comparison"),
                file_name="paper_comparison.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            c3.download_button(
                "Download PDF",
                data=dataframe_to_pdf_bytes("Research Paper Comparison Report", enriched_df),
                file_name="paper_comparison.pdf",
                mime="application/pdf",
            )

    if saved:
        st.write("### Saved / Discovered Academic Papers Comparison")
        titles = [s["title"] for s in saved]
        selected_saved = st.multiselect("Select saved papers to compare", options=titles, default=titles[:3])
        if selected_saved:
            rows = []
            for s in saved:
                if s["title"] in selected_saved:
                    rows.append({
                        "Title": s["title"],
                        "Authors": ", ".join(s.get("authors") or []) or "Unavailable",
                        "Year": s.get("publication_year") or "Unavailable",
                        "Citations": s.get("citation_count") if s.get("citation_count") is not None else "Unavailable",
                        "Venue": s.get("journal_or_venue") or "Unavailable",
                        "Topics": ", ".join(s.get("topics") or []) or "N/A",
                        "Source": s.get("source") or "Explorer",
                    })
            sdf = pd.DataFrame(rows)
            st.dataframe(sdf, width="stretch", hide_index=True)
            st.download_button(
                "Download Saved Papers Comparison CSV",
                data=dataframe_to_csv_bytes(sdf),
                file_name="saved_papers_comparison.csv",
                mime="text/csv",
            )
