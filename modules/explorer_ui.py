"""Research Paper Explorer UI integrating OpenAlex, Crossref, Semantic Scholar, and arXiv."""

import pandas as pd
import streamlit as st

from services.academic_api_service import download_open_access_pdf, search_academic_papers
from services.export_service import dataframe_to_csv_bytes
from services.history_service import (
    get_user_papers,
    mark_paper_indexed,
    save_research_paper_record,
    save_search_history,
    save_uploaded_paper,
)
from services.pdf_service import (
    classify_research_field,
    extract_nlp_topics,
    extract_pdf_data,
    save_user_pdf_file,
    validate_pdf_upload,
)
from services.rag_service import index_paper_in_rag


def render_explorer_page(user) -> None:
    st.subheader("🌐 Live Scientific Research Paper Explorer")
    st.caption(
        "Retrieve real academic papers, authors, abstracts, DOIs, citation counts, and open-access PDFs "
        "from OpenAlex, Crossref, Semantic Scholar, and arXiv."
    )

    with st.form("explorer_search_form"):
        c1, c2 = st.columns([2, 1])
        query = c1.text_input(
            "Research Topic / Title / Keywords *",
            placeholder="e.g., knowledge graph large language models research gaps",
        )
        author = c2.text_input("Author Name (Optional)", placeholder="e.g., Yoshua Bengio")

        c3, c4, c5, c6 = st.columns(4)
        year_from = c3.number_input("From Year", min_value=1970, max_value=2030, value=2018, step=1)
        year_to = c4.number_input("To Year", min_value=1970, max_value=2030, value=2026, step=1)
        field_filter = c5.selectbox(
            "Research Field",
            ["All", "Artificial Intelligence", "Computer Science", "Data Science", "Engineering", "Other"],
        )
        sort_by = c6.selectbox(
            "Sort Results By",
            ["Relevance", "Newest Year", "Oldest Year", "Highest Citations"],
        )

        sources = st.multiselect(
            "Academic APIs",
            ["OpenAlex", "Crossref", "Semantic Scholar", "arXiv"],
            default=["OpenAlex", "Crossref", "arXiv"],
        )
        limit_per_source = st.slider("Max results per API", min_value=3, max_value=15, value=6)
        search_clicked = st.form_submit_button("🔍 Search Real Academic Literature", type="primary", width="stretch")

    if search_clicked:
        if not query.strip() and not author.strip():
            st.warning("Please enter a research topic, title, keyword, or author name.")
        else:
            with st.spinner("Querying live academic APIs..."):
                results, warnings = search_academic_papers(
                    query=query,
                    sources=sources,
                    limit_per_source=limit_per_source,
                    year_from=int(year_from),
                    year_to=int(year_to),
                    author=author,
                    field_filter=field_filter,
                    sort_by=sort_by,
                )
                st.session_state["discovered_papers"] = results
                st.session_state["explorer_warnings"] = warnings
                save_search_history(
                    user_id=user.id,
                    query=query or f"Author: {author}",
                    filters={
                        "author": author,
                        "year_from": int(year_from),
                        "year_to": int(year_to),
                        "field": field_filter,
                        "sort_by": sort_by,
                    },
                    sources_used=sources,
                    results=results,
                )

    for w in st.session_state.get("explorer_warnings", []):
        st.warning(w)

    results = st.session_state.get("discovered_papers", [])
    if not results:
        st.info("Enter a query above to retrieve real publications from academic APIs.")
        return

    st.success(f"Found {len(results)} real publications (deduplicated across selected APIs).")

    # Quick filter & compare bar
    fcol1, fcol2 = st.columns([2, 1])
    text_filter = fcol1.text_input("Filter displayed results by title, author, or topic")
    only_oa = fcol2.checkbox("Only show papers with Open-Access PDF links", value=False)

    displayed = results
    if text_filter.strip():
        tf = text_filter.strip().lower()
        displayed = [
            p for p in displayed
            if tf in (p.get("title") or "").lower()
            or any(tf in a.lower() for a in p.get("authors", []))
            or any(tf in t.lower() for t in p.get("topics", []))
        ]
    if only_oa:
        displayed = [p for p in displayed if p.get("pdf_url")]

    compare_titles = st.multiselect(
        "Select papers to compare side-by-side",
        options=[p["title"] for p in displayed],
        key="explorer_compare_select",
    )
    if compare_titles:
        comp_rows = [
            {
                "Title": p["title"],
                "Authors": ", ".join(p.get("authors") or []) or "Unavailable",
                "Year": p.get("publication_year") or "Unavailable",
                "Citations": p.get("citation_count") if p.get("citation_count") is not None else "Unavailable",
                "Venue": p.get("journal_or_venue") or "Unavailable",
                "DOI": p.get("doi") or "Unavailable",
                "Source": p.get("source"),
            }
            for p in displayed
            if p["title"] in compare_titles
        ]
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Selected Comparison CSV",
            data=dataframe_to_csv_bytes(comp_df),
            file_name="explorer_comparison.csv",
            mime="text/csv",
        )

    for idx, paper in enumerate(displayed):
        year_txt = paper.get("publication_year") or "Year unavailable"
        cite_txt = paper.get("citation_count") if paper.get("citation_count") is not None else "Unavailable"
        authors_txt = ", ".join(paper.get("authors")[:6]) if paper.get("authors") else "Authors unavailable"
        if len(paper.get("authors") or []) > 6:
            authors_txt += " et al."

        with st.expander(f"{idx + 1}. {paper['title']} ({year_txt}) — [{paper['source']}]"):
            st.write(f"**Authors:** {authors_txt}")
            st.write(
                f"**Journal / Venue:** {paper.get('journal_or_venue') or 'Unavailable'} | "
                f"**DOI:** {paper.get('doi') or 'Unavailable'} | "
                f"**Citations:** {cite_txt} | "
                f"**Field:** {paper.get('research_field', 'Other')}"
            )
            if paper.get("topics"):
                st.write(f"**Topics:** {', '.join(paper['topics'])}")
            st.write("**Abstract:**")
            st.write(paper.get("abstract") or "Abstract unavailable from this API.")

            links = []
            if paper.get("paper_url"):
                links.append(f"[Open Paper URL]({paper['paper_url']})")
            if paper.get("pdf_url"):
                links.append(f"[Open-Access PDF Link]({paper['pdf_url']})")
            if links:
                st.markdown(" | ".join(links))
            else:
                st.caption("No direct open-access PDF link provided by source metadata.")

            b1, b2, b3 = st.columns(3)
            if b1.button("⭐ Save to Favourites", key=f"fav_{idx}"):
                save_research_paper_record(user.id, paper, is_favorite=True, in_library=False)
                st.success("Saved to Favourites & Saved Research.")

            if b2.button("📚 Add to Research Library", key=f"lib_{idx}"):
                save_research_paper_record(user.id, paper, is_favorite=False, in_library=True)
                st.success("Added to My Research Library & Analytics corpus.")

            if paper.get("pdf_url"):
                if b3.button("⬇️ Download & Analyze OA PDF", key=f"dl_{idx}"):
                    with st.spinner("Downloading open-access PDF..."):
                        pdf_bytes, err = download_open_access_pdf(paper["pdf_url"])
                    if err or not pdf_bytes:
                        st.warning(err or "Open-access PDF unavailable.")
                    else:
                        safe_fname = f"{paper['title'][:60].strip().replace(' ', '_')}.pdf"
                        v_err = validate_pdf_upload(safe_fname, pdf_bytes)
                        if v_err:
                            st.warning(v_err)
                        else:
                            extracted = extract_pdf_data(pdf_bytes, fallback_filename=safe_fname)
                            if not extracted["full_text"].strip():
                                st.warning("Downloaded PDF contained no extractable text.")
                            else:
                                path, fhash = save_user_pdf_file(user.id, safe_fname, pdf_bytes)
                                pid = save_uploaded_paper(
                                    user_id=user.id,
                                    filename=safe_fname,
                                    file_hash=fhash,
                                    file_path=path,
                                    file_size=len(pdf_bytes),
                                    page_count=extracted["page_count"],
                                    full_text=extracted["full_text"],
                                    pages=extracted["pages"],
                                    metadata={
                                        "title": paper["title"],
                                        "authors": paper.get("authors") or extracted["authors"],
                                        "abstract": paper.get("abstract") or "",
                                        "sections": extracted.get("sections") or {},
                                        "keywords": paper.get("topics") or extracted.get("keywords") or [],
                                        "publication_year": paper.get("publication_year") or extracted["publication_year"],
                                        "journal_or_venue": paper.get("journal_or_venue") or "",
                                        "doi": paper.get("doi") or extracted["doi"],
                                        "citation_count": paper.get("citation_count"),
                                        "topics": paper.get("topics") or extract_nlp_topics([extracted["full_text"][:4000]]),
                                        "research_field": paper.get("research_field") or classify_research_field(extracted["full_text"][:4000]),
                                        "source": paper["source"],
                                        "paper_url": paper.get("paper_url") or "",
                                        "pdf_url": paper.get("pdf_url") or "",
                                    },
                                    file_bytes=pdf_bytes,
                                )
                                chunks = index_paper_in_rag(user.id, pid, safe_fname, extracted["pages"])
                                mark_paper_indexed(user.id, pid, chunks > 0)
                                st.session_state["papers"] = get_user_papers(user.id)
                                st.success(f"Downloaded, saved, and indexed '{safe_fname}' ({chunks} RAG chunks)!")
