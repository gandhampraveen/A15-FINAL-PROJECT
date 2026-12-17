"""Research History and Saved Research UI modules with search, filter, reopen, download, and delete."""

import streamlit as st
import pandas as pd

from services.export_service import (
    dataframe_to_csv_bytes,
    text_report_to_pdf_bytes,
)
from services.history_service import (
    delete_analysis,
    delete_conversation,
    delete_dashboard_snapshot,
    delete_gap,
    delete_saved_research,
    delete_search_history,
    delete_summary,
    delete_uploaded_paper,
    get_conversation_messages,
    get_paper_pdf_bytes,
    get_recently_viewed_papers,
    get_saved_research,
    get_user_analyses,
    get_user_conversations,
    get_user_dashboard_history,
    get_user_gaps,
    get_user_papers,
    get_user_search_history,
    get_user_summaries,
    update_saved_research,
)
from services.rag_service import delete_paper_from_rag


def _matches_filters(title: str, created_at, category: str, query: str, date_filter: str, cat_filter: str) -> bool:
    if query and query.strip():
        if query.strip().lower() not in (title or "").lower():
            return False
    if date_filter and date_filter.strip():
        dt_str = created_at.strftime("%Y-%m-%d") if created_at else ""
        if date_filter.strip() not in dt_str:
            return False
    if cat_filter != "All" and cat_filter != category:
        return False
    return True


def render_history_page(user) -> None:
    st.subheader("🗂️ Persistent Research History")
    st.caption("All uploaded papers, summaries, analyses, gap reports, AI chats, API searches, and dashboard snapshots persist across sessions.")

    f1, f2, f3 = st.columns(3)
    title_q = f1.text_input("Search by Title / Query")
    date_q = f2.text_input("Filter by Date (YYYY-MM-DD)")
    cat_q = f3.selectbox(
        "Category",
        ["All", "Uploaded Papers", "Recently Viewed", "Summaries", "Analyses", "Research Gaps", "Chatbot", "API Searches", "Dashboard Snapshots"],
    )

    papers = get_user_papers(user.id)
    recently_viewed = get_recently_viewed_papers(user.id)
    summaries = get_user_summaries(user.id)
    analyses = get_user_analyses(user.id)
    gaps = get_user_gaps(user.id)
    convs = get_user_conversations(user.id)
    searches = get_user_search_history(user.id)
    snapshots = get_user_dashboard_history(user.id)

    # 1. Uploaded Papers
    if cat_q in ("All", "Uploaded Papers"):
        st.write(f"### 📄 Uploaded Papers ({len(papers)})")
        for fname, p in papers.items():
            if not _matches_filters(p.get("title") or fname, p.get("created_at"), "Uploaded Papers", title_q, date_q, cat_q):
                continue
            with st.expander(f"{p.get('title') or fname} — {p['created_at'].strftime('%Y-%m-%d %H:%M') if p.get('created_at') else ''}"):
                st.write(f"File: `{fname}` | Pages: {p.get('pages')} | Field: {p.get('research_field')}")
                c1, c2, c3 = st.columns(3)
                if c1.button("Reopen in Analysis", key=f"h_reopen_{p['id']}"):
                    st.session_state["selected_paper_name"] = fname
                    st.session_state["nav_page"] = "Research Analysis"
                    st.rerun()
                pdf_raw = get_paper_pdf_bytes(user.id, p["id"])
                if pdf_raw:
                    c2.download_button(
                        "Download PDF",
                        data=pdf_raw,
                        file_name=fname,
                        mime="application/pdf",
                        key=f"h_dl_{p['id']}",
                    )
                if c3.button("Delete Paper", key=f"h_del_p_{p['id']}"):
                    delete_paper_from_rag(user.id, p["id"])
                    delete_uploaded_paper(user.id, p["id"])
                    st.rerun()

    # 1b. Recently Viewed Papers
    if cat_q in ("All", "Recently Viewed"):
        st.write(f"### 👁️ Recently Viewed Papers ({len(recently_viewed)})")
        if recently_viewed:
            rv_df = pd.DataFrame(recently_viewed)
            st.dataframe(rv_df, width="stretch", hide_index=True)
        else:
            st.caption("Open a paper in Summary or Analysis to track recently viewed papers.")

    # 2. Summaries
    if cat_q in ("All", "Summaries"):
        st.write(f"### 📝 Paper Summaries ({len(summaries)})")
        for s in summaries:
            if not _matches_filters(s["paper_title"], s["created_at"], "Summaries", title_q, date_q, cat_q):
                continue
            with st.expander(f"{s['paper_title']} ({s['summary_type']}) — {s['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                st.write(s["summary_text"])
                c1, c2 = st.columns(2)
                c1.download_button(
                    "Download Summary PDF",
                    data=text_report_to_pdf_bytes(f"Summary: {s['paper_title']}", [{"heading": "Summary", "body": s["summary_text"]}]),
                    file_name=f"summary_{s['id']}.pdf",
                    mime="application/pdf",
                    key=f"dl_sum_{s['id']}",
                )
                if c2.button("Delete Summary", key=f"del_sum_{s['id']}"):
                    delete_summary(user.id, s["id"])
                    st.rerun()

    # 3. Analyses
    if cat_q in ("All", "Analyses"):
        st.write(f"### 🔎 Structured Paper Analyses ({len(analyses)})")
        for a in analyses:
            if not _matches_filters(a["paper_title"], a["created_at"], "Analyses", title_q, date_q, cat_q):
                continue
            with st.expander(f"{a['paper_title']} — {a['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                st.json(a["analysis"])
                c1, c2 = st.columns(2)
                sections = [{"heading": k.replace("_", " ").title(), "body": str(v)} for k, v in a["analysis"].items()]
                c1.download_button(
                    "Download Analysis PDF",
                    data=text_report_to_pdf_bytes(f"Analysis: {a['paper_title']}", sections),
                    file_name=f"analysis_{a['id']}.pdf",
                    mime="application/pdf",
                    key=f"dl_ana_{a['id']}",
                )
                if c2.button("Delete Analysis", key=f"del_ana_{a['id']}"):
                    delete_analysis(user.id, a["id"])
                    st.rerun()

    # 4. Research Gaps
    if cat_q in ("All", "Research Gaps"):
        st.write(f"### 🧩 Saved Research Gaps ({len(gaps)})")
        for g in gaps:
            if not _matches_filters(g["paper_title"] + " " + g["category"], g["created_at"], "Research Gaps", title_q, date_q, cat_q):
                continue
            with st.expander(f"[{g['gap_type']}] {g['paper_title']} — {g['category']}"):
                st.write(g["ai_report"] or g["statement"])
                if g.get("future_direction"):
                    st.write(f"**Suggested Direction:** {g['future_direction']}")
                c1, c2 = st.columns(2)
                c1.download_button(
                    "Download Gap Report TXT",
                    data=g["ai_report"] or g["statement"],
                    file_name=f"gap_{g['id']}.txt",
                    mime="text/plain",
                    key=f"dl_gap_{g['id']}",
                )
                if c2.button("Delete Gap Record", key=f"del_gap_{g['id']}"):
                    delete_gap(user.id, g["id"])
                    st.rerun()

    # 5. Chatbot Conversations
    if cat_q in ("All", "Chatbot"):
        st.write(f"### 🤖 ResearchMate AI Conversations ({len(convs)})")
        for c in convs:
            if not _matches_filters(c["title"], c["updated_at"], "Chatbot", title_q, date_q, cat_q):
                continue
            with st.expander(f"{c['title']} ({c['message_count']} msgs, mode: {c['mode']})"):
                msgs = get_conversation_messages(user.id, c["conversation_id"])
                for m in msgs:
                    st.markdown(f"**{m['role'].title()}:** {m['message'][:300]}")
                b1, b2 = st.columns(2)
                if b1.button("Open in Chatbot", key=f"open_chat_{c['conversation_id']}"):
                    st.session_state["active_conversation_id"] = c["conversation_id"]
                    st.session_state["nav_page"] = "ResearchMate AI Chatbot"
                    st.rerun()
                if b2.button("Delete Conversation", key=f"del_chat_{c['conversation_id']}"):
                    delete_conversation(user.id, c["conversation_id"])
                    st.rerun()

    # 6. Search History
    if cat_q in ("All", "API Searches"):
        st.write(f"### 🌐 Academic API Search History ({len(searches)})")
        for sh in searches:
            if not _matches_filters(sh["query"], sh["created_at"], "API Searches", title_q, date_q, cat_q):
                continue
            with st.expander(f"'{sh['query']}' ({sh['result_count']} results via {sh['sources_used']}) — {sh['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                if sh["results"]:
                    df = pd.DataFrame([
                        {"Title": r.get("title"), "Year": r.get("publication_year"), "Source": r.get("source"), "DOI": r.get("doi")}
                        for r in sh["results"]
                    ])
                    st.dataframe(df, width="stretch", hide_index=True)
                c1, c2 = st.columns(2)
                if c1.button("Restore Search in Explorer", key=f"reopen_sr_{sh['id']}"):
                    st.session_state["discovered_papers"] = sh["results"]
                    st.session_state["nav_page"] = "Research Paper Explorer"
                    st.rerun()
                if c2.button("Delete Search Record", key=f"del_sr_{sh['id']}"):
                    delete_search_history(user.id, sh["id"])
                    st.rerun()

    # 7. Dashboard Snapshots
    if cat_q in ("All", "Dashboard Snapshots"):
        st.write(f"### 📊 Saved Dashboard Analytics Snapshots ({len(snapshots)})")
        for snap in snapshots:
            if not _matches_filters(snap["snapshot_name"], snap["created_at"], "Dashboard Snapshots", title_q, date_q, cat_q):
                continue
            with st.expander(f"{snap['snapshot_name']} — {snap['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                st.json({"kpis": snap["kpis"], "filters": snap["filters"]})
                c1, c2 = st.columns(2)
                c1.download_button(
                    "Download Snapshot CSV",
                    data=dataframe_to_csv_bytes(pd.DataFrame([snap["kpis"]])),
                    file_name=f"snapshot_{snap['id']}.csv",
                    mime="text/csv",
                    key=f"dl_snap_{snap['id']}",
                )
                if c2.button("Delete Snapshot", key=f"del_snap_{snap['id']}"):
                    delete_dashboard_snapshot(user.id, snap["id"])
                    st.rerun()


def render_saved_research_page(user) -> None:
    st.subheader("⭐ Saved & Favourite Research Papers")
    saved = get_saved_research(user.id)

    if not saved:
        st.info("No saved papers yet. Use **Research Paper Explorer** to bookmark favourites or add papers to your library.")
        return

    only_fav = st.checkbox("Show Favourites Only", value=False)
    items = [s for s in saved if (not only_fav or s.get("is_favorite"))]

    for item in items:
        badge = "⭐ Favourite" if item.get("is_favorite") else "📚 Library"
        with st.expander(f"{badge} | {item['title']} ({item.get('publication_year') or 'N/A'})"):
            st.write(f"**Authors:** {', '.join(item.get('authors') or []) or 'Unavailable'}")
            st.write(f"**Venue:** {item.get('journal_or_venue') or 'Unavailable'} | **DOI:** {item.get('doi') or 'Unavailable'} | **Citations:** {item.get('citation_count') if item.get('citation_count') is not None else 'Unavailable'}")
            if item.get("abstract"):
                st.write(item["abstract"])
            notes = st.text_area("Research Notes", value=item.get("notes") or "", key=f"notes_{item['id']}")
            c1, c2, c3 = st.columns(3)
            if c1.button("Save Notes", key=f"savenote_{item['id']}"):
                update_saved_research(user.id, item["id"], notes=notes)
                st.success("Notes updated.")
            if c2.button("Toggle Favourite", key=f"togfav_{item['id']}"):
                update_saved_research(user.id, item["id"], is_favorite=not item.get("is_favorite"))
                st.rerun()
            if c3.button("Delete", key=f"delsav_{item['id']}"):
                delete_saved_research(user.id, item["id"])
                st.rerun()
