"""Home, Main Analytics Dashboard (KPIs & A-G sections), Research Trends, Trending Topics, and Author Analytics."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import APP_NAME, APP_TAGLINE
from modules.styles import get_theme_palette, render_hero, render_kpi_card
from services.analytics_service import (
    apply_corpus_filters,
    build_unified_corpus,
    compute_author_analytics,
    compute_field_distribution,
    compute_kpis,
    compute_topic_distribution,
    compute_trending_topics,
    compute_yearly_trends,
)
from services.export_service import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    dataframe_to_pdf_bytes,
    multi_sheet_excel_bytes,
)
from services.history_service import (
    get_saved_research,
    get_user_gaps,
    get_user_papers,
    save_dashboard_snapshot,
)
from services.pdf_service import calculate_trends


def _load_corpus(user_id: int):
    uploaded = get_user_papers(user_id)
    st.session_state["papers"] = uploaded
    saved = get_saved_research(user_id)
    discovered = st.session_state.get("discovered_papers", [])
    records = build_unified_corpus(uploaded, saved, discovered)
    gaps = get_user_gaps(user_id)
    return uploaded, saved, records, gaps


def render_home_page(user) -> None:
    render_hero(APP_NAME, APP_TAGLINE)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="paper-card">
                <h4>🌐 Live Academic Discovery</h4>
                <p>Query real publications, authors, citations, DOIs, and open-access PDFs across OpenAlex, Crossref, Semantic Scholar, and arXiv.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="paper-card">
                <h4>🤖 ResearchMate AI (RAG)</h4>
                <p>Chat with uploaded PDFs using ChromaDB vector retrieval and Ollama Llama 3.2 with page-level citations and grounded answers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="paper-card">
                <h4>📈 Trends, Gaps & Knowledge Graph</h4>
                <p>Track emerging topics, inspect author collaboration networks, detect research gaps, and explore multi-entity knowledge graphs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if user:
        uploaded, saved, records, gaps = _load_corpus(user.id)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Uploaded PDFs", str(len(uploaded)))
        with k2:
            render_kpi_card("Saved / Discovered", str(len(saved)))
        with k3:
            render_kpi_card("Unified Corpus", str(len(records)))
        with k4:
            render_kpi_card("Saved Gap Records", str(len(gaps)))

        st.info("Use the sidebar to open **Main Dashboard**, **Research Paper Explorer**, **Upload Research Papers**, or **ResearchMate AI Chatbot**.")
    else:
        st.info("Sign in or create a free researcher account on **Login / Registration** to unlock your private workspace, persistent history, and AI research tools.")
        if st.button("🔐 Go to Login / Registration", type="primary"):
            st.session_state["nav_page"] = "Login / Registration"
            st.rerun()


def render_main_dashboard(user) -> None:
    st.subheader("📊 Advanced Research Analytics Dashboard")
    palette = get_theme_palette(st.session_state.get("theme", "light"))
    template = palette["plotly_template"]

    uploaded, saved, records, gaps = _load_corpus(user.id)

    if not records:
        st.warning("Your research corpus is currently empty. Upload PDFs or search & save papers in **Research Paper Explorer** to populate analytics.")
        return

    # G. Global Dashboard Filters
    all_years = sorted({int(r["publication_year"]) for r in records if r.get("publication_year") is not None})
    all_topics = sorted({t for r in records for t in r.get("topics", [])})
    all_authors = sorted({a for r in records for a in r.get("authors", [])})
    all_sources = sorted({s.strip() for r in records for s in (r.get("source") or "Unknown").split(",") if s.strip()})
    all_fields = sorted({r.get("research_field") or "Other" for r in records})

    with st.expander("🎛️ Global Dashboard Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        if len(all_years) >= 2:
            year_range = f1.slider("Publication Year Range", min_value=min(all_years), max_value=max(all_years), value=(min(all_years), max(all_years)))
        elif len(all_years) == 1:
            year_range = (all_years[0], all_years[0])
            f1.caption(f"Publication Year: {all_years[0]}")
        else:
            year_range = None
            f1.caption("No publication years detected in current corpus.")

        include_unknown_year = f1.checkbox("Include papers without publication year", value=True)
        selected_topics = f2.multiselect("Filter by Research Topic", all_topics)
        selected_fields = f3.multiselect("Filter by Research Category / Field", all_fields)

        f4, f5 = st.columns(2)
        selected_authors = f4.multiselect("Filter by Author", all_authors)
        selected_sources = f5.multiselect("Filter by Publication Source", all_sources)

    filtered = apply_corpus_filters(
        records,
        year_range=year_range,
        selected_topics=selected_topics,
        selected_authors=selected_authors,
        selected_sources=selected_sources,
        selected_fields=selected_fields,
        include_unknown_year=include_unknown_year,
    )

    if not filtered:
        st.warning("No papers match the selected global filters.")
        return

    # KPI Cards
    kpis = compute_kpis(filtered, total_gaps=len(gaps))
    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Total Research Papers", str(kpis["total_research_papers"]), "Uploaded PDFs")
    with r1[1]:
        render_kpi_card("Total Publications", str(kpis["total_publications"]), "Uploaded + Discovered")
    with r1[2]:
        render_kpi_card("Total Unique Authors", str(kpis["total_unique_authors"]), "ID-aware count")
    with r1[3]:
        render_kpi_card("Total Research Topics", str(kpis["total_research_topics"]))

    r2 = st.columns(3)
    with r2[0]:
        render_kpi_card("Most Studied Topic", kpis["most_studied_topic"])
    with r2[1]:
        render_kpi_card("Newly Emerging Topics", str(kpis["newly_emerging_topics"]), "Fast-Growing / Emerging")
    with r2[2]:
        render_kpi_card("Research Gaps Identified", str(kpis["total_gaps_identified"]), "Saved gap statements")

    # A. Most Researched Topics
    st.markdown("---")
    st.write("### A. Most Researched Topics (Top 10)")
    topic_df = compute_topic_distribution(filtered, top_n=10)
    if not topic_df.empty:
        c1, c2 = st.columns(2)
        fig_bar = px.bar(
            topic_df.sort_values("Publication Count", ascending=True),
            x="Publication Count",
            y="Topic",
            orientation="h",
            title="Top 10 Topics by Publication Frequency",
            template=template,
            color="Publication Count",
        )
        c1.plotly_chart(fig_bar, width="stretch")

        fig_pie = px.pie(
            topic_df,
            names="Topic",
            values="Publication Count",
            title="Topic Distribution",
            template=template,
            hole=0.35,
        )
        c2.plotly_chart(fig_pie, width="stretch")
        st.dataframe(topic_df, width="stretch", hide_index=True)

    # B. Research Publication Trends
    st.markdown("---")
    st.write("### B. Research Publication Trends Over Time")
    yearly_df, topic_yearly_df = compute_yearly_trends(filtered)
    if not yearly_df.empty:
        c1, c2 = st.columns(2)
        fig_year = px.area(
            yearly_df,
            x="Year",
            y="Publications",
            markers=True,
            title="Yearly Publication Volume",
            template=template,
        )
        c1.plotly_chart(fig_year, width="stretch")

        if not topic_yearly_df.empty:
            fig_ty = px.line(
                topic_yearly_df,
                x="Year",
                y="Publications",
                color="Topic",
                markers=True,
                title="Topic-Wise Yearly Growth",
                template=template,
            )
            c2.plotly_chart(fig_ty, width="stretch")
    else:
        st.info("Add papers with publication years (via Research Paper Explorer or PDF metadata) to render yearly timelines.")

    # C & E Side by side: Trending Topics & Field Distribution
    st.markdown("---")
    c_trend, c_field = st.columns(2)
    trending_df, trend_meta = compute_trending_topics(filtered)
    with c_trend:
        st.write("### C. Trending Research Topics")
        st.caption(trend_meta["note"])
        if not trending_df.empty:
            st.dataframe(trending_df.head(10), width="stretch", hide_index=True)

    field_df = compute_field_distribution(filtered)
    with c_field:
        st.write("### E. Research Field Distribution")
        if not field_df.empty:
            fig_field = px.pie(field_df, names="Research Field", values="Count", title="Field Breakdown", template=template)
            st.plotly_chart(fig_field, width="stretch")

    # Frequently Used Technologies across corpus
    from services.pdf_service import KNOWN_TECHNOLOGIES, KNOWN_ALGORITHMS, extract_entities
    from collections import Counter as _Counter
    tech_counts = _Counter()
    for rec in filtered:
        txt = f"{rec.get('title', '')} {rec.get('abstract', '')}"
        if rec.get("filename") and rec["filename"] in uploaded:
            txt = uploaded[rec["filename"]].get("text", txt)
        for tech in extract_entities(txt, KNOWN_TECHNOLOGIES + KNOWN_ALGORITHMS):
            tech_counts[tech] += 1
    if tech_counts:
        st.markdown("---")
        st.write("### 🛠️ Frequently Used Technologies & Algorithms")
        tech_df = pd.DataFrame([{"Technology / Algorithm": k, "Papers": v} for k, v in tech_counts.most_common(12)])
        st.plotly_chart(
            px.bar(tech_df.sort_values("Papers", ascending=True), x="Papers", y="Technology / Algorithm", orientation="h", template=template),
            width="stretch",
        )

    # D & F: Author preview & Export / Snapshot
    st.markdown("---")
    author_df, _ = compute_author_analytics(filtered)
    st.write("### D. Top Contributing Authors")
    if not author_df.empty:
        st.dataframe(author_df.head(10), width="stretch", hide_index=True)
    else:
        st.info("No author metadata available in the filtered papers.")

    st.markdown("---")
    st.write("### 💾 Save Snapshot & Export Analytics")
    sc1, sc2 = st.columns([2, 1])
    snap_name = sc1.text_input("Snapshot Name", value="Literature Analytics Snapshot")
    if sc2.button("Save Snapshot to History", type="primary"):
        save_dashboard_snapshot(
            user_id=user.id,
            snapshot_name=snap_name,
            filters={
                "year_range": list(year_range) if year_range else None,
                "topics": selected_topics,
                "fields": selected_fields,
                "authors": selected_authors,
                "sources": selected_sources,
            },
            kpis=kpis,
        )
        st.success("Dashboard snapshot saved to Research History.")

    e1, e2, e3 = st.columns(3)
    e1.download_button(
        "Export Multi-Sheet Excel",
        data=multi_sheet_excel_bytes({
            "Topics": topic_df,
            "Yearly Trends": yearly_df,
            "Trending Topics": trending_df,
            "Authors": author_df,
            "Fields": field_df,
        }),
        file_name="dashboard_analytics.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    e2.download_button(
        "Export Topics CSV",
        data=dataframe_to_csv_bytes(topic_df if not topic_df.empty else pd.DataFrame([kpis])),
        file_name="dashboard_topics.csv",
        mime="text/csv",
    )
    e3.download_button(
        "Export Dashboard PDF",
        data=dataframe_to_pdf_bytes("Research Analytics Dashboard Summary", trending_df if not trending_df.empty else topic_df),
        file_name="dashboard_analytics.pdf",
        mime="application/pdf",
    )


def render_research_trends_page(user) -> None:
    st.subheader("📈 Research Trends & Keyword Evolution")
    palette = get_theme_palette(st.session_state.get("theme", "light"))
    template = palette["plotly_template"]

    uploaded, _, records, _ = _load_corpus(user.id)
    if not records:
        st.warning("Upload PDFs or discover papers first.")
        return

    yearly_df, topic_yearly_df = compute_yearly_trends(records, top_n_topics=8)
    if not yearly_df.empty:
        st.write("### Yearly Publication Activity")
        st.plotly_chart(
            px.line(yearly_df, x="Year", y="Publications", markers=True, template=template, title="Publications per Year"),
            width="stretch",
        )
        if not topic_yearly_df.empty:
            st.plotly_chart(
                px.area(topic_yearly_df, x="Year", y="Publications", color="Topic", template=template, title="Topic Activity Over Time"),
                width="stretch",
            )

    if uploaded:
        st.write("### Uploaded Paper Keyword Frequency Matrix")
        trends_df = calculate_trends(uploaded)
        st.dataframe(trends_df, width="stretch", hide_index=True)
        topic_cols = [c for c in trends_df.columns if c != "Paper"]
        melted = trends_df.melt(id_vars=["Paper"], value_vars=topic_cols, var_name="Topic", value_name="Mentions")
        st.plotly_chart(
            px.bar(melted, x="Topic", y="Mentions", color="Paper", barmode="group", template=template),
            width="stretch",
        )
        c1, c2 = st.columns(2)
        c1.download_button("Download Trends CSV", data=dataframe_to_csv_bytes(trends_df), file_name="research_trends.csv", mime="text/csv")
        c2.download_button(
            "Download Trends Excel",
            data=dataframe_to_excel_bytes(trends_df, sheet_name="Research Trends"),
            file_name="research_trends.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def render_trending_topics_page(user) -> None:
    st.subheader("🔥 Trending, Emerging & Declining Research Topics")
    palette = get_theme_palette(st.session_state.get("theme", "light"))
    template = palette["plotly_template"]

    _, _, records, _ = _load_corpus(user.id)
    if not records:
        st.warning("Upload PDFs or search papers in Research Paper Explorer to analyze trending topics.")
        return

    trending_df, meta = compute_trending_topics(records)
    st.info(meta["note"])
    if trending_df.empty:
        st.info("No topic data available yet.")
        return

    st.dataframe(trending_df, width="stretch", hide_index=True)

    valid_growth = trending_df.dropna(subset=["Growth (%)"])
    if not valid_growth.empty:
        fig = px.bar(
            valid_growth,
            x="Growth (%)",
            y="Topic",
            color="Classification",
            orientation="h",
            title=f"Topic Growth Rate ({meta['previous_period']} vs {meta['current_period']})",
            template=template,
        )
        st.plotly_chart(fig, width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.download_button("Download CSV", data=dataframe_to_csv_bytes(trending_df), file_name="trending_topics.csv", mime="text/csv")
    c2.download_button(
        "Download Excel",
        data=dataframe_to_excel_bytes(trending_df, sheet_name="Trending Topics"),
        file_name="trending_topics.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    c3.download_button(
        "Download PDF",
        data=dataframe_to_pdf_bytes("Trending Research Topics Report", trending_df),
        file_name="trending_topics.pdf",
        mime="application/pdf",
    )


def render_author_analytics_page(user) -> None:
    st.subheader("👩‍🔬 Author & Collaboration Analytics")
    palette = get_theme_palette(st.session_state.get("theme", "light"))
    template = palette["plotly_template"]

    _, _, records, _ = _load_corpus(user.id)
    if not records:
        st.warning("Upload PDFs or discover papers first.")
        return

    author_df, collab_graph = compute_author_analytics(records)
    if author_df.empty:
        st.info("No author metadata detected yet. Try searching papers in Research Paper Explorer to pull verified author IDs.")
        return

    st.caption(
        "Authors with verified API identifiers (OpenAlex / ORCID / Semantic Scholar IDs) are kept distinct "
        "from same-name authors without IDs."
    )
    st.dataframe(author_df, width="stretch", hide_index=True)

    top_authors = author_df.head(15)
    st.plotly_chart(
        px.bar(
            top_authors.sort_values("Publications", ascending=True),
            x="Publications",
            y="Author",
            orientation="h",
            title="Top Contributing Authors",
            template=template,
        ),
        width="stretch",
    )

    if collab_graph.number_of_edges() > 0:
        import networkx as nx
        pos = nx.spring_layout(collab_graph, seed=42)
        edge_x, edge_y = [], []
        for u, v in collab_graph.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        node_x = [pos[n][0] for n in collab_graph.nodes()]
        node_y = [pos[n][1] for n in collab_graph.nodes()]
        node_text = [
            f"{collab_graph.nodes[n].get('label', n)} ({collab_graph.nodes[n].get('publications', 1)} pubs)"
            for n in collab_graph.nodes()
        ]

        fig_net = go.Figure(
            data=[
                go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1, color="#94A3B8"), hoverinfo="none"),
                go.Scatter(
                    x=node_x, y=node_y, mode="markers+text", text=[collab_graph.nodes[n].get("label", "") for n in collab_graph.nodes()],
                    textposition="top center", hovertext=node_text, hoverinfo="text",
                    marker=dict(size=12, color=palette["accent"]),
                ),
            ],
            layout=go.Layout(
                title="Author Collaboration Network",
                showlegend=False,
                template=template,
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            ),
        )
        st.plotly_chart(fig_net, width="stretch")

    st.download_button(
        "Download Author Analytics CSV",
        data=dataframe_to_csv_bytes(author_df),
        file_name="author_analytics.csv",
        mime="text/csv",
    )
