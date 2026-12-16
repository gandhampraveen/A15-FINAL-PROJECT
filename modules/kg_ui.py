"""Interactive Multi-Entity Knowledge Graph UI module."""

from collections import Counter

import networkx as nx
import pandas as pd
import streamlit as st

from config import OUTPUTS_DIR
from knowledge_graph import (
    NODE_COLORS,
    build_knowledge_graph,
    filter_graph_by_query,
    save_knowledge_graph,
)
from services.history_service import get_saved_research, get_user_papers


def render_knowledge_graph_page(user) -> None:
    st.subheader("🕸️ Interactive Multi-Entity Research Knowledge Graph")
    st.caption(
        "Explore connections across Papers, Authors, Research Topics, Algorithms, Technologies, and Research Methods."
    )

    papers = get_user_papers(user.id)
    st.session_state["papers"] = papers
    saved = get_saved_research(user.id)

    if not papers and not saved:
        st.warning("Upload PDFs or save papers from Research Paper Explorer first.")
        return

    c1, c2 = st.columns([2, 1])
    include_types = c1.multiselect(
        "Entity Types to Include",
        options=["paper", "author", "topic", "algorithm", "technology", "method"],
        default=["paper", "author", "topic", "algorithm", "technology", "method"],
    )
    include_saved = c2.checkbox("Include Saved Explorer Papers", value=True)
    search_query = st.text_input(
        "Search / Focus Node (Paper, Author, Topic, Algorithm, Technology, Method)",
        placeholder="e.g., Knowledge Graph, Transformer, BERT, Python...",
    )

    graph = build_knowledge_graph(
        papers=papers,
        include_types=include_types,
        saved_papers=saved if include_saved else None,
    )
    if search_query.strip():
        graph = filter_graph_by_query(graph, search_query)

    m1, m2, m3 = st.columns(3)
    m1.metric("Graph Nodes", graph.number_of_nodes())
    m2.metric("Graph Connections", graph.number_of_edges())
    clusters = nx.number_connected_components(graph) if graph.number_of_nodes() > 0 else 0
    m3.metric("Topic Clusters", clusters)

    # Legend
    legend_html = " ".join(
        f'<span class="badge" style="border-left: 6px solid {color};">{ntype.title()}</span>'
        for ntype, color in NODE_COLORS.items()
        if ntype in include_types
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    if graph.number_of_nodes() == 0:
        st.warning("No matching nodes or topics were detected for the selected filters.")
        return

    dark_mode = st.session_state.get("theme", "light") == "dark"
    out_path = str(OUTPUTS_DIR / f"knowledge_graph_user_{user.id}.html")
    html_file = save_knowledge_graph(graph, output_file=out_path, dark_mode=dark_mode)

    with open(html_file, "r", encoding="utf-8") as f:
        html_content = f.read()

    st.iframe(html_content, height=660)

    # Interactive Node Inspector
    st.markdown("---")
    st.write("### 🔍 Node & Cluster Explorer")
    node_labels = {
        f"[{data.get('node_type', 'node').upper()}] {data.get('full_label', n)}": n
        for n, data in graph.nodes(data=True)
    }
    selected_display = st.selectbox("Select a node to inspect connected entities", sorted(node_labels.keys()))
    if selected_display:
        node_key = node_labels[selected_display]
        node_data = graph.nodes[node_key]
        neighbors = list(graph.neighbors(node_key))
        st.write(f"**Selected:** `{node_data.get('full_label', node_key)}` ({node_data.get('node_type')})")
        if neighbors:
            nb_rows = [
                {
                    "Connected Entity": graph.nodes[nb].get("full_label", nb),
                    "Type": graph.nodes[nb].get("node_type", ""),
                    "Relationship": graph[node_key][nb].get("relation", "connected"),
                    "Details": graph[node_key][nb].get("title", ""),
                }
                for nb in neighbors
            ]
            st.dataframe(pd.DataFrame(nb_rows), width="stretch", hide_index=True)

        type_counts = Counter(graph.nodes[nb].get("node_type", "other") for nb in neighbors)
        st.caption("Connected breakdown: " + ", ".join(f"{k}: {v}" for k, v in type_counts.items()))

    st.download_button(
        "Download Interactive Knowledge Graph (HTML)",
        data=html_content,
        file_name="knowledge_graph.html",
        mime="text/html",
    )
