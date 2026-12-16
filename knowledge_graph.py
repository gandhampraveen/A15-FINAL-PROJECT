"""Multi-entity interactive Knowledge Graph builder using NetworkX and PyVis."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
from pyvis.network import Network

from config import OUTPUTS_DIR
from services.pdf_service import KNOWN_ALGORITHMS, KNOWN_TECHNOLOGIES, extract_entities

TOPICS = {
    "Large Language Models": ["large language model", "llm", "gpt", "llama"],
    "Knowledge Graphs": ["knowledge graph", "knowledge graphs", "ontology", "sparql"],
    "Natural Language Processing": ["natural language processing", "nlp", "text mining"],
    "Machine Learning": ["machine learning", "deep learning", "supervised learning"],
    "Research Gaps": ["research gap", "future work", "future research", "limitations", "open problem"],
    "Citation Analysis": ["citation analysis", "citation network", "bibliometric"],
    "Information Extraction": ["information extraction", "entity extraction", "named entity"],
    "Computer Vision": ["computer vision", "image classification", "object detection"],
    "Cybersecurity": ["cybersecurity", "intrusion detection", "vulnerability"],
}

RESEARCH_METHODS = [
    "Retrieval-Augmented Generation",
    "Supervised Classification",
    "Clustering",
    "Graph Analysis",
    "Cross-Validation",
    "Topic Modeling",
    "Named Entity Recognition",
    "Comparative Evaluation",
]

NODE_COLORS = {
    "paper": "#F59E0B",
    "author": "#10B981",
    "topic": "#3B82F6",
    "algorithm": "#8B5CF6",
    "technology": "#EC4899",
    "method": "#06B6D4",
}

NODE_SIZES = {
    "paper": 28,
    "author": 20,
    "topic": 24,
    "algorithm": 18,
    "technology": 18,
    "method": 18,
}


def build_knowledge_graph(
    papers: Dict[str, Dict[str, Any]],
    include_types: Optional[List[str]] = None,
    saved_papers: Optional[List[Dict[str, Any]]] = None,
) -> nx.Graph:
    """Build an interactive multi-entity graph connecting papers, authors, topics, algorithms, technologies, and methods."""
    allowed = set(include_types or ["paper", "author", "topic", "algorithm", "technology", "method"])
    graph = nx.Graph()

    unified_items: List[Dict[str, Any]] = []
    for filename, paper in (papers or {}).items():
        unified_items.append({
            "label": paper.get("title") or filename,
            "node_key": f"Paper: {filename}",
            "text": paper.get("text") or "",
            "authors": paper.get("authors") or [],
            "topics": paper.get("topics") or [],
            "source": "Uploaded PDF",
        })

    for sp in (saved_papers or []):
        title = sp.get("title") or "Saved Paper"
        unified_items.append({
            "label": title,
            "node_key": f"Paper: {title[:70]}",
            "text": f"{title} {sp.get('abstract', '')}",
            "authors": sp.get("authors") or [],
            "topics": sp.get("topics") or [],
            "source": sp.get("source") or "Saved Research",
        })

    for item in unified_items:
        paper_node = item["node_key"]
        label = item["label"]
        text = item["text"]
        low = text.lower()

        if "paper" in allowed:
            graph.add_node(
                paper_node,
                label=label[:45] + ("..." if len(label) > 45 else ""),
                full_label=label,
                node_type="paper",
                title=f"Paper: {label} ({item['source']})",
            )

        # Authors
        if "author" in allowed and "paper" in allowed:
            for auth in item["authors"][:6]:
                auth_clean = auth.strip()
                if not auth_clean:
                    continue
                auth_node = f"Author: {auth_clean}"
                graph.add_node(
                    auth_node,
                    label=auth_clean,
                    full_label=auth_clean,
                    node_type="author",
                    title=f"Author: {auth_clean}",
                )
                graph.add_edge(paper_node, auth_node, weight=2, relation="authored_by", title="Authored")

        # Topics
        matched_topics = []
        for topic, keywords in TOPICS.items():
            count = sum(len(re.findall(re.escape(kw), low)) for kw in keywords)
            if count > 0 or topic in item.get("topics", []):
                matched_topics.append((topic, max(1, count)))

        if "topic" in allowed and "paper" in allowed:
            for topic, count in matched_topics:
                graph.add_node(
                    topic,
                    label=topic,
                    full_label=topic,
                    node_type="topic",
                    title=f"Topic: {topic} ({count} matches)",
                )
                graph.add_edge(paper_node, topic, weight=count, relation="discusses_topic", title=f"{count} matches")

        # Algorithms
        if "algorithm" in allowed and "paper" in allowed:
            for alg in extract_entities(text, KNOWN_ALGORITHMS):
                alg_node = f"Algorithm: {alg}"
                graph.add_node(
                    alg_node,
                    label=alg,
                    full_label=alg,
                    node_type="algorithm",
                    title=f"Algorithm: {alg}",
                )
                graph.add_edge(paper_node, alg_node, weight=2, relation="uses_algorithm", title="Uses algorithm")

        # Technologies
        if "technology" in allowed and "paper" in allowed:
            for tech in extract_entities(text, KNOWN_TECHNOLOGIES):
                tech_node = f"Tech: {tech}"
                graph.add_node(
                    tech_node,
                    label=tech,
                    full_label=tech,
                    node_type="technology",
                    title=f"Technology: {tech}",
                )
                graph.add_edge(paper_node, tech_node, weight=2, relation="uses_technology", title="Uses technology")

        # Research Methods
        if "method" in allowed and "paper" in allowed:
            for method in RESEARCH_METHODS:
                if method.lower() in low:
                    m_node = f"Method: {method}"
                    graph.add_node(
                        m_node,
                        label=method,
                        full_label=method,
                        node_type="method",
                        title=f"Method: {method}",
                    )
                    graph.add_edge(paper_node, m_node, weight=2, relation="applies_method", title="Applies method")

    # Topic co-occurrence edges
    topic_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "topic"]
    paper_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "paper"]
    for i, t_a in enumerate(topic_nodes):
        for t_b in topic_nodes[i + 1:]:
            shared = sum(1 for p in paper_nodes if graph.has_edge(p, t_a) and graph.has_edge(p, t_b))
            if shared > 0:
                graph.add_edge(t_a, t_b, weight=shared, relation="co_occurs", title=f"Shared in {shared} paper(s)")

    return graph


def filter_graph_by_query(graph: nx.Graph, search_query: str) -> nx.Graph:
    if not search_query or not search_query.strip():
        return graph
    q = search_query.strip().lower()
    matched = [
        n for n, d in graph.nodes(data=True)
        if q in str(d.get("full_label", n)).lower() or q in str(d.get("node_type", "")).lower()
    ]
    if not matched:
        return nx.Graph()
    keep = set(matched)
    for m in matched:
        keep.update(graph.neighbors(m))
    return graph.subgraph(keep).copy()


def save_knowledge_graph(
    graph: nx.Graph,
    output_file: Optional[str] = None,
    dark_mode: bool = False,
) -> str:
    bgcolor = "#0F172A" if dark_mode else "#FFFFFF"
    font_color = "#F8FAFC" if dark_mode else "#1E293B"

    net = Network(
        height="650px",
        width="100%",
        bgcolor=bgcolor,
        font_color=font_color,
    )
    net.barnes_hut(gravity=-3500, central_gravity=0.35, spring_length=130)

    for node, data in graph.nodes(data=True):
        ntype = data.get("node_type", "topic")
        net.add_node(
            node,
            label=data.get("label", node),
            title=data.get("title", node),
            color=NODE_COLORS.get(ntype, "#64748B"),
            size=NODE_SIZES.get(ntype, 20),
            shape="dot",
        )

    for source, target, data in graph.edges(data=True):
        net.add_edge(
            source,
            target,
            title=data.get("title", ""),
            value=max(1, data.get("weight", 1)),
        )

    target_path = Path(output_file) if output_file else (OUTPUTS_DIR / "knowledge_graph.html")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(target_path))
    return str(target_path)
