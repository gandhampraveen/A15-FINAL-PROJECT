"""Advanced NLP topic analytics, yearly trends, trending topic growth, and author analytics."""

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

from services.pdf_service import classify_research_field, extract_nlp_topics

SEED_TOPICS = {
    "Artificial Intelligence": ["artificial intelligence", "ai ", "intelligent system", "reasoning"],
    "Machine Learning": ["machine learning", "supervised learning", "unsupervised", "random forest", "xgboost", "svm"],
    "Deep Learning": ["deep learning", "neural network", "transformer", "cnn", "lstm", "attention mechanism"],
    "Natural Language Processing": ["natural language processing", "nlp", "text mining", "named entity", "tokenization"],
    "Large Language Models": ["large language model", "llm", "gpt", "llama", "rag", "retrieval-augmented", "prompt"],
    "Computer Vision": ["computer vision", "image segmentation", "object detection", "visual", "convolutional"],
    "Knowledge Graphs": ["knowledge graph", "ontology", "semantic web", "sparql", "triple", "entity linking"],
    "Cybersecurity": ["cybersecurity", "intrusion detection", "malware", "encryption", "vulnerability", "zero trust"],
    "Data Science": ["data science", "big data", "data mining", "predictive analytics", "visualization"],
    "Information Retrieval": ["information retrieval", "search engine", "ranking", "bm25", "vector search", "embedding"],
}


def extract_record_topics(title: str, abstract_or_text: str, existing_topics: Optional[List[str]] = None) -> List[str]:
    combined = f"{title} {abstract_or_text}".lower()
    detected: List[str] = []

    for topic, kws in SEED_TOPICS.items():
        if any(kw in combined for kw in kws):
            detected.append(topic)

    for t in existing_topics or []:
        clean = str(t).strip()
        if clean and clean not in detected:
            detected.append(clean)

    if not detected:
        nlp_terms = extract_nlp_topics([f"{title}. {abstract_or_text}"], top_k=3)
        detected.extend(nlp_terms)

    return detected[:8] if detected else ["General Scientific Literature"]


def build_unified_corpus(
    uploaded_papers: Dict[str, Dict[str, Any]],
    saved_papers: List[Dict[str, Any]],
    discovered_papers: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_keys = set()

    for filename, p in (uploaded_papers or {}).items():
        title = p.get("title") or filename
        text_snippet = p.get("abstract") or (p.get("text") or "")[:3000]
        topics = extract_record_topics(title, text_snippet, p.get("topics"))
        field = p.get("research_field") or classify_research_field(f"{title} {text_snippet}")
        authors = p.get("authors") or []
        author_objs = [{"name": a, "id": f"name:{a.lower()}"} for a in authors]

        key = f"upload:{filename.lower()}"
        seen_keys.add(key)
        records.append({
            "record_id": key,
            "title": title,
            "filename": filename,
            "authors": authors,
            "author_objs": author_objs,
            "publication_year": p.get("publication_year"),
            "topics": topics,
            "research_field": field,
            "source": p.get("source") or "Uploaded PDF",
            "citation_count": p.get("citation_count"),
            "journal_or_venue": p.get("journal_or_venue") or "",
            "abstract": text_snippet,
            "origin": "Uploaded",
        })

    for lst, origin in [(saved_papers or [], "Saved Library"), (discovered_papers or [], "Discovered API")]:
        for item in lst:
            title = item.get("title") or "Untitled"
            norm_key = re.sub(r"\W+", "", title.lower())
            if not norm_key or norm_key in seen_keys:
                continue
            seen_keys.add(norm_key)

            abstract = item.get("abstract") or ""
            topics = extract_record_topics(title, abstract, item.get("topics"))
            field = item.get("research_field") or classify_research_field(f"{title} {abstract} {' '.join(topics)}")
            authors = item.get("authors") or []
            raw_author_ids = item.get("author_ids") or []
            if raw_author_ids:
                author_objs = [
                    {
                        "name": a.get("name", ""),
                        "id": a.get("id") or f"unverified:{a.get('name', '').lower()}:{norm_key[:12]}",
                    }
                    for a in raw_author_ids
                    if a.get("name")
                ]
            else:
                # Avoid blindly merging distinct papers' homonymous authors when no ID exists
                venue_tag = (item.get("journal_or_venue") or norm_key[:10]).lower()
                author_objs = [{"name": a, "id": f"unverified:{a.lower()}:{venue_tag[:12]}"} for a in authors]

            records.append({
                "record_id": str(item.get("external_id") or norm_key),
                "title": title,
                "filename": "",
                "authors": authors,
                "author_objs": author_objs,
                "publication_year": item.get("publication_year"),
                "topics": topics,
                "research_field": field,
                "source": item.get("source") or origin,
                "citation_count": item.get("citation_count"),
                "journal_or_venue": item.get("journal_or_venue") or "",
                "abstract": abstract,
                "origin": origin,
            })

    return records


def apply_corpus_filters(
    records: List[Dict[str, Any]],
    year_range: Optional[Tuple[int, int]] = None,
    selected_topics: Optional[List[str]] = None,
    selected_authors: Optional[List[str]] = None,
    selected_sources: Optional[List[str]] = None,
    selected_fields: Optional[List[str]] = None,
    include_unknown_year: bool = True,
) -> List[Dict[str, Any]]:
    filtered = []
    for r in records:
        yr = r.get("publication_year")
        if year_range:
            if yr is None:
                if not include_unknown_year:
                    continue
            elif not (year_range[0] <= int(yr) <= year_range[1]):
                continue
        if selected_topics and not any(t in r.get("topics", []) for t in selected_topics):
            continue
        if selected_authors and not any(a in r.get("authors", []) for a in selected_authors):
            continue
        if selected_sources and not any(s.strip() in (r.get("source") or "") for s in selected_sources):
            continue
        if selected_fields and r.get("research_field") not in selected_fields:
            continue
        filtered.append(r)
    return filtered


def compute_kpis(records: List[Dict[str, Any]], total_gaps: int = 0) -> Dict[str, Any]:
    uploaded_count = sum(1 for r in records if r["origin"] == "Uploaded")
    unique_authors = {ao["id"] for r in records for ao in r.get("author_objs", []) if ao.get("name")}
    topic_counts = Counter(t for r in records for t in r.get("topics", []))
    most_studied = topic_counts.most_common(1)[0][0] if topic_counts else "N/A"

    trending_df, _ = compute_trending_topics(records)
    emerging_count = 0
    if not trending_df.empty:
        emerging_count = int(trending_df["Classification"].isin(["Fast-Growing", "Emerging"]).sum())

    return {
        "total_research_papers": uploaded_count,
        "total_publications": len(records),
        "total_unique_authors": len(unique_authors),
        "total_research_topics": len(topic_counts),
        "most_studied_topic": most_studied,
        "newly_emerging_topics": emerging_count,
        "total_gaps_identified": total_gaps,
    }


def compute_topic_distribution(records: List[Dict[str, Any]], top_n: int = 10) -> pd.DataFrame:
    topic_papers: Dict[str, int] = Counter()
    topic_uploads: Dict[str, int] = Counter()
    topic_citations: Dict[str, List[int]] = defaultdict(list)

    for r in records:
        for t in set(r.get("topics", [])):
            topic_papers[t] += 1
            if r["origin"] == "Uploaded":
                topic_uploads[t] += 1
            if r.get("citation_count") is not None:
                topic_citations[t].append(int(r["citation_count"]))

    rows = []
    for topic, count in topic_papers.most_common(top_n):
        cites = topic_citations.get(topic, [])
        rows.append({
            "Topic": topic,
            "Publication Count": count,
            "Uploaded Paper Count": topic_uploads.get(topic, 0),
            "Avg Citations": round(sum(cites) / len(cites), 1) if cites else None,
        })
    return pd.DataFrame(rows)


def compute_yearly_trends(records: List[Dict[str, Any]], top_n_topics: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dated = [r for r in records if r.get("publication_year") is not None]
    if not dated:
        return pd.DataFrame(), pd.DataFrame()

    year_counts = Counter(int(r["publication_year"]) for r in dated)
    yearly_df = pd.DataFrame(
        [{"Year": y, "Publications": c} for y, c in sorted(year_counts.items())]
    )

    top_topics = [t for t, _ in Counter(t for r in dated for t in r.get("topics", [])).most_common(top_n_topics)]
    topic_year_rows = []
    for y in sorted(year_counts.keys()):
        year_records = [r for r in dated if int(r["publication_year"]) == y]
        for topic in top_topics:
            cnt = sum(1 for r in year_records if topic in r.get("topics", []))
            topic_year_rows.append({"Year": y, "Topic": topic, "Publications": cnt})

    return yearly_df, pd.DataFrame(topic_year_rows)


def compute_trending_topics(records: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    dated = [r for r in records if r.get("publication_year") is not None]
    years = sorted({int(r["publication_year"]) for r in dated})

    if len(years) < 2:
        # Still list topics, explicitly marking insufficient historical data
        topic_counts = Counter(t for r in records for t in r.get("topics", []))
        rows = [
            {
                "Topic": topic,
                "Total Papers": count,
                "Previous Period": 0,
                "Current Period": count,
                "Growth (%)": None,
                "Avg Citations": None,
                "Classification": "Insufficient Historical Data",
            }
            for topic, count in topic_counts.most_common(15)
        ]
        return pd.DataFrame(rows), {
            "has_sufficient_history": False,
            "previous_period": "N/A",
            "current_period": str(years[0]) if years else "N/A",
            "note": "At least 2 distinct publication years are required to compute historical topic growth.",
        }

    mid_idx = len(years) // 2
    prev_years = set(years[:mid_idx])
    curr_years = set(years[mid_idx:])
    prev_label = f"{min(prev_years)}-{max(prev_years)}" if len(prev_years) > 1 else str(min(prev_years))
    curr_label = f"{min(curr_years)}-{max(curr_years)}" if len(curr_years) > 1 else str(min(curr_years))

    prev_counts: Counter = Counter()
    curr_counts: Counter = Counter()
    total_counts: Counter = Counter()
    citations_by_topic: Dict[str, List[int]] = defaultdict(list)

    for r in dated:
        yr = int(r["publication_year"])
        for t in set(r.get("topics", [])):
            total_counts[t] += 1
            if yr in prev_years:
                prev_counts[t] += 1
            elif yr in curr_years:
                curr_counts[t] += 1
            if r.get("citation_count") is not None:
                citations_by_topic[t].append(int(r["citation_count"]))

    rows = []
    for topic, total in total_counts.most_common(20):
        prev_c = prev_counts[topic]
        curr_c = curr_counts[topic]
        cites = citations_by_topic.get(topic, [])
        avg_cite = round(sum(cites) / len(cites), 1) if cites else None

        if total < 2:
            growth_pct = None
            classification = "Insufficient Historical Data"
        elif prev_c == 0 and curr_c >= 2:
            growth_pct = 100.0
            classification = "Emerging"
        elif prev_c == 0:
            growth_pct = None
            classification = "Insufficient Historical Data"
        else:
            growth_pct = round(((curr_c - prev_c) / prev_c) * 100.0, 1)
            if growth_pct >= 40.0:
                classification = "Fast-Growing"
            elif growth_pct > 10.0:
                classification = "Growing"
            elif growth_pct <= -15.0:
                classification = "Declining"
            else:
                classification = "Stable"

        rows.append({
            "Topic": topic,
            "Total Papers": total,
            f"Previous ({prev_label})": prev_c,
            f"Current ({curr_label})": curr_c,
            "Growth (%)": growth_pct,
            "Avg Citations": avg_cite,
            "Classification": classification,
        })

    return pd.DataFrame(rows), {
        "has_sufficient_history": True,
        "previous_period": prev_label,
        "current_period": curr_label,
        "note": (
            f"Publication growth compares {prev_label} vs {curr_label} by paper count. "
            "Avg Citations is reported separately to distinguish citation impact from publication growth."
        ),
    }


def compute_field_distribution(records: List[Dict[str, Any]]) -> pd.DataFrame:
    counts = Counter(r.get("research_field") or "Other" for r in records)
    return pd.DataFrame(
        [{"Research Field": field, "Count": cnt} for field, cnt in counts.most_common()]
    )


def compute_author_analytics(records: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, nx.Graph]:
    author_stats: Dict[str, Dict[str, Any]] = {}
    collab_graph = nx.Graph()

    for r in records:
        objs = r.get("author_objs", [])
        topics = r.get("topics", [])
        cite = r.get("citation_count")

        unique_in_paper = []
        for ao in objs:
            aid = ao.get("id")
            name = ao.get("name")
            if not aid or not name:
                continue
            is_verified_id = not aid.startswith("unverified:") and not aid.startswith("name:")
            display_label = name if is_verified_id else f"{name} (unverified ID)"

            if aid not in author_stats:
                author_stats[aid] = {
                    "Author": display_label,
                    "Author ID": aid if is_verified_id else "Not available",
                    "Publications": 0,
                    "Citations": [],
                    "Topics": Counter(),
                }
            author_stats[aid]["Publications"] += 1
            if cite is not None:
                author_stats[aid]["Citations"].append(int(cite))
            for t in topics:
                author_stats[aid]["Topics"][t] += 1

            collab_graph.add_node(aid, label=name, publications=author_stats[aid]["Publications"])
            unique_in_paper.append(aid)

        for i in range(len(unique_in_paper)):
            for j in range(i + 1, len(unique_in_paper)):
                a1, a2 = unique_in_paper[i], unique_in_paper[j]
                if collab_graph.has_edge(a1, a2):
                    collab_graph[a1][a2]["weight"] += 1
                else:
                    collab_graph.add_edge(a1, a2, weight=1)

    rows = []
    for stat in author_stats.values():
        top_topics = ", ".join(t for t, _ in stat["Topics"].most_common(3))
        total_cites = sum(stat["Citations"]) if stat["Citations"] else None
        rows.append({
            "Author": stat["Author"],
            "Author ID": stat["Author ID"],
            "Publications": stat["Publications"],
            "Total Citations": total_cites,
            "Top Research Topics": top_topics or "N/A",
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["Publications", "Author"], ascending=[False, True]).reset_index(drop=True)
    return df, collab_graph
