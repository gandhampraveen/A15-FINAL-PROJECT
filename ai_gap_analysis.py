"""AI-assisted research gap analysis using Cloud AI / Ollama and grounded passage extraction."""

import re
from collections import Counter
from typing import Any, Dict, List, Optional

from config import DEFAULT_OLLAMA_MODEL, OLLAMA_CHAT_URL
from services.pdf_service import detect_research_gaps, suggest_direction
from services.rag_service import call_llm_chat

OLLAMA_URL = OLLAMA_CHAT_URL
DEFAULT_MODEL = DEFAULT_OLLAMA_MODEL


def extract_relevant_passages(text: str, limit: int = 5, pages: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    keywords = [
        "limitation", "limitations", "future work",
        "future research", "further research",
        "research gap", "lack of", "not addressed",
        "not considered", "challenge", "challenges",
        "open problem", "underexplored", "however",
        "we leave", "unresolved",
    ]

    matches: List[str] = []
    seen = set()

    source_pages = pages if pages else [{"page": None, "text": text or ""}]
    for p_obj in source_pages:
        page_num = p_obj.get("page")
        cleaned = re.sub(r"\s+", " ", p_obj.get("text") or "")
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned):
            sentence = sentence.strip()
            if len(sentence.split()) < 8:
                continue
            lower = sentence.lower()
            if any(kw in lower for kw in keywords):
                normalized = re.sub(r"\W+", "", lower)
                if normalized not in seen:
                    seen.add(normalized)
                    prefix = f"[p. {page_num}] " if page_num else ""
                    matches.append(f"{prefix}{sentence[:650]}")
            if len(matches) >= limit:
                return matches

    if not matches:
        cleaned = re.sub(r"\s+", " ", text or "")
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        matches = [s.strip()[:650] for s in sentences if len(s.split()) >= 12][:2]

    return matches


def analyze_research_gaps(papers: Dict[str, Dict[str, Any]], model: str = DEFAULT_MODEL) -> str:
    if not papers:
        raise ValueError("Please select at least one research paper.")

    paper_sections = []
    for filename, paper in papers.items():
        text = paper.get("text", "")
        if not text.strip():
            continue
        passages = extract_relevant_passages(text, limit=6, pages=paper.get("page_texts"))
        excerpt_text = "\n".join(f"- {passage}" for passage in passages)
        paper_sections.append(f"PAPER: {filename}\nEXTRACTED PASSAGES:\n{excerpt_text}")

    if not paper_sections:
        raise ValueError("No readable text was found in the papers.")

    prompt = f"""
You are an assistant for scientific literature analysis.

Analyze these research paper excerpts and strictly separate evidence from hypotheses.

Use these exact headings:
A. Research Problem Overview
B. Cross-Paper Comparison
C. Limitations Explicitly Stated by Authors (include source paper & page if shown)
D. Future Work Explicitly Mentioned
E. AI-Inferred Research Opportunities (clearly label as AI-inferred, not author-stated)
F. Candidate Research Questions for Further Investigation (cite supporting paper & excerpt)
G. Additional Literature Verification Needed

Rules:
- Never invent quotations, results, DOIs, or paper details.
- Never claim a gap is novel or confirmed without checking recent external literature.
- If evidence is insufficient for a section, state that explicitly.

PAPER EXCERPTS:
{chr(10).join(paper_sections)}
"""

    answer, _, err = call_llm_chat(
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.2,
        max_tokens=1400,
    )
    if answer:
        return answer
    raise RuntimeError(
        err or "AI analysis service is unavailable. Configure AI_API_KEY in environment or start local Ollama."
    )


def find_underexplored_topics(papers: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidate_topics = [
        "Explainable AI", "Federated Learning", "Multimodal Learning",
        "Causal Inference", "Continual Learning", "Bias Mitigation",
        "Low-Resource NLP", "Graph Neural Networks", "Benchmark Standardization",
        "Privacy Preservation", "Real-Time Deployment", "Domain Adaptation",
    ]
    counts: Counter = Counter()
    paper_map: Dict[str, List[str]] = {t: [] for t in candidate_topics}

    for filename, paper in papers.items():
        low = (paper.get("text") or "").lower()
        for t in candidate_topics:
            hits = low.count(t.lower())
            counts[t] += hits
            if hits > 0:
                paper_map[t].append(filename)

    underexplored = []
    for t in candidate_topics:
        if counts[t] <= 1:
            underexplored.append({
                "topic": t,
                "mentions": counts[t],
                "papers": paper_map[t],
                "note": "Low or zero coverage in current uploaded papers (verify against external literature).",
            })
    return underexplored


def generate_grounded_gap_summary(papers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    author_limitations = []
    category_counts = Counter()
    category_papers: Dict[str, set] = {}

    for filename, paper in papers.items():
        gaps = detect_research_gaps(paper.get("text", ""), pages=paper.get("page_texts"))
        for g in gaps:
            author_limitations.append({
                "paper": filename,
                "page": g.get("page"),
                "statement": g["statement"],
                "categories": g["categories"],
                "directions": suggest_direction(g["categories"]),
            })
            for cat in g["categories"]:
                category_counts[cat] += 1
                category_papers.setdefault(cat, set()).add(filename)

    underexplored = find_underexplored_topics(papers)
    return {
        "author_limitations": author_limitations,
        "category_counts": category_counts,
        "category_papers": category_papers,
        "underexplored_topics": underexplored,
    }
