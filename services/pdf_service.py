"""PDF validation, text extraction, NLP summarization, 12-field analysis, and gap detection."""

import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from config import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, UPLOADS_DIR


# ============================================================
# 1. FILE VALIDATION & STORAGE
# ============================================================

def sanitize_filename(filename: str) -> str:
    base = Path(filename or "paper.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned[:200]


def validate_pdf_upload(filename: str, raw_bytes: bytes) -> Optional[str]:
    if not filename or not filename.lower().endswith(".pdf"):
        return f"'{filename}' is not a PDF file. Only .pdf files are supported."
    if not raw_bytes:
        return f"'{filename}' is empty."
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return f"'{filename}' exceeds the maximum upload limit of {MAX_UPLOAD_MB} MB."
    if not raw_bytes[:1024].lstrip().startswith(b"%PDF-"):
        return f"'{filename}' does not appear to have a valid PDF header."
    return None


def save_user_pdf_file(user_id: int, filename: str, raw_bytes: bytes) -> Tuple[str, str]:
    safe_name = sanitize_filename(filename)
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    user_dir = UPLOADS_DIR / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    dest = user_dir / f"{file_hash[:12]}_{safe_name}"
    dest.write_bytes(raw_bytes)
    return str(dest), file_hash


# ============================================================
# 2. PDF EXTRACTION (PAGE-AWARE)
# ============================================================

def extract_pdf_data(raw_bytes: bytes, fallback_filename: str = "paper.pdf") -> Dict[str, Any]:
    """Extract page-level text and embedded PDF metadata in a single pass."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: List[Dict[str, Any]] = []
    full_chunks: List[str] = []

    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        pages.append({"page": idx, "text": txt})
        if txt:
            full_chunks.append(txt)

    full_text = "\n".join(full_chunks)
    pdf_meta = reader.metadata or {}

    title = str(pdf_meta.get("/Title") or "").strip()
    if not title or title.lower() in ("untitled", "none"):
        title = _infer_title_from_first_page(pages[0]["text"] if pages else "", fallback_filename)

    author_raw = str(pdf_meta.get("/Author") or "").strip()
    authors = _parse_authors(author_raw) if author_raw else _infer_authors_from_first_page(pages[0]["text"] if pages else "")

    year = _infer_year(full_text[:3000])
    doi = _infer_doi(full_text[:4000])

    return {
        "page_count": len(reader.pages),
        "pages": pages,
        "full_text": full_text,
        "title": title,
        "authors": authors,
        "publication_year": year,
        "doi": doi,
    }


def _infer_title_from_first_page(first_page_text: str, fallback: str) -> str:
    lines = [ln.strip() for ln in (first_page_text or "").splitlines() if len(ln.strip()) > 8]
    for ln in lines[:8]:
        low = ln.lower()
        if any(skip in low for skip in ("arxiv:", "doi:", "http", "proceedings", "journal", "@", "abstract")):
            continue
        if 12 <= len(ln) <= 220:
            return ln
    return Path(fallback).stem.replace("_", " ")


def _parse_authors(raw: str) -> List[str]:
    parts = re.split(r"[;,&]|\band\b", raw)
    return [p.strip() for p in parts if 2 < len(p.strip()) < 80][:12]


def _infer_authors_from_first_page(first_page_text: str) -> List[str]:
    lines = [ln.strip() for ln in (first_page_text or "").splitlines() if ln.strip()]
    for ln in lines[1:7]:
        if "@" in ln or any(k in ln.lower() for k in ("university", "institute", "department", "abstract", "http")):
            continue
        if "," in ln and 5 < len(ln) < 160:
            candidates = _parse_authors(ln)
            if 1 <= len(candidates) <= 10 and all(len(c.split()) <= 5 for c in candidates):
                return candidates
    return []


def _infer_year(text: str) -> Optional[int]:
    years = re.findall(r"\b(19[89]\d|20[0-2]\d)\b", text or "")
    if years:
        return int(years[0])
    return None


def _infer_doi(text: str) -> str:
    match = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", text or "")
    return match.group(0).rstrip(".,;)") if match else ""


# ============================================================
# 3. SENTENCE PROCESSING & SUMMARIZATION (PRESERVED + ENHANCED)
# ============================================================

def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)


def find_sentences(text: str, keywords: List[str]) -> List[str]:
    results: List[str] = []
    for sentence in split_sentences(text):
        lower_sentence = sentence.lower()
        if any(keyword in lower_sentence for keyword in keywords):
            if len(sentence.split()) >= 6:
                results.append(sentence.strip())
    return list(dict.fromkeys(results))


def find_sentences_with_pages(
    pages: List[Dict[str, Any]],
    keywords: List[str],
    limit: int = 8,
) -> List[str]:
    results: List[str] = []
    seen = set()
    for page_obj in pages:
        page_num = page_obj.get("page", 1)
        for sentence in split_sentences(page_obj.get("text", "")):
            lower_sentence = sentence.lower()
            if len(sentence.split()) >= 6 and any(kw in lower_sentence for kw in keywords):
                norm = re.sub(r"\W+", "", lower_sentence)
                if norm not in seen:
                    seen.add(norm)
                    results.append(f"[p. {page_num}] {sentence.strip()}")
                if len(results) >= limit:
                    return results
    return results


def create_summary(text: str, number: int = 5) -> List[str]:
    sentences = [s for s in split_sentences(text) if len(s.split()) >= 8]
    if not sentences:
        return ["Not enough readable text to create a summary."]

    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    stop_words = set(ENGLISH_STOP_WORDS)
    frequencies = Counter(word for word in words if word not in stop_words)

    ranked_sentences = []
    for index, sentence in enumerate(sentences):
        sentence_words = re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())
        score = sum(frequencies[word] for word in sentence_words)
        ranked_sentences.append((index, score, sentence))

    ranked_sentences.sort(key=lambda item: item[1], reverse=True)
    selected = sorted(ranked_sentences[:number], key=lambda item: item[0])
    return [sentence for _, _, sentence in selected]


# ============================================================
# 4. NLP TOPIC EXTRACTION & FIELD CLASSIFICATION
# ============================================================

FIELD_KEYWORDS = {
    "Artificial Intelligence": [
        "artificial intelligence", "large language model", "llm", "generative ai",
        "agent", "reasoning", "knowledge graph", "transformer", "natural language processing",
    ],
    "Data Science": [
        "data science", "data mining", "analytics", "dataset", "predictive",
        "visualization", "clustering", "regression", "classification", "time series",
    ],
    "Computer Science": [
        "algorithm", "software", "distributed", "compiler", "database",
        "security", "cybersecurity", "network", "system", "computing",
    ],
    "Engineering": [
        "engineering", "hardware", "iot", "embedded", "robotics",
        "signal processing", "control system", "sensor", "architecture",
    ],
}

KNOWN_ALGORITHMS = [
    "Transformer", "BERT", "GPT", "Llama", "LSTM", "CNN", "RNN", "GNN",
    "Random Forest", "XGBoost", "SVM", "K-Means", "DBSCAN", "TF-IDF",
    "BM25", "PageRank", "PCA", "UMAP", "HDBSCAN", "Naive Bayes", "Logistic Regression",
]

KNOWN_TECHNOLOGIES = [
    "Python", "PyTorch", "TensorFlow", "Scikit-learn", "Hugging Face", "ChromaDB",
    "NetworkX", "PyVis", "Streamlit", "Ollama", "SPARQL", "SQLAlchemy",
    "Docker", "PostgreSQL", "OpenAI", "LangChain", "FastAPI",
]


def extract_nlp_topics(texts: List[str], top_k: int = 8) -> List[str]:
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return []
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b",
        )
        matrix = vec.fit_transform(cleaned)
        scores = matrix.sum(axis=0).A1
        terms = vec.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
        topics = []
        for term, _ in ranked:
            if term.lower() not in {"paper", "study", "results", "using", "proposed", "based", "model", "data"}:
                topics.append(term.title())
            if len(topics) >= top_k:
                break
        return topics
    except Exception:
        return []


def classify_research_field(text: str) -> str:
    low = (text or "").lower()
    best_field = "Other"
    best_hits = 0
    for field, kws in FIELD_KEYWORDS.items():
        hits = sum(low.count(kw) for kw in kws)
        if hits > best_hits:
            best_hits = hits
            best_field = field
    return best_field


def extract_entities(text: str, candidates: List[str]) -> List[str]:
    low = (text or "").lower()
    found = []
    for item in candidates:
        if re.search(rf"\b{re.escape(item.lower())}\b", low):
            found.append(item)
    return found


# ============================================================
# 5. 12-FIELD STRUCTURED PAPER ANALYSIS
# ============================================================

def extract_abstract(pages: List[Dict[str, Any]], full_text: str) -> str:
    first_two = "\n".join(p.get("text", "") for p in pages[:2]) if pages else full_text[:4000]
    match = re.search(
        r"(?is)\babstract\b[:\s-]*(.{80,1800}?)(?=\n\s*(?:1\.?\s*introduction|keywords|index terms|introduction)\b)",
        first_two,
    )
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    sents = split_sentences(first_two)
    return " ".join(sents[:4]) if sents else "Not detected in PDF."


def extract_structured_analysis(
    pages: List[Dict[str, Any]],
    full_text: str,
    title: str,
    authors: List[str],
) -> Dict[str, Any]:
    if not pages and full_text:
        pages = [{"page": 1, "text": full_text}]

    return {
        "paper_title": title,
        "authors": authors if authors else ["Not explicitly detected in PDF metadata"],
        "abstract": extract_abstract(pages, full_text),
        "research_objectives": find_sentences_with_pages(
            pages,
            ["objective", "aim of this study", "aim of this paper", "this paper proposes", "we propose", "goal of this"],
        ),
        "problem_statement": find_sentences_with_pages(
            pages,
            ["problem", "challenge", "however", "lack of", "difficult to", "remains unclear", "struggle"],
        ),
        "proposed_methodology": find_sentences_with_pages(
            pages,
            ["methodology", "proposed method", "proposed approach", "architecture", "framework", "pipeline", "we design"],
        ),
        "algorithms_used": extract_entities(full_text, KNOWN_ALGORITHMS),
        "technologies_used": extract_entities(full_text, KNOWN_TECHNOLOGIES),
        "dataset_information": find_sentences_with_pages(
            pages,
            ["dataset", "datasets", "corpus", "benchmark", "training data", "experimental data", "samples"],
        ),
        "experimental_results": find_sentences_with_pages(
            pages,
            ["results show", "our results", "we found", "achieved", "outperforms", "demonstrate", "accuracy", "f1", "score"],
        ),
        "limitations": find_sentences_with_pages(
            pages,
            ["limitation", "limitations", "shortcoming", "drawback", "not considered", "not addressed", "constraint", "scarcity"],
        ),
        "future_research_directions": find_sentences_with_pages(
            pages,
            ["future work", "future research", "further research", "future studies", "future direction", "remain to be explored", "open problem"],
        ),
    }


# ============================================================
# 6. PRESERVED GAP DETECTION, TRENDS & COMPARISON
# ============================================================

GAP_CATEGORIES = {
    "Knowledge Graph Construction and Representation": [
        "knowledge graph construction", "knowledge graph extraction", "knowledge graph",
        "flat representation", "scientific statements", "sparql endpoint",
    ],
    "Data Integration and Ontology Challenges": [
        "data integration", "ontology matching", "lack of standardization",
        "lack of standardisation", "heterogeneous data", "data interoperability",
        "diversely structured documents",
    ],
    "Entity Identity and Scholarly Search": [
        "author disambiguation", "entity disambiguation", "unique normalized identity",
        "unique normalised identity", "expert finding", "collaborator search", "author entity",
    ],
    "Limitations of Existing Work": [
        "limitation", "limitations", "shortcoming", "shortcomings", "drawback",
        "drawbacks", "not considered", "not addressed", "not captured",
        "challenge", "challenges", "constraint", "constraints",
    ],
    "Future Research Directions": [
        "future work", "future research", "further research", "future studies",
        "future direction", "remain to be explored", "open problem",
        "research gap", "underexplored", "unresolved",
    ],
    "Data and Evaluation Challenges": [
        "small dataset", "limited dataset", "lack of data", "data scarcity",
        "limited evaluation", "generalizability", "generalization", "generalisation",
        "scalability", "computational cost", "real-world", "real world",
    ],
}


def detect_research_gaps(text: str, pages: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    results = []
    seen = set()

    source_pages = pages if pages else [{"page": None, "text": text}]
    for page_obj in source_pages:
        page_num = page_obj.get("page")
        for sentence in split_sentences(page_obj.get("text", "")):
            sentence = sentence.strip()
            lower_sentence = sentence.lower()
            if len(sentence.split()) < 7:
                continue

            categories = [
                cat for cat, kws in GAP_CATEGORIES.items()
                if any(kw in lower_sentence for kw in kws)
            ]
            if categories:
                normalized = re.sub(r"\W+", "", lower_sentence)
                if normalized not in seen:
                    seen.add(normalized)
                    results.append({
                        "statement": sentence,
                        "categories": categories,
                        "page": page_num,
                    })
    return results


def suggest_direction(categories: List[str]) -> List[str]:
    suggestions = {
        "Knowledge Graph Construction and Representation": (
            "Explore improved knowledge graph representations that capture relationships, properties, and context from scientific papers."
        ),
        "Data Integration and Ontology Challenges": (
            "Investigate methods for integrating information from different scientific sources and aligning ontology concepts."
        ),
        "Entity Identity and Scholarly Search": (
            "Explore author entity resolution and disambiguation methods to improve researcher identification and collaborator search."
        ),
        "Limitations of Existing Work": (
            "Study the limitations reported by the authors and evaluate whether alternative methods can address them."
        ),
        "Future Research Directions": (
            "Examine the future research directions proposed by the authors and design experiments to investigate them."
        ),
        "Data and Evaluation Challenges": (
            "Evaluate suitable datasets and methods using clear performance metrics, robustness, and scalability."
        ),
    }
    return list(dict.fromkeys(suggestions[c] for c in categories if c in suggestions))


def calculate_trends(papers: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    topics = [
        "artificial intelligence", "machine learning", "deep learning",
        "large language model", "knowledge graph", "natural language processing",
        "research gap", "information extraction", "citation analysis", "neural network",
    ]
    rows = []
    for filename, paper in papers.items():
        text = (paper.get("text") or "").lower()
        row = {"Paper": filename}
        for topic in topics:
            row[topic.title()] = len(re.findall(re.escape(topic), text))
        rows.append(row)
    return pd.DataFrame(rows)


def build_comparison_table(papers: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    field_keywords = {
        "Objectives": ["objective", "aim of this study", "aim of this paper", "this paper proposes", "we propose", "this research aims", "the goal of this study"],
        "Methods": ["methodology", "algorithm", "proposed method", "proposed approach", "framework", "model", "we use"],
        "Datasets": ["dataset", "datasets", "benchmark", "corpus", "experimental data", "training data"],
        "Technologies": ["python", "tensorflow", "pytorch", "bert", "transformer", "large language model", "knowledge graph", "scikit-learn"],
        "Results": ["results show", "our results", "we found", "achieved", "outperforms", "demonstrate", "accuracy", "performance", "experimental results"],
    }
    for filename, paper in papers.items():
        paper_text = paper.get("text", "")
        row = {"Research Paper": filename}
        for field, keywords in field_keywords.items():
            matches = find_sentences(paper_text, keywords)
            row[field] = " ".join(matches[:3]) if matches else "Not detected"
        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=["Research Paper", "Objectives", "Methods", "Datasets", "Technologies", "Results"],
    )
