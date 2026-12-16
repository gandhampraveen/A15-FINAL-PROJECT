"""RAG pipeline (chunking, embeddings, ChromaDB vector store, and Ollama Llama 3.2 chat)."""

import re
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import requests
from sklearn.feature_extraction.text import HashingVectorizer

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_OLLAMA_MODEL,
    EMBEDDING_MODEL_NAME,
    OLLAMA_CHAT_URL,
    OLLAMA_TAGS_URL,
)

_EMBEDDER = None
_EMBEDDER_KIND = None


def _get_embedder():
    global _EMBEDDER, _EMBEDDER_KIND
    if _EMBEDDER is not None:
        return _EMBEDDER, _EMBEDDER_KIND

    # Prefer local cached SentenceTransformer; fall back cleanly to 384-d L2 hashing if not cached offline.
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        _EMBEDDER = model
        _EMBEDDER_KIND = f"sentence-transformers ({EMBEDDING_MODEL_NAME})"
        return _EMBEDDER, _EMBEDDER_KIND
    except Exception:
        vec = HashingVectorizer(
            n_features=384,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            stop_words="english",
        )
        _EMBEDDER = vec
        _EMBEDDER_KIND = "tfidf-hash-384 (offline fallback)"
        return _EMBEDDER, _EMBEDDER_KIND


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    embedder, kind = _get_embedder()
    if kind.startswith("sentence-transformers"):
        vecs = embedder.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]
    mat = embedder.transform(texts)
    return mat.toarray().tolist()


def get_embedding_backend_name() -> str:
    _, kind = _get_embedder()
    return kind


def _get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _user_collection_name(user_id: int) -> str:
    return f"user_{user_id}_papers"


def chunk_paper_pages(
    pages: List[Dict[str, Any]],
    paper_title: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    for page_obj in pages:
        page_num = int(page_obj.get("page", 1))
        text = re.sub(r"\s+", " ", (page_obj.get("text") or "").strip())
        if not text:
            continue

        start = 0
        chunk_idx = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if len(piece) >= 40:
                chunks.append({
                    "text": piece,
                    "paper_title": paper_title,
                    "page": page_num,
                    "chunk_idx": chunk_idx,
                })
                chunk_idx += 1
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def index_paper_in_rag(
    user_id: int,
    paper_id: int,
    paper_title: str,
    pages: List[Dict[str, Any]],
) -> int:
    chunks = chunk_paper_pages(pages, paper_title)
    if not chunks:
        return 0

    client = _get_chroma_client()
    collection = client.get_or_create_collection(
        name=_user_collection_name(user_id),
        metadata={"hnsw:space": "cosine"},
    )

    # Remove old chunks for this paper_id if re-indexing
    try:
        collection.delete(where={"paper_id": int(paper_id)})
    except Exception:
        pass

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    ids = [f"u{user_id}_p{paper_id}_pg{c['page']}_c{c['chunk_idx']}_{i}" for i, c in enumerate(chunks)]
    metadatas = [
        {
            "user_id": int(user_id),
            "paper_id": int(paper_id),
            "paper_title": str(paper_title),
            "page": int(c["page"]),
        }
        for c in chunks
    ]

    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i:i + batch_size],
            documents=texts[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )
    return len(chunks)


def delete_paper_from_rag(user_id: int, paper_id: int) -> None:
    try:
        client = _get_chroma_client()
        collection = client.get_or_create_collection(name=_user_collection_name(user_id))
        collection.delete(where={"paper_id": int(paper_id)})
    except Exception:
        pass


def retrieve_relevant_chunks(
    user_id: int,
    query: str,
    selected_paper_titles: Optional[List[str]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    if not query or not query.strip():
        return []
    try:
        client = _get_chroma_client()
        collection = client.get_or_create_collection(name=_user_collection_name(user_id))
        count = collection.count()
        if count == 0:
            return []

        where_filter: Optional[Dict[str, Any]] = None
        if selected_paper_titles:
            if len(selected_paper_titles) == 1:
                where_filter = {"paper_title": selected_paper_titles[0]}
            else:
                where_filter = {"paper_title": {"$in": list(selected_paper_titles)}}

        q_emb = embed_texts([query])[0]
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, count),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        passages: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = round(max(0.0, 1.0 - float(dist)), 3) if dist is not None else 0.0
            passages.append({
                "text": doc,
                "paper_title": meta.get("paper_title", "Unknown Paper"),
                "page": meta.get("page", "?"),
                "score": score,
            })
        return passages
    except Exception:
        return []


def fallback_keyword_retrieve(
    papers_dict: Dict[str, Dict[str, Any]],
    query: str,
    selected_paper_titles: Optional[List[str]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    query_terms = [t for t in re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())]
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for filename, paper in papers_dict.items():
        if selected_paper_titles and filename not in selected_paper_titles:
            continue
        for page_obj in paper.get("page_texts", [{"page": 1, "text": paper.get("text", "")}]):
            page_num = page_obj.get("page", 1)
            for chunk in chunk_paper_pages([{"page": page_num, "text": page_obj.get("text", "")}], filename):
                low = chunk["text"].lower()
                hits = sum(low.count(term) for term in query_terms)
                if hits > 0:
                    scored.append((
                        hits,
                        {
                            "text": chunk["text"],
                            "paper_title": filename,
                            "page": page_num,
                            "score": round(min(1.0, hits / max(1, len(query_terms))), 3),
                        },
                    ))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def check_ollama_status(model_name: str = DEFAULT_OLLAMA_MODEL) -> Tuple[bool, str, List[str]]:
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=3)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        has_model = any(model_name in m for m in models)
        if has_model:
            return True, f"Ollama online ({model_name} ready)", models
        return True, f"Ollama online, but '{model_name}' not pulled yet.", models
    except Exception:
        return False, "Ollama service not detected at configured endpoint.", []


def answer_research_question(
    user_id: int,
    question: str,
    mode: str = "rag",
    selected_papers: Optional[List[str]] = None,
    papers_dict: Optional[Dict[str, Dict[str, Any]]] = None,
    model: str = DEFAULT_OLLAMA_MODEL,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Generate a grounded RAG answer or clearly labeled general-mode research answer."""
    if not question or not question.strip():
        return {"answer": "Please enter a research question.", "citations": [], "mode": mode, "ollama_used": False}

    if mode == "general":
        system_prompt = (
            "You are ResearchMate AI, a scientific research assistant operating in GENERAL RESEARCH MODE "
            "(external to the user's uploaded PDFs). Clearly prefix external knowledge with "
            "'[General Scientific Knowledge]' and avoid fabricating citations, DOIs, or paper statistics."
        )
        messages = [{"role": "system", "content": system_prompt}]
        for msg in (conversation_history or [])[-6:]:
            messages.append({"role": msg["role"], "content": msg["message"]})
        messages.append({"role": "user", "content": question})

        try:
            resp = requests.post(
                OLLAMA_CHAT_URL,
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": 900},
                },
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").strip()
            if content:
                return {
                    "answer": f"**Mode: General Research Assistance (External Knowledge)**\n\n{content}",
                    "citations": [],
                    "mode": "general",
                    "ollama_used": True,
                }
        except Exception as err:
            return {
                "answer": (
                    "**Mode: General Research Assistance (Ollama Offline)**\n\n"
                    f"Could not connect to Ollama (`{OLLAMA_CHAT_URL}` with model `{model}`): {err}.\n\n"
                    "Start Ollama locally (`ollama serve`) and ensure the model is pulled (`ollama pull llama3.2`), "
                    "or switch to **Document-Grounded (RAG)** mode to inspect retrieved passages from your uploaded PDFs."
                ),
                "citations": [],
                "mode": "general",
                "ollama_used": False,
            }

    # RAG Mode
    passages = retrieve_relevant_chunks(
        user_id=user_id,
        query=question,
        selected_paper_titles=selected_papers,
        top_k=5,
    )
    if not passages and papers_dict:
        passages = fallback_keyword_retrieve(
            papers_dict=papers_dict,
            query=question,
            selected_paper_titles=selected_papers,
            top_k=5,
        )

    if not passages:
        return {
            "answer": (
                "**Insufficient Evidence in Uploaded Papers**\n\n"
                "No relevant passages were found in the selected uploaded PDFs for this question. "
                "Please upload or select relevant papers, or switch to **General Research Assistance** mode "
                "for broader scientific explanations."
            ),
            "citations": [],
            "mode": "rag",
            "ollama_used": False,
        }

    context_blocks = []
    citations = []
    for idx, p in enumerate(passages, start=1):
        context_blocks.append(f"[{idx}] Source: {p['paper_title']} (Page {p['page']})\n{p['text']}")
        citations.append({
            "index": idx,
            "paper_title": p["paper_title"],
            "page": p["page"],
            "score": p["score"],
            "excerpt": p["text"][:280],
        })

    rag_system = (
        "You are ResearchMate AI, an evidence-grounded scientific research assistant.\n"
        "Rules:\n"
        "1. Answer strictly using the provided retrieved paper excerpts.\n"
        "2. Clearly separate sections using headings:\n"
        "   - **Extracted from Uploaded Papers** (cite every claim with [Paper Title, p. X])\n"
        "   - **AI-Generated Suggestions / Interpretation** (clearly labeled as AI reasoning)\n"
        "3. If the excerpts do not contain enough evidence to answer part of the question, state clearly: "
        "'Insufficient evidence in the uploaded documents for ...'.\n"
        "4. Never invent experimental results, numbers, author names, or citations."
    )

    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Excerpts:\n" + "\n\n".join(context_blocks)
    )
    messages = [{"role": "system", "content": rag_system}]
    for msg in (conversation_history or [])[-4:]:
        messages.append({"role": msg["role"], "content": msg["message"]})
    messages.append({"role": "user", "content": user_prompt})

    try:
        resp = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.15, "num_predict": 1000},
            },
            timeout=120,
        )
        resp.raise_for_status()
        answer = resp.json().get("message", {}).get("content", "").strip()
        if answer:
            return {
                "answer": answer,
                "citations": citations,
                "mode": "rag",
                "ollama_used": True,
            }
    except Exception:
        pass

    # Grounded extractive fallback when Ollama is offline
    excerpt_lines = "\n".join(
        f"- **[{c['paper_title']}, p. {c['page']}]** (relevance {c['score']}): {c['excerpt']}..."
        for c in citations
    )
    fallback_answer = (
        "**Extracted from Uploaded Papers (Grounded Retrieval — Ollama Offline)**\n\n"
        "Ollama is currently unavailable for LLM synthesis, so here are the most relevant passages "
        "retrieved directly from your uploaded papers:\n\n"
        f"{excerpt_lines}\n\n"
        "*Tip: Run `ollama serve` and `ollama pull llama3.2` locally to enable full conversational synthesis.*"
    )
    return {
        "answer": fallback_answer,
        "citations": citations,
        "mode": "rag",
        "ollama_used": False,
    }
