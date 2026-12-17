"""RAG pipeline (chunking, embeddings, ChromaDB + PostgreSQL-backed auto-reindex, and multi-provider AI chat)."""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import requests
from sklearn.feature_extraction.text import HashingVectorizer

from config import (
    AI_API_KEY,
    AI_BASE_URL,
    AI_MODEL,
    AI_PROVIDER,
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

    # Prefer local cached SentenceTransformer; fall back cleanly to 384-d L2 hashing (fast & lightweight on Render).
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
        _EMBEDDER_KIND = "tfidf-hash-384 (lightweight vector mode)"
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


def ensure_papers_indexed(user_id: int, papers_dict: Optional[Dict[str, Dict[str, Any]]]) -> None:
    """Re-index papers from PostgreSQL pages_json if ChromaDB is empty after a Render restart."""
    if not papers_dict:
        return
    try:
        client = _get_chroma_client()
        collection = client.get_or_create_collection(
            name=_user_collection_name(user_id),
            metadata={"hnsw:space": "cosine"},
        )
        if collection.count() > 0:
            return
        for fname, p in papers_dict.items():
            if p.get("page_texts"):
                index_paper_in_rag(user_id, p["id"], fname, p["page_texts"])
    except Exception:
        pass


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
    papers_dict: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    if not query or not query.strip():
        return []
    ensure_papers_indexed(user_id, papers_dict)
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


def _resolve_cloud_provider() -> Tuple[Optional[str], str, str, str]:
    """Return (provider, base_url, api_key, model) from environment variables."""
    if AI_PROVIDER == "ollama":
        return None, "", "", ""

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if AI_PROVIDER in ("groq",) or (AI_PROVIDER == "auto" and groq_key):
        key = AI_API_KEY or groq_key
        return (
            "openai_compat",
            AI_BASE_URL or "https://api.groq.com/openai/v1/chat/completions",
            key,
            AI_MODEL or "llama-3.1-8b-instant",
        )
    if AI_PROVIDER in ("gemini",) or (AI_PROVIDER == "auto" and gemini_key):
        key = AI_API_KEY or gemini_key
        return (
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/models",
            key,
            AI_MODEL or "gemini-2.0-flash",
        )
    if AI_API_KEY or openai_key:
        key = AI_API_KEY or openai_key
        return (
            "openai_compat",
            AI_BASE_URL or "https://api.openai.com/v1/chat/completions",
            key,
            AI_MODEL or "gpt-4o-mini",
        )
    return None, "", "", ""


def call_llm_chat(
    messages: List[Dict[str, str]],
    model: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = 0.2,
    max_tokens: int = 1000,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Call configured cloud AI API (OpenAI-compatible / Groq / Gemini) or local Ollama.
    Returns (content, provider_name, error_message).
    """
    provider, base_url, api_key, default_cloud_model = _resolve_cloud_provider()
    if provider == "openai_compat" and api_key:
        chosen_model = default_cloud_model if (not model or model == DEFAULT_OLLAMA_MODEL) else model
        try:
            resp = requests.post(
                base_url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": chosen_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=90,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            if content:
                return content, f"Cloud API ({chosen_model})", None
        except Exception as exc:
            return None, None, f"Cloud AI API error: {exc}"

    if provider == "gemini" and api_key:
        chosen_model = default_cloud_model if (not model or model == DEFAULT_OLLAMA_MODEL) else model
        prompt_text = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        try:
            resp = requests.post(
                f"{base_url}/{chosen_model}:generateContent",
                params={"key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt_text}]}],
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                },
                timeout=90,
            )
            resp.raise_for_status()
            cands = resp.json().get("candidates", [])
            text = cands[0]["content"]["parts"][0]["text"].strip() if cands else ""
            if text:
                return text, f"Gemini ({chosen_model})", None
        except Exception as exc:
            return None, None, f"Gemini AI error: {exc}"

    # Local Ollama fallback
    try:
        resp = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model or DEFAULT_OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            timeout=120,
        )
        resp.raise_for_status()
        answer = resp.json().get("message", {}).get("content", "").strip()
        if answer:
            return answer, f"Ollama ({model or DEFAULT_OLLAMA_MODEL})", None
        return None, None, "Ollama returned an empty response."
    except Exception as exc:
        return None, None, f"AI service unavailable ({exc})."


def check_ollama_status(model_name: str = DEFAULT_OLLAMA_MODEL) -> Tuple[bool, str, List[str]]:
    provider, _, api_key, cloud_model = _resolve_cloud_provider()
    if provider and api_key:
        return True, f"Cloud AI configured ({cloud_model})", [cloud_model]
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=3)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        has_model = any(model_name in m for m in models)
        if has_model:
            return True, f"Ollama online ({model_name} ready)", models
        return True, f"Ollama online, but '{model_name}' not pulled yet.", models
    except Exception:
        return False, "No cloud AI API key configured and local Ollama not reachable.", []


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

        content, provider_used, err = call_llm_chat(messages, model=model, temperature=0.3, max_tokens=900)
        if content:
            return {
                "answer": f"**Mode: General Research Assistance ({provider_used})**\n\n{content}",
                "citations": [],
                "mode": "general",
                "ollama_used": True,
            }
        return {
            "answer": (
                "**Mode: General Research Assistance (AI Service Unavailable)**\n\n"
                f"{err}\n\n"
                "Configure `AI_API_KEY` (Groq / OpenAI / Gemini) in environment variables for Render, "
                "or start local Ollama (`ollama serve` & `ollama pull llama3.2`). "
                "You can also switch to **Document-Grounded (RAG)** mode to search your uploaded PDFs."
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
        papers_dict=papers_dict,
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
                "Please upload or select relevant papers, or switch to **General Research Assistance** mode."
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

    user_prompt = f"Question: {question}\n\nRetrieved Excerpts:\n" + "\n\n".join(context_blocks)
    messages = [{"role": "system", "content": rag_system}]
    for msg in (conversation_history or [])[-4:]:
        messages.append({"role": msg["role"], "content": msg["message"]})
    messages.append({"role": "user", "content": user_prompt})

    answer, _, err = call_llm_chat(messages, model=model, temperature=0.15, max_tokens=1000)
    if answer:
        return {
            "answer": answer,
            "citations": citations,
            "mode": "rag",
            "ollama_used": True,
        }

    # Grounded extractive fallback when AI API / Ollama is offline
    excerpt_lines = "\n".join(
        f"- **[{c['paper_title']}, p. {c['page']}]** (relevance {c['score']}): {c['excerpt']}..."
        for c in citations
    )
    fallback_answer = (
        "**Extracted from Uploaded Papers (Grounded Retrieval — AI Synthesis Unavailable)**\n\n"
        f"*{err}*\n\n"
        "Here are the most relevant passages retrieved directly from your uploaded papers:\n\n"
        f"{excerpt_lines}"
    )
    return {
        "answer": fallback_answer,
        "citations": citations,
        "mode": "rag",
        "ollama_used": False,
    }
