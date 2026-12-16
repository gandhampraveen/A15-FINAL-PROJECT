"""User-isolated persistence and history CRUD operations."""

import json
import uuid
from typing import Any, Dict, List, Optional

from database.db import get_session
from database.models import (
    ChatHistory,
    DashboardHistory,
    PaperMetadata,
    ResearchAnalysis,
    ResearchGap,
    ResearchSummary,
    SavedResearch,
    SearchHistory,
    UploadedPaper,
)


def _loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


# ============================================================
# UPLOADED PAPERS & METADATA
# ============================================================

def save_uploaded_paper(
    user_id: int,
    filename: str,
    file_hash: str,
    file_path: str,
    file_size: int,
    page_count: int,
    full_text: str,
    pages: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    is_indexed: bool = False,
) -> int:
    with get_session() as session:
        existing = (
            session.query(UploadedPaper)
            .filter(UploadedPaper.user_id == user_id, UploadedPaper.filename == filename)
            .first()
        )
        if existing:
            existing.file_hash = file_hash
            existing.file_path = file_path
            existing.file_size = file_size
            existing.page_count = page_count
            existing.full_text = full_text
            existing.pages_json = json.dumps(pages)
            existing.is_indexed = is_indexed
            paper_id = existing.id
            meta_row = (
                session.query(PaperMetadata)
                .filter(PaperMetadata.user_id == user_id, PaperMetadata.paper_id == paper_id)
                .first()
            )
            if meta_row:
                meta_row.title = metadata.get("title", filename)
                meta_row.authors_json = json.dumps(metadata.get("authors", []))
                meta_row.abstract = metadata.get("abstract", "")
                meta_row.publication_year = metadata.get("publication_year")
                meta_row.journal_or_venue = metadata.get("journal_or_venue", "")
                meta_row.doi = metadata.get("doi", "")
                meta_row.topics_json = json.dumps(metadata.get("topics", []))
                meta_row.research_field = metadata.get("research_field", "Computer Science")
            return paper_id

        paper = UploadedPaper(
            user_id=user_id,
            filename=filename,
            file_hash=file_hash,
            file_path=file_path,
            file_size=file_size,
            page_count=page_count,
            full_text=full_text,
            pages_json=json.dumps(pages),
            is_indexed=is_indexed,
        )
        session.add(paper)
        session.flush()

        meta = PaperMetadata(
            user_id=user_id,
            paper_id=paper.id,
            title=metadata.get("title", filename),
            authors_json=json.dumps(metadata.get("authors", [])),
            abstract=metadata.get("abstract", ""),
            publication_year=metadata.get("publication_year"),
            journal_or_venue=metadata.get("journal_or_venue", ""),
            doi=metadata.get("doi", ""),
            citation_count=metadata.get("citation_count"),
            topics_json=json.dumps(metadata.get("topics", [])),
            research_field=metadata.get("research_field", "Computer Science"),
            source=metadata.get("source", "Uploaded PDF"),
            paper_url=metadata.get("paper_url", ""),
            pdf_url=metadata.get("pdf_url", ""),
        )
        session.add(meta)
        return paper.id


def mark_paper_indexed(user_id: int, paper_id: int, indexed: bool = True) -> None:
    with get_session() as session:
        paper = (
            session.query(UploadedPaper)
            .filter(UploadedPaper.user_id == user_id, UploadedPaper.id == paper_id)
            .first()
        )
        if paper:
            paper.is_indexed = indexed


def get_user_papers(user_id: int) -> Dict[str, Dict[str, Any]]:
    """Return user's uploaded papers keyed by filename (compatible with existing app)."""
    with get_session() as session:
        papers = (
            session.query(UploadedPaper)
            .filter(UploadedPaper.user_id == user_id)
            .order_by(UploadedPaper.created_at.desc())
            .all()
        )
        metas = {
            m.paper_id: m
            for m in session.query(PaperMetadata).filter(PaperMetadata.user_id == user_id).all()
        }
        result: Dict[str, Dict[str, Any]] = {}
        for p in papers:
            m = metas.get(p.id)
            result[p.filename] = {
                "id": p.id,
                "filename": p.filename,
                "text": p.full_text,
                "pages": p.page_count,
                "page_texts": _loads(p.pages_json, []),
                "file_path": p.file_path,
                "file_size": p.file_size,
                "is_indexed": p.is_indexed,
                "created_at": p.created_at,
                "title": m.title if m else p.filename,
                "authors": _loads(m.authors_json, []) if m else [],
                "abstract": m.abstract if m else "",
                "publication_year": m.publication_year if m else None,
                "journal_or_venue": m.journal_or_venue if m else "",
                "doi": m.doi if m else "",
                "topics": _loads(m.topics_json, []) if m else [],
                "research_field": m.research_field if m else "Computer Science",
                "source": m.source if m else "Uploaded PDF",
            }
        return result


def delete_uploaded_paper(user_id: int, paper_id: int) -> bool:
    with get_session() as session:
        paper = (
            session.query(UploadedPaper)
            .filter(UploadedPaper.user_id == user_id, UploadedPaper.id == paper_id)
            .first()
        )
        if not paper:
            return False
        session.delete(paper)
        return True


# ============================================================
# SUMMARIES, ANALYSES & RESEARCH GAPS
# ============================================================

def save_research_summary(
    user_id: int, paper_id: int, paper_title: str, summary_text: str, summary_type: str = "extractive"
) -> int:
    with get_session() as session:
        row = ResearchSummary(
            user_id=user_id,
            paper_id=paper_id,
            paper_title=paper_title,
            summary_type=summary_type,
            summary_text=summary_text,
        )
        session.add(row)
        session.flush()
        return row.id


def get_user_summaries(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ResearchSummary)
            .filter(ResearchSummary.user_id == user_id)
            .order_by(ResearchSummary.created_at.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "paper_id": r.paper_id,
                "paper_title": r.paper_title,
                "summary_type": r.summary_type,
                "summary_text": r.summary_text,
                "created_at": r.created_at,
            }
            for r in rows
        ]


def delete_summary(user_id: int, summary_id: int) -> bool:
    with get_session() as session:
        row = (
            session.query(ResearchSummary)
            .filter(ResearchSummary.user_id == user_id, ResearchSummary.id == summary_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True


def save_research_analysis(user_id: int, paper_id: int, paper_title: str, analysis_dict: Dict[str, Any]) -> int:
    with get_session() as session:
        row = ResearchAnalysis(
            user_id=user_id,
            paper_id=paper_id,
            paper_title=paper_title,
            analysis_json=json.dumps(analysis_dict),
        )
        session.add(row)
        session.flush()
        return row.id


def get_user_analyses(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ResearchAnalysis)
            .filter(ResearchAnalysis.user_id == user_id)
            .order_by(ResearchAnalysis.created_at.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "paper_id": r.paper_id,
                "paper_title": r.paper_title,
                "analysis": _loads(r.analysis_json, {}),
                "created_at": r.created_at,
            }
            for r in rows
        ]


def delete_analysis(user_id: int, analysis_id: int) -> bool:
    with get_session() as session:
        row = (
            session.query(ResearchAnalysis)
            .filter(ResearchAnalysis.user_id == user_id, ResearchAnalysis.id == analysis_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True


def save_research_gap(
    user_id: int,
    paper_id: Optional[int],
    paper_title: str,
    category: str,
    gap_type: str,
    statement: str,
    future_direction: str = "",
    ai_report: str = "",
    source_papers: Optional[List[str]] = None,
) -> int:
    with get_session() as session:
        row = ResearchGap(
            user_id=user_id,
            paper_id=paper_id,
            paper_title=paper_title,
            category=category,
            gap_type=gap_type,
            statement=statement,
            future_direction=future_direction,
            ai_report=ai_report,
            source_papers_json=json.dumps(source_papers or []),
        )
        session.add(row)
        session.flush()
        return row.id


def get_user_gaps(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ResearchGap)
            .filter(ResearchGap.user_id == user_id)
            .order_by(ResearchGap.created_at.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "paper_id": r.paper_id,
                "paper_title": r.paper_title,
                "category": r.category,
                "gap_type": r.gap_type,
                "statement": r.statement,
                "future_direction": r.future_direction,
                "ai_report": r.ai_report,
                "source_papers": _loads(r.source_papers_json, []),
                "created_at": r.created_at,
            }
            for r in rows
        ]


def delete_gap(user_id: int, gap_id: int) -> bool:
    with get_session() as session:
        row = (
            session.query(ResearchGap)
            .filter(ResearchGap.user_id == user_id, ResearchGap.id == gap_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True


# ============================================================
# CHAT HISTORY
# ============================================================

def create_conversation_id() -> str:
    return uuid.uuid4().hex[:16]


def save_chat_message(
    user_id: int,
    conversation_id: str,
    conversation_title: str,
    role: str,
    message: str,
    mode: str = "rag",
    context_papers: Optional[List[str]] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
) -> int:
    with get_session() as session:
        row = ChatHistory(
            user_id=user_id,
            conversation_id=conversation_id,
            conversation_title=conversation_title[:250],
            role=role,
            message=message,
            mode=mode,
            context_papers_json=json.dumps(context_papers or []),
            citations_json=json.dumps(citations or []),
        )
        session.add(row)
        session.flush()
        return row.id


def get_user_conversations(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ChatHistory)
            .filter(ChatHistory.user_id == user_id)
            .order_by(ChatHistory.created_at.desc())
            .all()
        )
        convs: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            if r.conversation_id not in convs:
                convs[r.conversation_id] = {
                    "conversation_id": r.conversation_id,
                    "title": r.conversation_title,
                    "mode": r.mode,
                    "updated_at": r.created_at,
                    "message_count": 0,
                }
            convs[r.conversation_id]["message_count"] += 1
        return list(convs.values())


def get_conversation_messages(user_id: int, conversation_id: str) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ChatHistory)
            .filter(ChatHistory.user_id == user_id, ChatHistory.conversation_id == conversation_id)
            .order_by(ChatHistory.created_at.asc(), ChatHistory.id.asc())
            .all()
        )
        return [
            {
                "id": r.id,
                "role": r.role,
                "message": r.message,
                "mode": r.mode,
                "context_papers": _loads(r.context_papers_json, []),
                "citations": _loads(r.citations_json, []),
                "created_at": r.created_at,
            }
            for r in rows
        ]


def delete_conversation(user_id: int, conversation_id: str) -> int:
    with get_session() as session:
        deleted = (
            session.query(ChatHistory)
            .filter(ChatHistory.user_id == user_id, ChatHistory.conversation_id == conversation_id)
            .delete()
        )
        return deleted


# ============================================================
# SEARCH HISTORY, DASHBOARD HISTORY & SAVED RESEARCH
# ============================================================

def save_search_history(
    user_id: int,
    query: str,
    filters: Dict[str, Any],
    sources_used: List[str],
    results: List[Dict[str, Any]],
) -> int:
    with get_session() as session:
        row = SearchHistory(
            user_id=user_id,
            query=query[:500],
            filters_json=json.dumps(filters),
            sources_used=", ".join(sources_used),
            result_count=len(results),
            results_json=json.dumps(results[:30]),
        )
        session.add(row)
        session.flush()
        return row.id


def get_user_search_history(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(SearchHistory)
            .filter(SearchHistory.user_id == user_id)
            .order_by(SearchHistory.created_at.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "query": r.query,
                "filters": _loads(r.filters_json, {}),
                "sources_used": r.sources_used,
                "result_count": r.result_count,
                "results": _loads(r.results_json, []),
                "created_at": r.created_at,
            }
            for r in rows
        ]


def delete_search_history(user_id: int, search_id: int) -> bool:
    with get_session() as session:
        row = (
            session.query(SearchHistory)
            .filter(SearchHistory.user_id == user_id, SearchHistory.id == search_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True


def save_dashboard_snapshot(
    user_id: int,
    snapshot_name: str,
    filters: Dict[str, Any],
    kpis: Dict[str, Any],
    notes: str = "",
) -> int:
    with get_session() as session:
        row = DashboardHistory(
            user_id=user_id,
            snapshot_name=snapshot_name[:255],
            filters_json=json.dumps(filters),
            kpis_json=json.dumps(kpis),
            notes=notes,
        )
        session.add(row)
        session.flush()
        return row.id


def get_user_dashboard_history(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(DashboardHistory)
            .filter(DashboardHistory.user_id == user_id)
            .order_by(DashboardHistory.created_at.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "snapshot_name": r.snapshot_name,
                "filters": _loads(r.filters_json, {}),
                "kpis": _loads(r.kpis_json, {}),
                "notes": r.notes,
                "created_at": r.created_at,
            }
            for r in rows
        ]


def delete_dashboard_snapshot(user_id: int, snapshot_id: int) -> bool:
    with get_session() as session:
        row = (
            session.query(DashboardHistory)
            .filter(DashboardHistory.user_id == user_id, DashboardHistory.id == snapshot_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True


def save_research_paper_record(
    user_id: int,
    paper: Dict[str, Any],
    is_favorite: bool = True,
    in_library: bool = True,
    notes: str = "",
) -> int:
    title = (paper.get("title") or "Untitled Paper")[:500]
    ext_id = str(paper.get("external_id") or paper.get("doi") or paper.get("paper_url") or title)[:255]

    with get_session() as session:
        existing = (
            session.query(SavedResearch)
            .filter(SavedResearch.user_id == user_id, SavedResearch.external_id == ext_id)
            .first()
        )
        if existing:
            existing.is_favorite = existing.is_favorite or is_favorite
            existing.in_library = existing.in_library or in_library
            if notes:
                existing.notes = notes
            return existing.id

        row = SavedResearch(
            user_id=user_id,
            external_id=ext_id,
            title=title,
            authors_json=json.dumps(paper.get("authors", [])),
            publication_year=paper.get("publication_year"),
            journal_or_venue=(paper.get("journal_or_venue") or "")[:300],
            doi=(paper.get("doi") or "")[:200],
            citation_count=paper.get("citation_count"),
            abstract=paper.get("abstract") or "",
            topics_json=json.dumps(paper.get("topics", [])),
            research_field=(paper.get("research_field") or "Other")[:120],
            source=(paper.get("source") or "Explorer")[:80],
            paper_url=(paper.get("paper_url") or "")[:500],
            pdf_url=(paper.get("pdf_url") or "")[:500],
            is_favorite=is_favorite,
            in_library=in_library,
            notes=notes,
        )
        session.add(row)
        session.flush()
        return row.id


def get_saved_research(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(SavedResearch)
            .filter(SavedResearch.user_id == user_id)
            .order_by(SavedResearch.created_at.desc())
            .all()
        )
        return [
            {
                "id": r.id,
                "external_id": r.external_id,
                "title": r.title,
                "authors": _loads(r.authors_json, []),
                "publication_year": r.publication_year,
                "journal_or_venue": r.journal_or_venue,
                "doi": r.doi,
                "citation_count": r.citation_count,
                "abstract": r.abstract,
                "topics": _loads(r.topics_json, []),
                "research_field": r.research_field,
                "source": r.source,
                "paper_url": r.paper_url,
                "pdf_url": r.pdf_url,
                "is_favorite": r.is_favorite,
                "in_library": r.in_library,
                "notes": r.notes,
                "created_at": r.created_at,
            }
            for r in rows
        ]


def update_saved_research(user_id: int, saved_id: int, is_favorite: Optional[bool] = None, notes: Optional[str] = None) -> bool:
    with get_session() as session:
        row = (
            session.query(SavedResearch)
            .filter(SavedResearch.user_id == user_id, SavedResearch.id == saved_id)
            .first()
        )
        if not row:
            return False
        if is_favorite is not None:
            row.is_favorite = is_favorite
        if notes is not None:
            row.notes = notes
        return True


def delete_saved_research(user_id: int, saved_id: int) -> bool:
    with get_session() as session:
        row = (
            session.query(SavedResearch)
            .filter(SavedResearch.user_id == user_id, SavedResearch.id == saved_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True
