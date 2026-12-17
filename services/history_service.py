"""User-isolated persistence across all 13 domain tables and history CRUD."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from database.db import get_session
from database.models import (
    AIChatHistory,
    DashboardHistory,
    PaperAuthor,
    PaperCategory,
    PaperMetadata,
    ResearchAnalysis,
    ResearchGap,
    ResearchKeyword,
    ResearchPaper,
    ResearchSummary,
    ResearchTrend,
    UploadedFile,
    UploadedFileRecord,
    UserSearchHistory,
)
from services.notification_service import log_user_activity


def _utcnow():
    return datetime.now(timezone.utc)


def _loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


# ============================================================
# UPLOADED FILES, RESEARCH PAPERS, AUTHORS, CATEGORIES & KEYWORDS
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
    file_bytes: Optional[bytes] = None,
) -> int:
    """Persist PDF bytes, file metadata, Research_Papers, Authors, Categories, and Keywords transactionally."""
    sections = metadata.get("sections") or {}
    authors_list = [a.strip() for a in (metadata.get("authors") or []) if a and a.strip()]
    topics_list = [t.strip() for t in (metadata.get("topics") or []) if t and t.strip()]
    keywords_list = [k.strip() for k in (metadata.get("keywords") or topics_list) if k and k.strip()]
    field = metadata.get("research_domain") or metadata.get("research_field") or "Computer Science"

    with get_session() as session:
        existing = (
            session.query(UploadedFile)
            .filter(UploadedFile.user_id == user_id, UploadedFile.filename == filename)
            .first()
        )
        if existing:
            existing.file_hash = file_hash
            existing.file_path = file_path
            if file_bytes is not None:
                existing.file_bytes = file_bytes
            existing.file_size = file_size
            existing.page_count = page_count
            existing.full_text = full_text
            existing.pages_json = json.dumps(pages)
            existing.is_indexed = is_indexed
            paper_id = existing.id
        else:
            paper = UploadedFile(
                user_id=user_id,
                filename=filename,
                file_hash=file_hash,
                file_path=file_path,
                file_bytes=file_bytes,
                file_size=file_size,
                page_count=page_count,
                full_text=full_text,
                pages_json=json.dumps(pages),
                is_indexed=is_indexed,
            )
            session.add(paper)
            session.flush()
            paper_id = paper.id

            session.add(UploadedFileRecord(
                user_id=user_id,
                paper_id=paper_id,
                original_filename=filename,
                file_hash=file_hash,
                file_size=file_size,
                storage_backend="database" if file_bytes is not None else "filesystem",
                storage_key=file_path,
            ))

        # Keep Paper_Metadata synchronized
        meta_row = (
            session.query(PaperMetadata)
            .filter(PaperMetadata.user_id == user_id, PaperMetadata.paper_id == paper_id)
            .first()
        )
        if meta_row:
            meta_row.title = metadata.get("title", filename)
            meta_row.authors_json = json.dumps(authors_list)
            meta_row.abstract = metadata.get("abstract", "")
            meta_row.publication_year = metadata.get("publication_year")
            meta_row.journal_or_venue = metadata.get("journal_or_venue", "")
            meta_row.doi = metadata.get("doi", "")
            meta_row.topics_json = json.dumps(topics_list)
            meta_row.research_field = field
        else:
            session.add(PaperMetadata(
                user_id=user_id,
                paper_id=paper_id,
                title=metadata.get("title", filename),
                authors_json=json.dumps(authors_list),
                abstract=metadata.get("abstract", ""),
                publication_year=metadata.get("publication_year"),
                journal_or_venue=metadata.get("journal_or_venue", ""),
                doi=metadata.get("doi", ""),
                citation_count=metadata.get("citation_count"),
                topics_json=json.dumps(topics_list),
                research_field=field,
                source=metadata.get("source", "Uploaded PDF"),
                paper_url=metadata.get("paper_url", ""),
                pdf_url=metadata.get("pdf_url", ""),
            ))

        # Keep normalized Research_Papers + Authors + Categories + Keywords synchronized
        rp = (
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.uploaded_file_id == paper_id)
            .first()
        )
        if not rp:
            rp = ResearchPaper(
                user_id=user_id,
                uploaded_file_id=paper_id,
                external_id=f"upload:{file_hash[:16]}",
                title=(metadata.get("title") or filename)[:500],
            )
            session.add(rp)
            session.flush()

        rp.title = (metadata.get("title") or filename)[:500]
        rp.abstract = metadata.get("abstract") or sections.get("abstract") or ""
        rp.introduction = sections.get("introduction") or ""
        rp.methodology = sections.get("methodology") or ""
        rp.results = sections.get("results") or ""
        rp.conclusion = sections.get("conclusion") or ""
        rp.references_text = sections.get("references") or ""
        rp.publication_year = metadata.get("publication_year")
        rp.journal_or_venue = (metadata.get("journal_or_venue") or "")[:300]
        rp.doi = (metadata.get("doi") or "")[:200]
        rp.citation_count = metadata.get("citation_count")
        rp.research_domain = field[:120]
        rp.source = (metadata.get("source") or "Uploaded PDF")[:80]
        rp.paper_url = (metadata.get("paper_url") or "")[:500]
        rp.pdf_url = (metadata.get("pdf_url") or "")[:500]
        rp.in_library = True

        # Replace normalized child rows cleanly
        session.query(PaperAuthor).filter(PaperAuthor.research_paper_id == rp.id).delete()
        for idx, author_name in enumerate(authors_list, start=1):
            session.add(PaperAuthor(
                user_id=user_id,
                research_paper_id=rp.id,
                author_name=author_name[:200],
                author_order=idx,
            ))

        session.query(PaperCategory).filter(PaperCategory.research_paper_id == rp.id).delete()
        session.add(PaperCategory(user_id=user_id, research_paper_id=rp.id, category_name=field[:150]))
        for t in topics_list[:8]:
            if t != field:
                session.add(PaperCategory(user_id=user_id, research_paper_id=rp.id, category_name=t[:150]))

        session.query(ResearchKeyword).filter(ResearchKeyword.research_paper_id == rp.id).delete()
        for kw in keywords_list[:15]:
            session.add(ResearchKeyword(user_id=user_id, research_paper_id=rp.id, keyword=kw[:150]))

    log_user_activity(
        event_type="PDF Upload",
        user_id=user_id,
        status="success",
        details=f"Saved PDF '{filename}' ({page_count} pages, {file_size} bytes)",
    )
    return paper_id


def update_paper_metadata(
    user_id: int,
    paper_id: int,
    title: str,
    authors: List[str],
    abstract: str,
    keywords: List[str],
    publication_year: Optional[int],
    journal_or_venue: str,
    doi: str,
    research_domain: str,
) -> bool:
    """Allow users to manually edit extracted PDF metadata."""
    with get_session() as session:
        meta_row = (
            session.query(PaperMetadata)
            .filter(PaperMetadata.user_id == user_id, PaperMetadata.paper_id == paper_id)
            .first()
        )
        if not meta_row:
            return False
        meta_row.title = title.strip()[:500]
        meta_row.authors_json = json.dumps(authors)
        meta_row.abstract = abstract.strip()
        meta_row.topics_json = json.dumps(keywords)
        meta_row.publication_year = publication_year
        meta_row.journal_or_venue = journal_or_venue.strip()[:300]
        meta_row.doi = doi.strip()[:200]
        meta_row.research_field = research_domain.strip()[:120]

        rp = (
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.uploaded_file_id == paper_id)
            .first()
        )
        if rp:
            rp.title = meta_row.title
            rp.abstract = meta_row.abstract
            rp.publication_year = publication_year
            rp.journal_or_venue = meta_row.journal_or_venue
            rp.doi = meta_row.doi
            rp.research_domain = meta_row.research_field

            session.query(PaperAuthor).filter(PaperAuthor.research_paper_id == rp.id).delete()
            for idx, a in enumerate(authors, start=1):
                session.add(PaperAuthor(user_id=user_id, research_paper_id=rp.id, author_name=a[:200], author_order=idx))

            session.query(ResearchKeyword).filter(ResearchKeyword.research_paper_id == rp.id).delete()
            for kw in keywords:
                session.add(ResearchKeyword(user_id=user_id, research_paper_id=rp.id, keyword=kw[:150]))
        return True


def get_paper_pdf_bytes(user_id: int, paper_id: int) -> Optional[bytes]:
    """Fetch original PDF bytes from PostgreSQL/DB binary storage or local path fallback."""
    with get_session() as session:
        paper = (
            session.query(UploadedFile)
            .filter(UploadedFile.user_id == user_id, UploadedFile.id == paper_id)
            .first()
        )
        if not paper:
            return None
        if paper.file_bytes:
            return bytes(paper.file_bytes)
        if paper.file_path and Path(paper.file_path).exists():
            return Path(paper.file_path).read_bytes()
        return None


def check_duplicate_upload_hash(user_id: int, file_hash: str) -> Optional[str]:
    with get_session() as session:
        row = (
            session.query(UploadedFile)
            .filter(UploadedFile.user_id == user_id, UploadedFile.file_hash == file_hash)
            .first()
        )
        return row.filename if row else None


def mark_paper_indexed(user_id: int, paper_id: int, indexed: bool = True) -> None:
    with get_session() as session:
        paper = (
            session.query(UploadedFile)
            .filter(UploadedFile.user_id == user_id, UploadedFile.id == paper_id)
            .first()
        )
        if paper:
            paper.is_indexed = indexed


def record_paper_view(user_id: int, paper_id: Optional[int] = None, research_paper_id: Optional[int] = None) -> None:
    with get_session() as session:
        rp = None
        if research_paper_id:
            rp = session.query(ResearchPaper).filter(ResearchPaper.user_id == user_id, ResearchPaper.id == research_paper_id).first()
        elif paper_id:
            rp = session.query(ResearchPaper).filter(ResearchPaper.user_id == user_id, ResearchPaper.uploaded_file_id == paper_id).first()
        if rp:
            rp.last_viewed_at = _utcnow()


def get_recently_viewed_papers(user_id: int, limit: int = 10) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.last_viewed_at.isnot(None))
            .order_by(ResearchPaper.last_viewed_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "uploaded_file_id": r.uploaded_file_id,
                "title": r.title,
                "research_domain": r.research_domain,
                "publication_year": r.publication_year,
                "last_viewed_at": r.last_viewed_at,
            }
            for r in rows
        ]


def get_user_papers(user_id: int) -> Dict[str, Dict[str, Any]]:
    """Return user's uploaded papers keyed by filename."""
    with get_session() as session:
        papers = (
            session.query(UploadedFile)
            .filter(UploadedFile.user_id == user_id)
            .order_by(UploadedFile.created_at.desc())
            .all()
        )
        metas = {
            m.paper_id: m
            for m in session.query(PaperMetadata).filter(PaperMetadata.user_id == user_id).all()
        }
        rps = {
            r.uploaded_file_id: r
            for r in session.query(ResearchPaper).filter(ResearchPaper.user_id == user_id, ResearchPaper.uploaded_file_id.isnot(None)).all()
        }
        result: Dict[str, Dict[str, Any]] = {}
        for p in papers:
            m = metas.get(p.id)
            rp = rps.get(p.id)
            result[p.filename] = {
                "id": p.id,
                "research_paper_id": rp.id if rp else None,
                "filename": p.filename,
                "text": p.full_text,
                "pages": p.page_count,
                "page_texts": _loads(p.pages_json, []),
                "file_path": p.file_path,
                "file_size": p.file_size,
                "has_binary": bool(p.file_bytes),
                "is_indexed": p.is_indexed,
                "created_at": p.created_at,
                "title": m.title if m else p.filename,
                "authors": _loads(m.authors_json, []) if m else [],
                "abstract": m.abstract if m else "",
                "introduction": rp.introduction if rp else "",
                "methodology": rp.methodology if rp else "",
                "results": rp.results if rp else "",
                "conclusion": rp.conclusion if rp else "",
                "references": rp.references_text if rp else "",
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
            session.query(UploadedFile)
            .filter(UploadedFile.user_id == user_id, UploadedFile.id == paper_id)
            .first()
        )
        if not paper:
            return False
        fname = paper.filename
        session.query(PaperMetadata).filter(PaperMetadata.user_id == user_id, PaperMetadata.paper_id == paper_id).delete()
        session.query(UploadedFileRecord).filter(UploadedFileRecord.user_id == user_id, UploadedFileRecord.paper_id == paper_id).delete()
        session.delete(paper)

    log_user_activity(
        event_type="PDF Delete",
        user_id=user_id,
        status="success",
        details=f"Deleted uploaded PDF '{fname}'",
    )
    return True


# ============================================================
# SUMMARIES, ANALYSES, GAPS & TRENDS
# ============================================================

def save_research_summary(
    user_id: int, paper_id: int, paper_title: str, summary_text: str, summary_type: str = "extractive"
) -> int:
    with get_session() as session:
        row = ResearchSummary(
            user_id=user_id,
            paper_id=paper_id,
            paper_title=paper_title[:500],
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
            paper_title=paper_title[:500],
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
            paper_title=paper_title[:500],
            category=category[:200],
            gap_type=gap_type[:80],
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


def save_research_trends_rows(user_id: int, trend_rows: List[Dict[str, Any]], period_label: str) -> None:
    if not trend_rows:
        return
    with get_session() as session:
        session.query(ResearchTrend).filter(
            ResearchTrend.user_id == user_id,
            ResearchTrend.period_label == period_label,
        ).delete()
        for row in trend_rows[:25]:
            session.add(ResearchTrend(
                user_id=user_id,
                topic=str(row.get("Topic", ""))[:200],
                period_label=period_label[:80],
                previous_count=int(row.get("previous_count", 0) or 0),
                current_count=int(row.get("current_count", 0) or 0),
                growth_pct=row.get("Growth (%)"),
                classification=str(row.get("Classification", "Stable"))[:80],
            ))


# ============================================================
# AI CHAT HISTORY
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
        row = AIChatHistory(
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
            session.query(AIChatHistory)
            .filter(AIChatHistory.user_id == user_id)
            .order_by(AIChatHistory.created_at.desc())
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
            session.query(AIChatHistory)
            .filter(AIChatHistory.user_id == user_id, AIChatHistory.conversation_id == conversation_id)
            .order_by(AIChatHistory.created_at.asc(), AIChatHistory.id.asc())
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
        return (
            session.query(AIChatHistory)
            .filter(AIChatHistory.user_id == user_id, AIChatHistory.conversation_id == conversation_id)
            .delete()
        )


# ============================================================
# SEARCH HISTORY, DASHBOARD SNAPSHOTS & SAVED RESEARCH
# ============================================================

def save_search_history(
    user_id: int,
    query: str,
    filters: Dict[str, Any],
    sources_used: List[str],
    results: List[Dict[str, Any]],
) -> int:
    with get_session() as session:
        row = UserSearchHistory(
            user_id=user_id,
            query=query[:500],
            filters_json=json.dumps(filters),
            sources_used=", ".join(sources_used),
            result_count=len(results),
            results_json=json.dumps(results[:30]),
        )
        session.add(row)
        session.flush()
        sid = row.id

    log_user_activity(
        event_type="Search",
        user_id=user_id,
        status="success",
        details=f"Query '{query[:80]}' -> {len(results)} results",
    )
    return sid


def get_user_search_history(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(UserSearchHistory)
            .filter(UserSearchHistory.user_id == user_id)
            .order_by(UserSearchHistory.created_at.desc())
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
            session.query(UserSearchHistory)
            .filter(UserSearchHistory.user_id == user_id, UserSearchHistory.id == search_id)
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
    authors_list = [a.strip() for a in (paper.get("authors") or []) if a and a.strip()]
    author_ids = paper.get("author_ids") or []
    topics_list = [t.strip() for t in (paper.get("topics") or []) if t and t.strip()]
    field = (paper.get("research_field") or paper.get("research_domain") or "Other")[:120]

    with get_session() as session:
        existing = (
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.external_id == ext_id)
            .first()
        )
        if existing:
            existing.is_favorite = existing.is_favorite or is_favorite
            existing.in_library = existing.in_library or in_library
            if notes:
                existing.notes = notes
            return existing.id

        row = ResearchPaper(
            user_id=user_id,
            external_id=ext_id,
            title=title,
            abstract=paper.get("abstract") or "",
            publication_year=paper.get("publication_year"),
            journal_or_venue=(paper.get("journal_or_venue") or "")[:300],
            doi=(paper.get("doi") or "")[:200],
            citation_count=paper.get("citation_count"),
            research_domain=field,
            source=(paper.get("source") or "Explorer")[:80],
            paper_url=(paper.get("paper_url") or "")[:500],
            pdf_url=(paper.get("pdf_url") or "")[:500],
            is_favorite=is_favorite,
            in_library=in_library,
            notes=notes,
        )
        session.add(row)
        session.flush()

        for idx, a_name in enumerate(authors_list, start=1):
            ext_aid = ""
            if idx - 1 < len(author_ids) and isinstance(author_ids[idx - 1], dict):
                ext_aid = str(author_ids[idx - 1].get("id") or "")
            session.add(PaperAuthor(
                user_id=user_id,
                research_paper_id=row.id,
                author_name=a_name[:200],
                external_author_id=ext_aid[:255],
                author_order=idx,
            ))

        session.add(PaperCategory(user_id=user_id, research_paper_id=row.id, category_name=field))
        for t in topics_list[:8]:
            session.add(ResearchKeyword(user_id=user_id, research_paper_id=row.id, keyword=t[:150], source_type="api_topic"))
        return row.id


def get_saved_research(user_id: int) -> List[Dict[str, Any]]:
    with get_session() as session:
        rows = (
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.uploaded_file_id.is_(None))
            .order_by(ResearchPaper.created_at.desc())
            .all()
        )
        paper_ids = [r.id for r in rows]
        authors_by_pid: Dict[int, List[str]] = {}
        author_ids_by_pid: Dict[int, List[Dict[str, str]]] = {}
        kw_by_pid: Dict[int, List[str]] = {}

        if paper_ids:
            for pa in (
                session.query(PaperAuthor)
                .filter(PaperAuthor.research_paper_id.in_(paper_ids))
                .order_by(PaperAuthor.author_order.asc())
                .all()
            ):
                authors_by_pid.setdefault(pa.research_paper_id, []).append(pa.author_name)
                author_ids_by_pid.setdefault(pa.research_paper_id, []).append({
                    "name": pa.author_name,
                    "id": pa.external_author_id,
                })
            for kw in session.query(ResearchKeyword).filter(ResearchKeyword.research_paper_id.in_(paper_ids)).all():
                kw_by_pid.setdefault(kw.research_paper_id, []).append(kw.keyword)

        return [
            {
                "id": r.id,
                "external_id": r.external_id,
                "title": r.title,
                "authors": authors_by_pid.get(r.id, []),
                "author_ids": author_ids_by_pid.get(r.id, []),
                "publication_year": r.publication_year,
                "journal_or_venue": r.journal_or_venue,
                "doi": r.doi,
                "citation_count": r.citation_count,
                "abstract": r.abstract,
                "topics": kw_by_pid.get(r.id, []),
                "research_field": r.research_domain,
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
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.id == saved_id)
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
            session.query(ResearchPaper)
            .filter(ResearchPaper.user_id == user_id, ResearchPaper.id == saved_id)
            .first()
        )
        if not row:
            return False
        session.delete(row)
        return True
