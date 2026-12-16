"""SQLAlchemy ORM models for all platform tables with strict user isolation."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from database.db import Base


def _utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "Users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(150), nullable=False)
    email = Column(String(255), nullable=False, unique=True, index=True)
    username = Column(String(80), nullable=False, unique=True, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), default="Researcher", nullable=False)
    affiliation = Column(String(200), default="", nullable=False)
    research_interests = Column(Text, default="", nullable=False)
    theme_preference = Column(String(20), default="light", nullable=False)
    preferred_model = Column(String(80), default="llama3.2", nullable=False)
    remember_token_hash = Column(String(255), nullable=True)
    remember_expires_at = Column(DateTime(timezone=True), nullable=True)
    reset_token_hash = Column(String(255), nullable=True)
    reset_expires_at = Column(DateTime(timezone=True), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_login_at = Column(DateTime(timezone=True), nullable=True)

    papers = relationship("UploadedPaper", back_populates="user", cascade="all, delete-orphan")
    metadata_records = relationship("PaperMetadata", back_populates="user", cascade="all, delete-orphan")
    analyses = relationship("ResearchAnalysis", back_populates="user", cascade="all, delete-orphan")
    summaries = relationship("ResearchSummary", back_populates="user", cascade="all, delete-orphan")
    gaps = relationship("ResearchGap", back_populates="user", cascade="all, delete-orphan")
    chats = relationship("ChatHistory", back_populates="user", cascade="all, delete-orphan")
    searches = relationship("SearchHistory", back_populates="user", cascade="all, delete-orphan")
    dashboards = relationship("DashboardHistory", back_populates="user", cascade="all, delete-orphan")
    saved_items = relationship("SavedResearch", back_populates="user", cascade="all, delete-orphan")


class UploadedPaper(Base):
    __tablename__ = "Uploaded_Papers"
    __table_args__ = (
        UniqueConstraint("user_id", "filename", name="uq_user_paper_filename"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer, default=0, nullable=False)
    page_count = Column(Integer, default=0, nullable=False)
    full_text = Column(Text, nullable=False)
    pages_json = Column(Text, nullable=False)  # JSON list of {"page": int, "text": str}
    is_indexed = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="papers")
    paper_metadata = relationship("PaperMetadata", back_populates="paper", cascade="all, delete-orphan")
    analyses = relationship("ResearchAnalysis", back_populates="paper", cascade="all, delete-orphan")
    summaries = relationship("ResearchSummary", back_populates="paper", cascade="all, delete-orphan")
    gaps = relationship("ResearchGap", back_populates="paper", cascade="all, delete-orphan")


class PaperMetadata(Base):
    __tablename__ = "Paper_Metadata"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="CASCADE"), nullable=True, index=True)
    title = Column(String(500), nullable=False)
    authors_json = Column(Text, default="[]", nullable=False)
    abstract = Column(Text, default="", nullable=False)
    publication_year = Column(Integer, nullable=True, index=True)
    journal_or_venue = Column(String(300), default="", nullable=False)
    doi = Column(String(200), default="", nullable=False, index=True)
    citation_count = Column(Integer, nullable=True)
    topics_json = Column(Text, default="[]", nullable=False)
    research_field = Column(String(120), default="Computer Science", nullable=False)
    source = Column(String(80), default="Uploaded PDF", nullable=False)
    paper_url = Column(String(500), default="", nullable=False)
    pdf_url = Column(String(500), default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="metadata_records")
    paper = relationship("UploadedPaper", back_populates="paper_metadata")


class ResearchAnalysis(Base):
    __tablename__ = "Research_Analysis"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_title = Column(String(500), nullable=False)
    analysis_json = Column(Text, nullable=False)  # 12 structured fields + page refs
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="analyses")
    paper = relationship("UploadedPaper", back_populates="analyses")


class ResearchSummary(Base):
    __tablename__ = "Research_Summaries"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_title = Column(String(500), nullable=False)
    summary_type = Column(String(50), default="extractive", nullable=False)
    summary_text = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="summaries")
    paper = relationship("UploadedPaper", back_populates="summaries")


class ResearchGap(Base):
    __tablename__ = "Research_Gaps"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="SET NULL"), nullable=True, index=True)
    paper_title = Column(String(500), nullable=False)
    category = Column(String(200), nullable=False)
    gap_type = Column(String(80), default="Author-Stated Limitation", nullable=False)
    statement = Column(Text, nullable=False)
    future_direction = Column(Text, default="", nullable=False)
    ai_report = Column(Text, default="", nullable=False)
    source_papers_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="gaps")
    paper = relationship("UploadedPaper", back_populates="gaps")


class ChatHistory(Base):
    __tablename__ = "Chat_History"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    conversation_id = Column(String(64), nullable=False, index=True)
    conversation_title = Column(String(255), default="New Research Chat", nullable=False)
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    message = Column(Text, nullable=False)
    mode = Column(String(30), default="rag", nullable=False)  # 'rag' or 'general'
    context_papers_json = Column(Text, default="[]", nullable=False)
    citations_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="chats")


class SearchHistory(Base):
    __tablename__ = "Search_History"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    query = Column(String(500), nullable=False)
    filters_json = Column(Text, default="{}", nullable=False)
    sources_used = Column(String(255), default="", nullable=False)
    result_count = Column(Integer, default=0, nullable=False)
    results_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="searches")


class DashboardHistory(Base):
    __tablename__ = "Dashboard_History"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    snapshot_name = Column(String(255), nullable=False)
    filters_json = Column(Text, default="{}", nullable=False)
    kpis_json = Column(Text, default="{}", nullable=False)
    notes = Column(Text, default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="dashboards")


class SavedResearch(Base):
    __tablename__ = "Saved_Research"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    external_id = Column(String(255), default="", nullable=False, index=True)
    title = Column(String(500), nullable=False)
    authors_json = Column(Text, default="[]", nullable=False)
    publication_year = Column(Integer, nullable=True)
    journal_or_venue = Column(String(300), default="", nullable=False)
    doi = Column(String(200), default="", nullable=False)
    citation_count = Column(Integer, nullable=True)
    abstract = Column(Text, default="", nullable=False)
    topics_json = Column(Text, default="[]", nullable=False)
    research_field = Column(String(120), default="Other", nullable=False)
    source = Column(String(80), default="Explorer", nullable=False)
    paper_url = Column(String(500), default="", nullable=False)
    pdf_url = Column(String(500), default="", nullable=False)
    is_favorite = Column(Boolean, default=True, nullable=False)
    in_library = Column(Boolean, default=True, nullable=False)
    notes = Column(Text, default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="saved_items")
