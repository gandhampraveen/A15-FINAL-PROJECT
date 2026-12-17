"""SQLAlchemy ORM models covering all 13 required domain tables + analysis/gap extensions."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from database.db import Base


def _utcnow():
    return datetime.now(timezone.utc)


# 1. Users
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
    failed_login_attempts = Column(Integer, default=0, nullable=False)
    locked_until = Column(DateTime(timezone=True), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_login_at = Column(DateTime(timezone=True), nullable=True)
    last_logout_at = Column(DateTime(timezone=True), nullable=True)

    sessions = relationship("UserSession", back_populates="user", cascade="all, delete-orphan")
    papers = relationship("UploadedFile", back_populates="user", cascade="all, delete-orphan")
    research_papers = relationship("ResearchPaper", back_populates="user", cascade="all, delete-orphan")
    analyses = relationship("ResearchAnalysis", back_populates="user", cascade="all, delete-orphan")
    summaries = relationship("ResearchSummary", back_populates="user", cascade="all, delete-orphan")
    gaps = relationship("ResearchGap", back_populates="user", cascade="all, delete-orphan")
    chats = relationship("AIChatHistory", back_populates="user", cascade="all, delete-orphan")
    searches = relationship("UserSearchHistory", back_populates="user", cascade="all, delete-orphan")
    activity_logs = relationship("UserActivityLog", back_populates="user", cascade="all, delete-orphan")
    notifications = relationship("Notification", back_populates="user", cascade="all, delete-orphan")
    dashboards = relationship("DashboardHistory", back_populates="user", cascade="all, delete-orphan")


# 2. User Sessions
class UserSession(Base):
    __tablename__ = "User_Sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    session_ref = Column(String(64), nullable=False, unique=True, index=True)
    token_hash = Column(String(128), nullable=False, index=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_seen_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    logged_out_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User", back_populates="sessions")


# 6. Uploaded Files (also mapped to Uploaded_Papers for seamless compatibility)
class UploadedFile(Base):
    __tablename__ = "Uploaded_Papers"
    __table_args__ = (
        UniqueConstraint("user_id", "filename", name="uq_user_paper_filename"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)
    file_path = Column(String(500), nullable=False)
    file_bytes = Column(LargeBinary, nullable=True)  # Persistent binary storage across Render restarts
    file_size = Column(Integer, default=0, nullable=False)
    page_count = Column(Integer, default=0, nullable=False)
    full_text = Column(Text, nullable=False)
    pages_json = Column(Text, nullable=False)
    is_indexed = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="papers")
    research_paper = relationship("ResearchPaper", back_populates="uploaded_file", uselist=False, cascade="all, delete-orphan")
    analyses = relationship("ResearchAnalysis", back_populates="paper", cascade="all, delete-orphan")
    summaries = relationship("ResearchSummary", back_populates="paper", cascade="all, delete-orphan")
    gaps = relationship("ResearchGap", back_populates="paper", cascade="all, delete-orphan")


# Explicit Uploaded_Files view/table model for schema completeness
class UploadedFileRecord(Base):
    __tablename__ = "Uploaded_Files"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    original_filename = Column(String(255), nullable=False)
    mime_type = Column(String(100), default="application/pdf", nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)
    file_size = Column(Integer, default=0, nullable=False)
    storage_backend = Column(String(50), default="database", nullable=False)
    storage_key = Column(String(500), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


# 3. Research Papers
class ResearchPaper(Base):
    __tablename__ = "Research_Papers"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    uploaded_file_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="CASCADE"), nullable=True, index=True)
    external_id = Column(String(255), default="", nullable=False, index=True)
    title = Column(String(500), nullable=False)
    abstract = Column(Text, default="", nullable=False)
    introduction = Column(Text, default="", nullable=False)
    methodology = Column(Text, default="", nullable=False)
    results = Column(Text, default="", nullable=False)
    conclusion = Column(Text, default="", nullable=False)
    references_text = Column(Text, default="", nullable=False)
    publication_year = Column(Integer, nullable=True, index=True)
    journal_or_venue = Column(String(300), default="", nullable=False)
    doi = Column(String(200), default="", nullable=False, index=True)
    citation_count = Column(Integer, nullable=True)
    research_domain = Column(String(120), default="Computer Science", nullable=False)
    source = Column(String(80), default="Uploaded PDF", nullable=False)
    paper_url = Column(String(500), default="", nullable=False)
    pdf_url = Column(String(500), default="", nullable=False)
    is_favorite = Column(Boolean, default=False, nullable=False)
    in_library = Column(Boolean, default=True, nullable=False)
    notes = Column(Text, default="", nullable=False)
    last_viewed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="research_papers")
    uploaded_file = relationship("UploadedFile", back_populates="research_paper")
    authors = relationship("PaperAuthor", back_populates="research_paper", cascade="all, delete-orphan")
    categories = relationship("PaperCategory", back_populates="research_paper", cascade="all, delete-orphan")
    keywords = relationship("ResearchKeyword", back_populates="research_paper", cascade="all, delete-orphan")


# 4. Paper Authors
class PaperAuthor(Base):
    __tablename__ = "Paper_Authors"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    research_paper_id = Column(Integer, ForeignKey("Research_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    author_name = Column(String(200), nullable=False, index=True)
    external_author_id = Column(String(255), default="", nullable=False)
    author_order = Column(Integer, default=1, nullable=False)

    research_paper = relationship("ResearchPaper", back_populates="authors")


# 5. Paper Categories
class PaperCategory(Base):
    __tablename__ = "Paper_Categories"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    research_paper_id = Column(Integer, ForeignKey("Research_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    category_name = Column(String(150), nullable=False, index=True)
    confidence = Column(Float, default=1.0, nullable=False)

    research_paper = relationship("ResearchPaper", back_populates="categories")


# 7. Research Summaries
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
    paper = relationship("UploadedFile", back_populates="summaries")


# 8. Research Keywords
class ResearchKeyword(Base):
    __tablename__ = "Research_Keywords"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    research_paper_id = Column(Integer, ForeignKey("Research_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    keyword = Column(String(150), nullable=False, index=True)
    score = Column(Float, default=1.0, nullable=False)
    source_type = Column(String(50), default="extracted", nullable=False)

    research_paper = relationship("ResearchPaper", back_populates="keywords")


# 9. Research Trends
class ResearchTrend(Base):
    __tablename__ = "Research_Trends"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    topic = Column(String(200), nullable=False, index=True)
    period_label = Column(String(80), nullable=False)
    previous_count = Column(Integer, default=0, nullable=False)
    current_count = Column(Integer, default=0, nullable=False)
    growth_pct = Column(Float, nullable=True)
    classification = Column(String(80), default="Stable", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


# 10. User Search History
class UserSearchHistory(Base):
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


# 11. User Activity Logs
class UserActivityLog(Base):
    __tablename__ = "User_Activity_Logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="SET NULL"), nullable=True, index=True)
    user_email = Column(String(255), default="", nullable=False, index=True)
    event_type = Column(String(80), nullable=False, index=True)
    status = Column(String(40), default="success", nullable=False)
    details = Column(Text, default="", nullable=False)
    session_ref = Column(String(64), default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="activity_logs")


# 12. AI Chat History
class AIChatHistory(Base):
    __tablename__ = "Chat_History"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    conversation_id = Column(String(64), nullable=False, index=True)
    conversation_title = Column(String(255), default="New Research Chat", nullable=False)
    role = Column(String(20), nullable=False)
    message = Column(Text, nullable=False)
    mode = Column(String(30), default="rag", nullable=False)
    context_papers_json = Column(Text, default="[]", nullable=False)
    citations_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="chats")


# 13. Notifications
class Notification(Base):
    __tablename__ = "Notifications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="SET NULL"), nullable=True, index=True)
    recipient_email = Column(String(255), nullable=False)
    user_email = Column(String(255), default="", nullable=False)
    event_type = Column(String(80), nullable=False, index=True)
    subject = Column(String(300), nullable=False)
    body_preview = Column(Text, default="", nullable=False)
    status = Column(String(40), default="pending", nullable=False)
    attempts = Column(Integer, default=0, nullable=False)
    error_message = Column(Text, default="", nullable=False)
    session_ref = Column(String(64), default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="notifications")


# Preserved supporting tables (compatible with existing queries & analytics)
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


class ResearchAnalysis(Base):
    __tablename__ = "Research_Analysis"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("Users.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_id = Column(Integer, ForeignKey("Uploaded_Papers.id", ondelete="CASCADE"), nullable=False, index=True)
    paper_title = Column(String(500), nullable=False)
    analysis_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="analyses")
    paper = relationship("UploadedFile", back_populates="analyses")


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
    paper = relationship("UploadedFile", back_populates="gaps")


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


# Alias names for backwards compatibility
UploadedPaper = UploadedFile
ChatHistory = AIChatHistory
SearchHistory = UserSearchHistory
SavedResearch = ResearchPaper
