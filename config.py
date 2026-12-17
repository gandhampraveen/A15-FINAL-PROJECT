"""Application configuration and environment settings (local & Render production)."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "AI Scientific Literature Evolution Tracker"
APP_TAGLINE = "Discover Research. Analyze Knowledge. Predict the Future."
APP_ENV = os.getenv("APP_ENV", "production" if os.getenv("RENDER") else "development")

DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma_db")))
OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", str(BASE_DIR / "outputs")))

for _dir in (DATA_DIR, UPLOADS_DIR, CHROMA_DIR, OUTPUTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


def normalize_database_url(raw_url: str) -> str:
    """Normalize Render/Heroku postgres:// URLs to SQLAlchemy postgresql+psycopg2://."""
    url = (raw_url or "").strip()
    if not url:
        return f"sqlite:///{(DATA_DIR / 'literature_tracker.db').as_posix()}"
    if url.startswith("postgres://"):
        return "postgresql+psycopg2://" + url[len("postgres://"):]
    if url.startswith("postgresql://") and "+psycopg" not in url:
        return "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


DEFAULT_SQLITE_URL = f"sqlite:///{(DATA_DIR / 'literature_tracker.db').as_posix()}"
DATABASE_URL = normalize_database_url(os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL))

# Security, sessions & upload limits
SECRET_KEY = os.getenv("APP_SECRET_KEY", "dev-local-secret-change-in-production")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
SESSION_TTL_DAYS = int(os.getenv("SESSION_TTL_DAYS", "14"))
FAILED_LOGIN_MAX_ATTEMPTS = int(os.getenv("FAILED_LOGIN_MAX_ATTEMPTS", "5"))
FAILED_LOGIN_WINDOW_MINUTES = int(os.getenv("FAILED_LOGIN_WINDOW_MINUTES", "15"))

# Admin & SMTP Email Notifications
ADMIN_NOTIFICATION_EMAIL = os.getenv("ADMIN_NOTIFICATION_EMAIL", "gandhamproveen@gmail.com").strip()
ADMIN_EMAILS = {
    e.strip().lower()
    for e in os.getenv("ADMIN_EMAILS", "gandhamproveen@gmail.com").split(",")
    if e.strip()
}

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_FROM_EMAIL = os.getenv("SMTP_FROM_EMAIL", SMTP_USER or ADMIN_NOTIFICATION_EMAIL).strip()
SMTP_USE_TLS = os.getenv("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes")
SMTP_MAX_RETRIES = int(os.getenv("SMTP_MAX_RETRIES", "3"))

# AI / LLM Configuration (supports Cloud OpenAI-compatible, Gemini, Groq, and Local Ollama)
AI_PROVIDER = os.getenv("AI_PROVIDER", "auto").strip().lower()
AI_API_KEY = (
    os.getenv("AI_API_KEY")
    or os.getenv("GROQ_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or os.getenv("GEMINI_API_KEY")
    or ""
).strip()
AI_BASE_URL = os.getenv("AI_BASE_URL", "").strip()
AI_MODEL = os.getenv("AI_MODEL", "").strip()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

# Academic APIs
OPENALEX_EMAIL = os.getenv("OPENALEX_EMAIL", "")
CROSSREF_MAILTO = os.getenv("CROSSREF_MAILTO", "")
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
API_TIMEOUT_SECONDS = int(os.getenv("API_TIMEOUT_SECONDS", "15"))
