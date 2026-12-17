# AI Scientific Literature Evolution Tracker

**Discover Research. Analyze Knowledge. Predict the Future.**

A production-ready, multi-user scientific research platform built with Python, Streamlit, SQLAlchemy (PostgreSQL & SQLite), PyMuPDF/pdfplumber/PyPDF, ChromaDB, Cloud AI / Ollama (`llama3.2`), Plotly, NetworkX, PyVis, SMTP security notifications, and live academic literature APIs (OpenAlex, Crossref, Semantic Scholar, arXiv).

---

## 1. Key Capabilities

1. **Authentication, Persistent Sessions & Account Recovery**: Normalized email registration, duplicate prevention, `bcrypt` password hashing, `User_Sessions` table for browser refresh persistence, lockout protection after repeated failed logins, password reset/recovery, and strict per-user data isolation.
2. **PostgreSQL-First Permanent Database (13+ Tables)**: SQLAlchemy 2.0 ORM with connection pooling, `postgres://` URL normalization, health checks (`check_db_health`), and automatic forward migrations (`init_db.py`) across `Users`, `User_Sessions`, `Research_Papers`, `Paper_Authors`, `Paper_Categories`, `Uploaded_Papers`/`Uploaded_Files`, `Research_Summaries`, `Research_Keywords`, `Research_Trends`, `Search_History`, `User_Activity_Logs`, `Chat_History`, and `Notifications`.
3. **Persistent PDF Upload & Multi-Engine Extraction**: Validates `.pdf` headers, size limits, corruption, and password protection; extracts text and sections (`Title`, `Authors`, `Abstract`, `Introduction`, `Methodology`, `Results`, `Conclusion`, `References`, `Keywords`) using **PyMuPDF**, **pdfplumber**, and **PyPDF**; stores binary PDFs in PostgreSQL (`BYTEA`) so uploads and downloads survive Render restarts; supports manual metadata editing.
4. **AI Research Analysis & ResearchMate AI (RAG)**: Supports Cloud LLM APIs (`GROQ_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `AI_API_KEY` + `AI_BASE_URL`) on Render and local Ollama (`llama3.2`) with automatic RAG re-indexing from PostgreSQL and grounded extractive fallbacks.
5. **Live Research Paper Explorer**: Real-time deduplicated discovery across **OpenAlex**, **Crossref**, **Semantic Scholar**, and **arXiv** with year/domain filters, sorting, citations, DOIs, and library saving.
6. **Research Analytics & Admin Activity Dashboard**: Interactive Plotly charts, KPIs, trending topic growth, author analytics, and a role-protected **Admin Activity Dashboard** tracking registrations, logins, logouts, failed attempts, and email notifications.
7. **SMTP Email Security Notifications**: Sends activity alerts (Registration, Login, Logout, Failed Login, Password Reset) to `ADMIN_NOTIFICATION_EMAIL` (`gandhamproveen@gmail.com`) with retries, rate limiting, and non-blocking delivery logging—never exposing passwords, hashes, tokens, or API keys.

---

## 2. Render Production Deployment Guide

This repository includes `render.yaml`, `Procfile`, and `.streamlit/config.toml` configured for Render:

1. Push repository to GitHub (`main` branch).
2. In Render Dashboard, choose **New + -> Blueprint** (uses `render.yaml`) or create a **Web Service** + **PostgreSQL** database:
   - **Build Command**: `pip install -r requirements.txt && python init_db.py`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - **Health Check Path**: `/_stcore/health`
3. Set these **Environment Variables** in Render (never commit secrets to GitHub):
   - `DATABASE_URL`: Linked from Render PostgreSQL database
   - `APP_SECRET_KEY`: Random 64-char secret string
   - `ADMIN_NOTIFICATION_EMAIL`: `gandhamproveen@gmail.com`
   - `ADMIN_EMAILS`: `gandhamproveen@gmail.com`
   - `SMTP_HOST`: `smtp.gmail.com`, `SMTP_PORT`: `587`, `SMTP_USE_TLS`: `true`
   - `SMTP_USER`: Your Gmail address
   - `SMTP_PASSWORD`: Your 16-character Gmail **App Password**
   - `AI_API_KEY` (or `GROQ_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY`) for cloud AI synthesis on Render

---

## 3. Local Development Setup (VS Code / Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python init_db.py
.\.venv\Scripts\streamlit.exe run app.py
```

*(Optional local enhancement: install `sentence-transformers` and run `ollama serve` + `ollama pull llama3.2` for local offline LLM inference.)*

---

## 4. Running End-to-End Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
