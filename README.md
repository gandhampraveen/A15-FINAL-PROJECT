# AI Scientific Literature Evolution Tracker

**Discover Research. Analyze Knowledge. Predict the Future.**

An AI-powered, multi-user scientific research platform built with Python, Streamlit, SQLAlchemy, ChromaDB, Sentence Transformers, Ollama (`llama3.2`), Plotly, NetworkX, PyVis, and live academic literature APIs (OpenAlex, Crossref, Semantic Scholar, arXiv).

---

## 1. Key Capabilities

1. **Authentication & User Isolation**: Secure registration (`bcrypt` hashing), email/username login, Remember Me signed tokens, password reset flow, and strict per-user database and vector-store isolation.
2. **Persistent Database (SQLite / PostgreSQL-ready)**: SQLAlchemy ORM across 10 domain tables (`Users`, `Uploaded_Papers`, `Paper_Metadata`, `Research_Analysis`, `Research_Summaries`, `Research_Gaps`, `Chat_History`, `Search_History`, `Dashboard_History`, `Saved_Research`).
3. **ResearchMate AI (RAG Chatbot)**: Page-aware PDF chunking, ChromaDB vector retrieval, Ollama Llama 3.2 synthesis with `[Paper, p. X]` citations, grounded fallback when Ollama is offline, and separate General Research Assistance mode.
4. **Live Research Paper Explorer**: Real-time search across **OpenAlex**, **Crossref**, **Semantic Scholar**, and **arXiv** with deduplication, filtering, sorting, citations, DOIs, open-access PDF download/ingestion, favourites, and side-by-side comparison.
5. **Advanced Research Analytics Dashboard**: Global dynamic filters, 7 KPIs, NLP topic extraction, yearly publication trends, Trending Topics growth classification (distinguishing publication growth from citation impact), ID-aware Author Analytics & collaboration networks, and Field Distribution.
6. **12-Field Paper Analysis & Gap Intelligence**: Structured extraction with page citations, recurring cross-paper challenges, underexplored topics, and AI-assisted gap synthesis separating author-stated limitations from AI-inferred opportunities.
7. **Interactive Knowledge Graph**: Multi-entity NetworkX + PyVis graph linking Papers, Authors, Topics, Algorithms, Technologies, and Research Methods with search and node inspection.
8. **Downloadable Reports & Themes**: CSV, Excel (`.xlsx`), PDF (`.pdf`), TXT, and interactive HTML exports, plus Light & Dark UI themes.

---

## 2. Project Structure

```text
├── app.py                     # Main Streamlit application & 20-module router
├── config.py                  # Environment & path configuration
├── init_db.py                 # Standalone database initialization script
├── ai_gap_analysis.py         # Ollama & grounded research gap analysis
├── knowledge_graph.py         # Multi-entity NetworkX + PyVis graph engine
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── database/
│   ├── db.py                  # SQLAlchemy engine & session scope
│   └── models.py              # 10 ORM models with user_id isolation
├── services/
│   ├── auth_service.py        # Registration, bcrypt auth, tokens, profile
│   ├── history_service.py     # User-scoped persistence & history CRUD
│   ├── pdf_service.py         # PDF validation, extraction, 12-field analysis
│   ├── rag_service.py         # Chunking, embeddings, ChromaDB, Ollama chat
│   ├── academic_api_service.py# OpenAlex, Crossref, Semantic Scholar, arXiv
│   ├── analytics_service.py   # KPIs, NLP topics, trends, author analytics
│   └── export_service.py      # CSV, Excel (.xlsx), and PDF report exports
├── modules/                   # Modular Streamlit UI pages
│   ├── styles.py
│   ├── auth_ui.py
│   ├── dashboard_ui.py
│   ├── explorer_ui.py
│   ├── papers_ui.py
│   ├── gaps_ui.py
│   ├── chatbot_ui.py
│   ├── kg_ui.py
│   └── history_ui.py
├── tests/
│   └── test_platform.py       # Automated pytest verification suite
├── data/                      # SQLite DB, uploaded PDFs, ChromaDB vectors
└── outputs/                   # Generated interactive HTML graphs
```

---

## 3. Installation & Setup (VS Code / Windows)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional)
copy .env.example .env

# 4. Initialize database tables
python init_db.py
```

---

## 4. API & Ollama Configuration

- **Ollama (Local LLM)**: Install Ollama, start the service (`ollama serve`), and pull the default model:
  ```powershell
  ollama pull llama3.2
  ```
  If Ollama is not running, PDF analysis, RAG passage retrieval with page citations, analytics, and academic API discovery still work with graceful fallbacks.
- **Academic APIs**: OpenAlex, Crossref, and arXiv work without keys. Optional environment variables in `.env`:
  - `OPENALEX_EMAIL` / `CROSSREF_MAILTO`: polite pool identifiers for higher throughput.
  - `SEMANTIC_SCHOLAR_API_KEY`: optional key to avoid public rate limits (`HTTP 429`).
- **PostgreSQL Migration**: Update `DATABASE_URL` in `.env` (for example `postgresql+psycopg2://user:password@localhost:5432/literature_tracker`) and run `python init_db.py`.

---

## 5. Running the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 6. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
