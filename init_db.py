"""Standalone database initialization script."""

from database.db import init_db
from config import DATABASE_URL


if __name__ == "__main__":
    init_db()
    print(f"Database initialized successfully at: {DATABASE_URL}")
