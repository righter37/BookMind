"""
本地书库 - SQLite 持久化
"""

import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "library.db"


def _conn():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS books (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                title         TEXT NOT NULL,
                author        TEXT,
                format        TEXT,
                file_path     TEXT NOT NULL UNIQUE,
                file_size_kb  INTEGER,
                source        TEXT,
                search_query  TEXT,
                category      TEXT DEFAULT '',
                downloaded_at TEXT DEFAULT (datetime('now','localtime'))
            )
        """)
        # 迁移：旧表没有 category 列时补上
        try:
            con.execute("ALTER TABLE books ADD COLUMN category TEXT DEFAULT ''")
        except Exception:
            pass


def add_book(title: str, file_path: str, fmt: str,
             author: str = "", source: str = "",
             search_query: str = "", category: str = "") -> int:
    init_db()
    size_kb = 0
    p = Path(file_path)
    if p.exists():
        size_kb = p.stat().st_size // 1024
    with _conn() as con:
        cur = con.execute(
            """INSERT OR REPLACE INTO books
               (title, author, format, file_path, file_size_kb, source, search_query, category)
               VALUES (?,?,?,?,?,?,?,?)""",
            (title, author, fmt, str(file_path), size_kb, source, search_query, category)
        )
        return cur.lastrowid


def search_local(query: str) -> list[dict]:
    """模糊匹配 title / author，返回行列表"""
    init_db()
    q = f"%{query}%"
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM books WHERE title LIKE ? OR author LIKE ? ORDER BY downloaded_at DESC",
            (q, q)
        ).fetchall()
    return [dict(r) for r in rows]


def list_all() -> list[dict]:
    init_db()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM books ORDER BY category, title"
        ).fetchall()
    return [dict(r) for r in rows]


def remove_missing():
    """清理文件已不存在的记录"""
    init_db()
    with _conn() as con:
        rows = con.execute("SELECT id, file_path FROM books").fetchall()
        for row in rows:
            if not Path(row["file_path"]).exists():
                con.execute("DELETE FROM books WHERE id=?", (row["id"],))


SUPPORTED_FORMATS = {".epub", ".pdf", ".txt", ".docx", ".html", ".rtf", ".md", ".mobi"}
BOOKS_DIR = Path(__file__).parent.parent / "books"


def sync_from_disk():
    """把 books/ 目录（含子目录）里未入库的文件补录到数据库"""
    init_db()
    if not BOOKS_DIR.exists():
        return
    with _conn() as con:
        known = {row[0] for row in con.execute("SELECT file_path FROM books").fetchall()}
        # rglob 递归扫所有子目录
        for f in BOOKS_DIR.rglob("*"):
            if not f.is_file():
                continue
            if f.suffix.lower() not in SUPPORTED_FORMATS:
                continue
            if str(f) in known:
                continue
            title = f.stem
            fmt = f.suffix.lstrip(".")
            size_kb = f.stat().st_size // 1024
            # 子目录名视为分类
            rel = f.relative_to(BOOKS_DIR)
            category = rel.parts[0] if len(rel.parts) > 1 else ""
            con.execute(
                """INSERT OR IGNORE INTO books (title, format, file_path, file_size_kb, source, category)
                   VALUES (?,?,?,?,'disk',?)""",
                (title, fmt, str(f), size_kb, category)
            )
            print(f"[library] 补录: {f.name} ({category or '根目录'})")
