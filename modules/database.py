"""
modules/database.py - Zarządzanie bazą danych SQLite dla Yllia Daily Notes
"""

import json
import sqlite3
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from contextlib import contextmanager


logger = logging.getLogger(__name__)

BASE_PATH = Path(__file__).parent.parent
DB_PATH = BASE_PATH / "db" / "journal.db"
RECORDINGS_PATH = BASE_PATH / "recordings"


def initialize_storage() -> None:
    (BASE_PATH / "db").mkdir(parents=True, exist_ok=True)
    RECORDINGS_PATH.mkdir(parents=True, exist_ok=True)


def get_recordings_folder(entry_date: date) -> Path:
    folder = RECORDINGS_PATH / entry_date.strftime("%Y") / entry_date.strftime("%m") / entry_date.strftime("%d")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    except sqlite3.Error as e:
        logger.error(f"Błąd bazy danych: {e}")
        raise
    finally:
        conn.close()


def _safe_json(s: str, default: Any = None) -> Any:
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return default if default is not None else []


# ==================== Inicjalizacja ====================

def init_database() -> None:
    initialize_storage()
    with _conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_date DATE NOT NULL UNIQUE,
                title TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS audio_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                format TEXT,
                source TEXT,
                status TEXT DEFAULT 'raw',
                label TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (entry_id) REFERENCES entries(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS transcriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                audio_id INTEGER NOT NULL UNIQUE,
                text_content TEXT NOT NULL,
                text_with_timestamps TEXT,
                model_used TEXT,
                language TEXT DEFAULT 'pl',
                processing_time_sec REAL,
                is_edited BOOLEAN DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (audio_id) REFERENCES audio_files(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS prompts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                content TEXT NOT NULL,
                is_active BOOLEAN DEFAULT 1,
                usage_count INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS llm_outputs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_id INTEGER NOT NULL,
                audio_id INTEGER,
                transcription_id INTEGER,
                prompt_id INTEGER,
                output_content TEXT NOT NULL,
                model_name TEXT,
                endpoint_url TEXT,
                tokens_input INTEGER,
                tokens_output INTEGER,
                processing_time_sec REAL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (entry_id) REFERENCES entries(id) ON DELETE CASCADE,
                FOREIGN KEY (audio_id) REFERENCES audio_files(id) ON DELETE SET NULL,
                FOREIGN KEY (transcription_id) REFERENCES transcriptions(id) ON DELETE SET NULL,
                FOREIGN KEY (prompt_id) REFERENCES prompts(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_entries_date ON entries(entry_date);
            CREATE INDEX IF NOT EXISTS idx_audio_entry ON audio_files(entry_id);
            CREATE INDEX IF NOT EXISTS idx_transcriptions_audio ON transcriptions(audio_id);
            CREATE INDEX IF NOT EXISTS idx_llm_outputs_entry ON llm_outputs(entry_id);
        """)
        conn.commit()
    _insert_default_prompts()
    logger.info("Baza danych zainicjalizowana")


def _insert_default_prompts() -> None:
    defaults = [
        (
            "Na blog",
            "Jesteś autorem bloga osobistego.\n\n"
            "Na podstawie poniższej notatki głosowej napisz gotowy post blogowy. "
            "Nadaj mu tytuł, wstęp zachęcający do czytania, rozwinięcie i zwięzłe zakończenie. "
            "Styl: osobisty, autentyczny, przystępny. Format: markdown.\n\n"
            "---\n\n{TRANSCRIPTION}",
        ),
        (
            "Do dziennika",
            "Jesteś moim prywatnym asystentem pomagającym mi prowadzić dziennik.\n\n"
            "Na podstawie poniższej notatki głosowej napisz wpis do dziennika w pierwszej osobie. "
            "Zachowaj mój głos i perspektywę, nadaj tekstowi refleksyjną formę. "
            "Usuń powtórzenia i jąkania. Format: markdown.\n\n"
            "---\n\n{TRANSCRIPTION}",
        ),
        (
            "Esencja",
            "Przeanalizuj poniższą notatkę głosową i wyodrębnij jej esencję.\n\n"
            "Stwórz dokument markdown zawierający:\n\n"
            "## Główna myśl\nJedno zdanie oddające sedno całej notatki.\n\n"
            "## Kluczowe spostrzeżenia\nLista najważniejszych wniosków i obserwacji.\n\n"
            "## Cytaty warte zachowania\nFragmenty szczególnie trafne lub inspirujące.\n\n"
            "---\n\n{TRANSCRIPTION}",
        ),
        (
            "Kreatywne",
            "Przekształć poniższy surowy strumień myśli w przejrzysty, inspirujący tekst.\n\n"
            "Zachowaj sens i oryginalność wypowiedzi, ale:\n"
            "- Usuń powtórzenia i wypełniacze\n"
            "- Nadaj tekstu logiczną strukturę z nagłówkami\n"
            "- Popraw styl, zachowując autentyczny głos\n"
            "- Dodaj metaforę lub obraz, który wzbogaci przekaz\n\n"
            "Rezultat powinien być przyjemny do czytania za rok. Format: markdown.\n\n"
            "---\n\n{TRANSCRIPTION}",
        ),
        (
            "Główne punkty",
            "Masz przed sobą notatki z całego dnia. Wyodrębnij najważniejsze informacje.\n\n"
            "Format (markdown):\n\n"
            "## Główne punkty\nLista kluczowych wniosków i obserwacji.\n\n"
            "## Decyzje i postanowienia\nDecyzje już podjęte.\n\n"
            "## Do zrobienia\nKonkretne zadania i następne kroki.\n\n"
            "---\n\n{ALL_DAY_TRANSCRIPTIONS}",
        ),
    ]
    with _conn() as conn:
        for name, content in defaults:
            conn.execute(
                "INSERT OR IGNORE INTO prompts (name, content) VALUES (?, ?)",
                (name, content),
            )
        conn.commit()


# ==================== Entries ====================

def get_or_create_entry(entry_date: date) -> int:
    with _conn() as conn:
        row = conn.execute(
            "SELECT id FROM entries WHERE entry_date = ?", (entry_date.isoformat(),)
        ).fetchone()
        if row:
            return row["id"]
        cur = conn.execute(
            "INSERT INTO entries (entry_date) VALUES (?)", (entry_date.isoformat(),)
        )
        conn.commit()
        return cur.lastrowid


def get_entry(entry_date: date) -> Optional[Dict]:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM entries WHERE entry_date = ?", (entry_date.isoformat(),)
        ).fetchone()
        return dict(row) if row else None


def delete_entry(entry_date: date) -> bool:
    with _conn() as conn:
        cur = conn.execute(
            "DELETE FROM entries WHERE entry_date = ?", (entry_date.isoformat(),)
        )
        conn.commit()
        return cur.rowcount > 0


def get_entries_in_range(start: date, end: date) -> List[Dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM entries WHERE entry_date BETWEEN ? AND ? ORDER BY entry_date DESC",
            (start.isoformat(), end.isoformat()),
        ).fetchall()
        return [dict(r) for r in rows]


# ==================== Audio files ====================

def add_audio_file(
    entry_id: int, filename: str, file_path: str,
    format: str = None, source: str = "recorded", label: str = None,
) -> int:
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO audio_files (entry_id, filename, file_path, format, source, label) VALUES (?, ?, ?, ?, ?, ?)",
            (entry_id, filename, file_path, format, source, label),
        )
        conn.commit()
        return cur.lastrowid


def get_audio_files(entry_id: int) -> List[Dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audio_files WHERE entry_id = ? ORDER BY created_at",
            (entry_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def update_audio_status(audio_id: int, status: str) -> None:
    with _conn() as conn:
        conn.execute("UPDATE audio_files SET status = ? WHERE id = ?", (status, audio_id))
        conn.commit()


def delete_audio_file(audio_id: int) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM audio_files WHERE id = ?", (audio_id,))
        conn.commit()


# ==================== Transcriptions ====================

def add_transcription(
    audio_id: int, text_content: str, text_with_timestamps: str = None,
    model_used: str = None, language: str = "pl", processing_time_sec: float = None,
) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT OR REPLACE INTO transcriptions
               (audio_id, text_content, text_with_timestamps, model_used, language, processing_time_sec)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (audio_id, text_content, text_with_timestamps, model_used, language, processing_time_sec),
        )
        conn.execute("UPDATE audio_files SET status = 'transcribed' WHERE id = ?", (audio_id,))
        conn.commit()
        return cur.lastrowid


def get_transcription(audio_id: int) -> Optional[Dict]:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM transcriptions WHERE audio_id = ?", (audio_id,)
        ).fetchone()
        return dict(row) if row else None


def update_transcription(transcription_id: int, text_content: str) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE transcriptions SET text_content = ?, is_edited = 1 WHERE id = ?",
            (text_content, transcription_id),
        )
        conn.commit()


# ==================== Prompts ====================

def get_prompts(active_only: bool = True) -> List[Dict]:
    with _conn() as conn:
        query = "SELECT * FROM prompts"
        if active_only:
            query += " WHERE is_active = 1"
        query += " ORDER BY name"
        return [dict(r) for r in conn.execute(query).fetchall()]


def get_prompt(prompt_id: int) -> Optional[Dict]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM prompts WHERE id = ?", (prompt_id,)).fetchone()
        return dict(row) if row else None


def add_prompt(name: str, content: str) -> int:
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO prompts (name, content) VALUES (?, ?)", (name, content)
        )
        conn.commit()
        return cur.lastrowid


def update_prompt(prompt_id: int, name: str = None, content: str = None) -> None:
    with _conn() as conn:
        if name is not None:
            conn.execute("UPDATE prompts SET name = ? WHERE id = ?", (name, prompt_id))
        if content is not None:
            conn.execute("UPDATE prompts SET content = ? WHERE id = ?", (content, prompt_id))
        conn.commit()


def delete_prompt(prompt_id: int) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM prompts WHERE id = ?", (prompt_id,))
        conn.commit()


def increment_prompt_usage(prompt_id: int) -> None:
    with _conn() as conn:
        conn.execute("UPDATE prompts SET usage_count = usage_count + 1 WHERE id = ?", (prompt_id,))
        conn.commit()


# ==================== LLM outputs ====================

def add_llm_output(
    entry_id: int, prompt_id: int, output_content: str,
    model_name: str = None, endpoint_url: str = None,
    audio_id: int = None, transcription_id: int = None,
    tokens_input: int = None, tokens_output: int = None,
    processing_time_sec: float = None,
) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO llm_outputs
               (entry_id, audio_id, transcription_id, prompt_id, output_content,
                model_name, endpoint_url, tokens_input, tokens_output, processing_time_sec)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (entry_id, audio_id, transcription_id, prompt_id, output_content,
             model_name, endpoint_url, tokens_input, tokens_output, processing_time_sec),
        )
        conn.commit()
        return cur.lastrowid


def get_llm_outputs(entry_id: int) -> List[Dict]:
    with _conn() as conn:
        rows = conn.execute(
            """SELECT o.*, p.name as prompt_name
               FROM llm_outputs o
               LEFT JOIN prompts p ON o.prompt_id = p.id
               WHERE o.entry_id = ?
               ORDER BY o.created_at DESC""",
            (entry_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_llm_output(output_id: int) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM llm_outputs WHERE id = ?", (output_id,))
        conn.commit()
