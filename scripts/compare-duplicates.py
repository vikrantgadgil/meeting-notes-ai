"""
compare-duplicates.py — READ-ONLY side-by-side comparison of the 8 local .docx
files flagged as (near-)duplicates vs. the existing Supabase `documents` rows.

Constraints (same as reconcile-notes.py):
  * Never writes to Supabase (SELECTs only).
  * Never modifies or moves any files.
  * Never calls Gemini or any embedding API.
  * Never imports embedding_core (which pulls in google.genai).

For each pair it:
  1. Extracts the local .docx full text using the exact logic from
     ingest-docx-to-db.py:
         doc = Document(filepath)
         text = "\\n".join(p.text for p in doc.paragraphs if p.text.strip())
  2. Fetches all chunks.chunk_text for the matching document_id(s), ordered by
     chunk_index, and concatenates them.
  3. Prints the local text then the DB text, plus created_at + universe name,
     plus a character-level difflib.SequenceMatcher similarity ratio.

Writes a readable report to <repo root>/compare-duplicates-report.txt and also
prints it to stdout.
"""

from __future__ import annotations

import difflib
import os
import re
import sys
from pathlib import Path

import psycopg
from docx import Document
from dotenv import load_dotenv

# ── .env loading (mirrors ingest-docx-to-db.py) ──────────────────────────────
dotenv_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=dotenv_path, override=True)


def _read_env_raw(key: str) -> str | None:
    """Read a raw value from .env, bypassing dotenv escape-sequence issues."""
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(key) or line.startswith(f"export {key}"):
                    m = re.match(rf"(?:export\s+)?{re.escape(key)}\s*=\s*(.*)", line)
                    if m:
                        return m.group(1).strip().strip("\"'")
    except Exception:
        pass
    return None


def _get_env(key: str) -> str | None:
    """Get env value, preferring raw .env read to avoid escape-sequence issues."""
    raw = _read_env_raw(key)
    if raw:
        return raw
    val = os.getenv(key)
    return val.strip("\"'") if val else None


# ── The 8 flagged pairs: (local filename, [document_ids]) ────────────────────
COMPARISONS: list[tuple[str, list[int]]] = [
    ("2026_08_10 AI Pilot Closeout And Modernization Strategy.docx", [596]),
    ("2026_08_10 IT Carve Out Strategy Planning.docx", [597]),
    ("2026_08_11 UGI Divestiture Project Planning.docx", [598]),
    ("2026_08_12 IT Carve-out and TSA Strategy.docx", [599]),
    ("2026_08_12 ODD Knowledge Transfer and Assumptions.docx", [601, 603]),
    ("2026_08_12 UGI Meeting Preparation And Deliverables.docx", [600]),
    ("2026_08_14 ERP System Day One TSA Planning.docx", [595, 602]),
    ("2026_08_11 WSTP Program Status Update.docx", [568]),
]


def extract_docx_text(filepath: Path) -> str:
    """Extract full text from a .docx — same logic as ingest-docx-to-db.py."""
    doc = Document(filepath)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def build_name_index(folder_1: Path, folder_2: Path) -> dict[str, Path]:
    """Index every .docx in both scan folders by filename (first match wins)."""
    index: dict[str, Path] = {}
    paths: list[Path] = []
    if folder_1.exists():
        paths += sorted(folder_1.rglob("*.docx"))
    if folder_2.exists():
        paths += sorted(folder_2.rglob("*.docx"))
    for fp in paths:
        index.setdefault(fp.name, fp)
    return index


def main() -> None:
    notes_folder = _get_env("NOTES_FOLDER")
    database_url = _get_env("DATABASE_URL")
    if not notes_folder:
        print("ERROR: NOTES_FOLDER is not set in .env")
        sys.exit(1)
    if not database_url:
        print("ERROR: DATABASE_URL is not set in .env")
        sys.exit(1)

    folder_1 = Path(notes_folder)
    folder_2 = folder_1.parent / "02_NOTES"
    name_index = build_name_index(folder_1, folder_2)

    print("Connecting to database (read-only SELECTs only)...")
    conn = psycopg.connect(database_url)

    out_lines: list[str] = []
    bar = "=" * 78
    thin = "-" * 78

    def emit(s: str = "") -> None:
        out_lines.append(s)
        print(s)

    emit(bar)
    emit("COMPARE DUPLICATES REPORT  (read-only — no writes, no Gemini calls)")
    emit(bar)
    emit(f"NOTES_FOLDER : {folder_1}")
    emit(f"Folder 2     : {folder_2}")
    emit("Note: DB text is the concatenation of chunks.chunk_text ordered by")
    emit("chunk_index. Chunks are ~800 words with ~100-word overlap, so the DB")
    emit("text may contain repeated/overlapping passages and is not a byte-exact")
    emit("copy of the source document's raw_text.")
    emit()

    try:
        with conn.cursor() as cur:
            for i, (filename, doc_ids) in enumerate(COMPARISONS, 1):
                local_path = name_index.get(filename)
                local_text: str | None = None
                if local_path is None:
                    emit(f"!! FILE NOT FOUND in NOTES_FOLDER / 02_NOTES: {filename}")
                else:
                    try:
                        local_text = extract_docx_text(local_path)
                    except Exception as e:
                        emit(f"!! ERROR extracting local text from {local_path}: {e}")
                        local_text = None

                emit()
                emit(bar)
                emit(f"{i}) {filename}")
                emit(f"   vs documents.id={doc_ids}")
                emit(bar)
                if local_path is not None:
                    emit(f"Local file    : {local_path}")
                    emit(f"  text length : {len(local_text) if local_text is not None else 0} chars")
                else:
                    emit("Local file    : (not found)")

                if local_text is not None:
                    emit()
                    emit(thin)
                    emit("LOCAL .DOCX TEXT")
                    emit(thin)
                    emit(local_text)

                for doc_id in doc_ids:
                    cur.execute(
                        "SELECT d.id, d.title, d.filename, d.created_at, d.universe_id, u.name "
                        "FROM documents d LEFT JOIN universes u ON u.id = d.universe_id "
                        "WHERE d.id = %s",
                        (doc_id,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        emit(f"\n  !! documents.id={doc_id} NOT FOUND in database")
                        continue

                    doc_id_val, title, db_filename, created_at, universe_id, universe_name = row

                    cur.execute(
                        "SELECT chunk_text FROM chunks WHERE document_id = %s ORDER BY chunk_index ASC",
                        (doc_id,),
                    )
                    chunks = [r[0] for r in cur.fetchall()]
                    db_text = "\n".join(chunks)

                    ratio = None
                    if local_text is not None:
                        ratio = difflib.SequenceMatcher(None, local_text, db_text).ratio()

                    emit()
                    emit(f"  --- documents.id={doc_id_val} ---")
                    emit(f"  title        = \"{title}\"")
                    emit(f"  filename     = \"{db_filename}\"")
                    emit(f"  created_at   = {created_at}")
                    emit(f"  universe     = {universe_name} (id={universe_id})")
                    emit(f"  chunk count  = {len(chunks)}")
                    emit(f"  DB text len  = {len(db_text)} chars")
                    if ratio is not None:
                        emit(f"  similarity   = {ratio:.4f} (difflib.SequenceMatcher, character-level)")
                    else:
                        emit("  similarity   = n/a (local text unavailable)")

                    emit()
                    emit(thin)
                    emit(f"DB TEXT (chunks concatenated, documents.id={doc_id_val})")
                    emit(thin)
                    emit(db_text if db_text else "(no chunks)")

        report_path = Path(__file__).resolve().parents[1] / "compare-duplicates-report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines) + "\n")
        print()
        print(f"Wrote report to: {report_path}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
