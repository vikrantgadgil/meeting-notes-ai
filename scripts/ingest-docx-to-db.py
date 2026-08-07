"""
Ingest .docx files into Supabase Postgres database.

For each document:
1. Extract text from .docx
2. Create title from filename
3. Insert into documents table (skip if file_path already exists)
4. Split text into ~800-word chunks with ~100-word overlap
5. Generate Gemini embedding for each chunk
6. Classify each chunk using Gemini (project_tags, domain_tags, people_tags, topic_tags, classification_confidence)
7. Insert chunks into chunks table with embedding and tags

Safe to run repeatedly — skips documents whose file_path already exists.
"""

import os
import re
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from docx import Document
from google import genai
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_core as core

# ── Load .env from project root ──────────────────────────────────────────────
dotenv_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=dotenv_path, override=True)

# ── Read config from .env ────────────────────────────────────────────────────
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

api_key = _get_env("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env")

notes_folder = _get_env("NOTES_FOLDER")
if not notes_folder:
    raise ValueError("NOTES_FOLDER is not set in .env")

database_url = _get_env("DATABASE_URL")
if not database_url:
    raise ValueError("DATABASE_URL is not set in .env")

classifier_model = _get_env("GEMINI_CLASSIFIER_MODEL") or "gemini-2.5-flash-lite"

folder = Path(notes_folder)
if not folder.exists():
    raise FileNotFoundError(f"NOTES_FOLDER does not exist: {folder}")

# ── Helper: extract date from filename ───────────────────────────────────────
def extract_date(filename: str) -> str | None:
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(\d{4})\s+(\d{2})\s+(\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    start_time = time.time()

    print("=" * 60)
    print("DOCX INGESTION SCRIPT")
    print("=" * 60)
    print(f"Classifier model:  {classifier_model}")

    # ── Source folders ────────────────────────────────────────────────────────
    # Folder 1: Original notes folder (from NOTES_FOLDER env var)
    folder_1 = folder
    # Folder 2: 02_NOTES (sibling of the original folder's parent)
    folder_2 = folder_1.parent / "02_NOTES"

    print(f"\nScanning folder 1: {folder_1}")
    docx_files_1 = sorted(folder_1.rglob("*.docx"))
    print(f"  Found {len(docx_files_1)} .docx files")

    print(f"\nScanning folder 2: {folder_2}")
    if folder_2.exists():
        docx_files_2 = sorted(folder_2.rglob("*.docx"))
        print(f"  Found {len(docx_files_2)} .docx files")
    else:
        docx_files_2 = []
        print(f"  Folder does not exist — skipping.")

    # Combine and deduplicate by resolved file path
    seen_paths: set[str] = set()
    docx_files: list[Path] = []
    for fp in docx_files_1 + docx_files_2:
        resolved = str(fp.resolve())
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            docx_files.append(fp)

    total_found = len(docx_files)
    deduped = (len(docx_files_1) + len(docx_files_2)) - total_found
    if deduped:
        print(f"\nDeduplicated: {deduped} file(s) appeared in both folders.")
    print(f"\nTotal unique .docx files to process: {total_found}")

    if not docx_files:
        print("No .docx files to process.")
        return

    # Connect to database
    try:
        conn = psycopg.connect(database_url)
        print("Connected to database.")
    except Exception as e:
        print(f"ERROR: Could not connect to database: {e}")
        sys.exit(1)

    # Track counters
    already_ingested = 0
    newly_ingested = 0
    errors = 0
    notesops_universe_id: str | None = None

    try:
        core.ensure_tables(conn)
        print("Database tables ready.\n")

        # Resolve the NotesOps universe id — every row this script writes is
        # scoped to it, since this script only ever ingests into NotesOps.
        notesops_universe_id = core.get_universe_id_by_name(conn, "NotesOps")
        print(f"Universe: NotesOps ({notesops_universe_id})\n")

        # Initialize Gemini client
        client = genai.Client(api_key=api_key)

        for idx, filepath in enumerate(docx_files, 1):
            print(f"[{idx}/{total_found}] Processing: {filepath.name}")

            # Check if file_path already exists in documents
            file_path_str = str(filepath.resolve())
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM documents WHERE file_path = %s",
                    (file_path_str,),
                )
                existing = cur.fetchone()
                if existing:
                    already_ingested += 1
                    print(f"  SKIPPED already ingested (id={existing[0]})")
                    continue

            # Extract text
            try:
                doc = Document(filepath)
                text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except Exception as e:
                errors += 1
                print(f"  ERROR: Could not read document: {e}")
                continue

            if not text.strip():
                errors += 1
                print(f"  ERROR: Document is empty.")
                continue

            char_count = len(text)
            print(f"  Characters: {char_count}")

            # Create title from filename (without extension)
            title = filepath.stem

            # Extract date
            date_str = extract_date(filepath.stem)

            # Embed, classify, and store via the shared pipeline
            try:
                result = core.embed_and_store_text(
                    conn,
                    client,
                    text=text,
                    title=title,
                    universe_id=notesops_universe_id,
                    meeting_date=date_str,
                    filename=filepath.name,
                    file_path=file_path_str,
                    classifier_model=classifier_model,
                )
            except Exception as e:
                errors += 1
                print(f"  ERROR inserting document: {e}")
                continue

            if result["chunk_errors"]:
                errors += result["chunk_errors"]
                print(f"  WARNING: {result['chunk_errors']} chunk(s) had errors")
            else:
                newly_ingested += 1

            print(f"  Done.\n")

        # ── Summary ──────────────────────────────────────────────────────────
        print("=" * 60)
        print("INGESTION SUMMARY")
        print("=" * 60)
        print(f"  Total .docx files found:  {total_found}")
        print(f"  Already ingested (skipped): {already_ingested}")
        print(f"  Newly ingested:             {newly_ingested}")
        print(f"  Errors:                     {errors}")
        print("=" * 60)

    finally:
        conn.close()
        if notesops_universe_id is None:
            print("WARNING: Could not log to embedding_runs: NotesOps universe id was not resolved.")
        else:
            try:
                log_conn = psycopg.connect(database_url)
                try:
                    core.log_embedding_run(
                        log_conn,
                        universe_id=notesops_universe_id,
                        folders_scanned=[str(folder_1), str(folder_2)],
                        files_found=total_found,
                        files_embedded=newly_ingested,
                        files_skipped=already_ingested,
                        files_failed=errors,
                        duration_seconds=round(time.time() - start_time, 2),
                    )
                    print("embedding_runs: run logged.")
                finally:
                    log_conn.close()
            except Exception as _log_exc:
                print(f"WARNING: Could not log to embedding_runs: {_log_exc}")

if __name__ == "__main__":
    main()
