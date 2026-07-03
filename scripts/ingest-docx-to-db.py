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

import json
import os
import re
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from docx import Document
from google import genai
import psycopg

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

# ── Known projects and domains ───────────────────────────────────────────────
KNOWN_PROJECTS = [
    "WSTP",
    "CCaaS",
    "SPL",
    "PMO Transformation",
    "AI Pay Rules",
    "General",
]

KNOWN_DOMAINS = [
    "Workforce / Timekeeping",
    "Contact Center",
    "Program Recovery",
    "PMO / Governance",
    "Vendor Management",
    "Testing",
    "AI / Automation",
    "Leadership / Stakeholder Management",
    "Business Case / Financials",
]

# ── Classification prompt ────────────────────────────────────────────────────
CLASSIFICATION_SYSTEM_PROMPT = f"""You are a meeting-note classifier. Your job is to analyze a chunk of meeting notes and classify it.

Classify the chunk into the following categories:

1. **project_tags** — Which project(s) does this chunk relate to? Choose from: {', '.join(KNOWN_PROJECTS)}. A chunk may relate to multiple projects. If none clearly match, use "General".

2. **domain_tags** — Which domain(s) does this chunk relate to? Choose from: {', '.join(KNOWN_DOMAINS)}. A chunk may relate to multiple domains.

3. **people_tags** — Names of people mentioned or referenced in this chunk. Extract full names where possible. If no people are mentioned, use an empty list.

4. **topic_tags** — Key topics or subjects discussed in this chunk. Generate 2-5 concise topic labels (e.g., "budget review", "timeline discussion", "risk assessment").

5. **classification_confidence** — A float between 0.0 and 1.0 indicating how confident you are in this classification. Use 0.9+ if the chunk clearly matches specific projects/domains. Use 0.5-0.8 if there are partial matches or ambiguity. Use 0.1-0.4 if the chunk is very generic or unclear.

Rules:
- Return **strict JSON only** — no markdown fences, no extra text, no code blocks.
- The JSON must have exactly these keys: project_tags, domain_tags, people_tags, topic_tags, classification_confidence.
- project_tags and domain_tags must be arrays of strings, each matching one of the known values above.
- people_tags must be an array of strings (can be empty).
- topic_tags must be an array of 2-5 strings.
- classification_confidence must be a float.
- If unclear, use low confidence."""

# ── Helper: extract date from filename ───────────────────────────────────────
def extract_date(filename: str) -> str | None:
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(\d{4})\s+(\d{2})\s+(\d{2})", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None

# ── Helper: chunk text into ~800 words with ~100-word overlap ────────────────
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
        if start >= len(words):
            break
    return chunks

# ── Helper: generate embedding via Gemini ────────────────────────────────────
def generate_embedding(client: genai.Client, text: str) -> list[float]:
    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
    )
    return response.embeddings[0].values

# ── Helper: extract JSON from text that may have markdown fences ─────────────
def extract_json(text: str) -> str | None:
    """
    Extract a JSON substring from text that may be wrapped in markdown fences.

    Strips ```json, ```, and other fence variants, then finds the first '{'
    and last '}' and returns only that substring.
    Returns None if no JSON-like content found.
    """
    if not text:
        return None

    # Strip markdown code fences — handle any leading whitespace
    lines = text.splitlines()
    cleaned_lines = []
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            # Only keep lines that are inside a code fence
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines).strip()

    # If no fences were found, use the original text
    if not text:
        text = "\n".join(lines).strip()

    # Find the first '{' and last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    return text[start:end + 1]

# ── Helper: classify a single chunk via Gemini ───────────────────────────────
def classify_chunk(client: genai.Client, chunk_text: str, model: str) -> tuple[dict | None, str | None]:
    """
    Send chunk_text to Gemini and return (classification_dict, raw_text).

    On any failure (empty response, parse error, validation error),
    returns (None, raw_text). Never raises an exception.
    """
    user_prompt = f"Classify the following meeting note chunk:\n\n{chunk_text}"

    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                {"role": "user", "parts": [{"text": CLASSIFICATION_SYSTEM_PROMPT + "\n\n" + user_prompt}]}
            ],
        )
    except Exception as e:
        print(f"  ERROR: Gemini API call failed: {e}")
        return None, None

    raw_text = response.text.strip()

    if not raw_text:
        print("  ERROR: EMPTY RESPONSE from Gemini")
        return None, raw_text

    # Extract JSON from potentially fenced text
    json_str = extract_json(raw_text)
    if json_str is None:
        print(f"  ERROR: No JSON object found in response (first 200 chars: {raw_text[:200]})")
        return None, raw_text

    # Parse JSON
    try:
        classification = json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"  ERROR: Could not parse Gemini response as JSON: {e}")
        print(f"  RAW RESPONSE (first 1000 chars): {raw_text[:1000]}")
        return None, raw_text

    # Validate required keys
    required_keys = ["project_tags", "domain_tags", "people_tags", "topic_tags", "classification_confidence"]
    missing = [k for k in required_keys if k not in classification]
    if missing:
        print(f"  ERROR: Missing keys in Gemini response: {missing}")
        print(f"  RAW RESPONSE (first 1000 chars): {raw_text[:1000]}")
        return None, raw_text

    return classification, raw_text

# ── Database setup ───────────────────────────────────────────────────────────
def ensure_tables(conn):
    """Create documents and chunks tables if they don't exist."""
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id BIGSERIAL PRIMARY KEY,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                meeting_date DATE,
                title TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id BIGSERIAL PRIMARY KEY,
                document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                chunk_text TEXT NOT NULL,
                embedding vector(3072),
                project_tags TEXT[] DEFAULT '{}',
                domain_tags TEXT[] DEFAULT '{}',
                people_tags TEXT[] DEFAULT '{}',
                topic_tags TEXT[] DEFAULT '{}',
                classification_confidence DOUBLE PRECISION DEFAULT 0.0,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
        """)
    conn.commit()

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

    try:
        ensure_tables(conn)
        print("Database tables ready.\n")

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

            # Insert document
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO documents (filename, file_path, meeting_date, title, raw_text)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (filepath.name, file_path_str, date_str, title, text),
                    )
                    doc_id = cur.fetchone()[0]
                conn.commit()
                print(f"  Inserted document (id={doc_id})")
            except Exception as e:
                errors += 1
                print(f"  ERROR inserting document: {e}")
                continue

            # Chunk text
            chunks = chunk_text(text)
            print(f"  Chunks: {len(chunks)}")

            # Generate embedding and classify each chunk
            chunk_errors = 0
            for ci, chunk in enumerate(chunks):
                # Generate embedding
                try:
                    embedding = generate_embedding(client, chunk)
                except Exception as e:
                    chunk_errors += 1
                    print(f"  ERROR generating embedding for chunk {ci}: {e}")
                    continue

                # Classify chunk via Gemini
                classification, raw_text = classify_chunk(client, chunk, classifier_model)

                if classification is None:
                    # classify_chunk already printed the error details; fall back to
                    # default tags so the chunk is still embedded and searchable.
                    print(f"  WARNING: chunk {ci} — classification failed, inserting with default tags")
                    classification = {
                        "project_tags": ["General"],
                        "domain_tags": [],
                        "people_tags": [],
                        "topic_tags": ["unclassified"],
                        "classification_confidence": 0.0,
                    }

                # Insert chunk with tags
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO chunks
                                (document_id, chunk_index, chunk_text, embedding,
                                 project_tags, domain_tags, people_tags, topic_tags,
                                 classification_confidence)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                doc_id,
                                ci,
                                chunk,
                                embedding,
                                classification["project_tags"],
                                classification["domain_tags"],
                                classification["people_tags"],
                                classification["topic_tags"],
                                classification["classification_confidence"],
                            ),
                        )
                    conn.commit()
                except Exception as e:
                    chunk_errors += 1
                    print(f"  ERROR inserting chunk {ci}: {e}")
                    continue

                # Print progress
                word_count = len(chunk.split())
                print(f"  Chunk {ci}: {word_count} words, embedding length={len(embedding)}, "
                      f"project={classification['project_tags']}, "
                      f"domain={classification['domain_tags']}")

                # Small delay to avoid rate limiting on classification
                time.sleep(0.5)

            if chunk_errors:
                errors += chunk_errors
                print(f"  WARNING: {chunk_errors} chunk(s) had errors")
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
        try:
            log_conn = psycopg.connect(database_url)
            with log_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO embedding_runs
                        (run_at, folders_scanned, files_found, files_embedded,
                         files_skipped, files_failed, duration_seconds, error_details)
                    VALUES (NOW(), %s, %s, %s, %s, %s, %s, NULL)
                    """,
                    (
                        [str(folder_1), str(folder_2)],
                        total_found,
                        newly_ingested,
                        already_ingested,
                        errors,
                        round(time.time() - start_time, 2),
                    ),
                )
            log_conn.commit()
            log_conn.close()
            print("embedding_runs: run logged.")
        except Exception as _log_exc:
            print(f"WARNING: Could not log to embedding_runs: {_log_exc}")

if __name__ == "__main__":
    main()
