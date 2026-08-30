"""
Shared embedding core: chunking, Gemini classification/tagging, Gemini
Embedding-2 vectorization, and Supabase writes to documents/chunks/embedding_runs.

Used by both ingest-docx-to-db.py (bulk .docx ingestion) and embed-text.py
(single pasted-text embedding). Every write here is scoped to a universe_id
supplied by the caller — this module never hardcodes a universe.
"""

import json
import re
import sys
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from google import genai
from psycopg.types.json import Json

def sanitize_text(text: str) -> str:
    """
    Normalize Word/rich-text typographic characters to plain ASCII
    equivalents, and strip any remaining characters that can't survive
    a UTF-8 encode (e.g. lone surrogates from mangled clipboard copies).
    Must run before any encode/DB-write/embedding call.
    """
    replacements = {
        '\u2018': "'", '\u2019': "'",      # curly single quotes
        '\u201c': '"', '\u201d': '"',      # curly double quotes
        '\u2013': '-', '\u2014': '-',      # en dash, em dash
        '\u2022': '-',                     # bullet
        '\u00a0': ' ',                     # non-breaking space
        '\u2026': '...',                   # ellipsis
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    # Belt-and-suspenders: drop anything that still can't round-trip
    # through UTF-8 (catches lone surrogates and other garbage).
    text = text.encode('utf-8', errors='ignore').decode('utf-8')

    return text

# ── env helpers ───────────────────────────────────────────────────────────────
def read_env_raw(dotenv_path: Path, key: str) -> str | None:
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

def get_env(dotenv_path: Path, key: str) -> str | None:
    """Get env value, preferring raw .env read to avoid escape-sequence issues."""
    import os
    raw = read_env_raw(dotenv_path, key)
    if raw:
        return raw
    val = os.getenv(key)
    return val.strip("\"'") if val else None

# ── logging (stderr, so stdout stays clean for JSON-emitting callers) ─────────
def _log(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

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

DEFAULT_CLASSIFIER_MODEL = "gemini-2.5-flash-lite"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

# ── Helper: chunk text into ~800 words with ~100-word overlap ────────────────
def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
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

    lines = text.splitlines()
    cleaned_lines = []
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            cleaned_lines.append(line)
    cleaned_text = "\n".join(cleaned_lines).strip()

    if not cleaned_text:
        cleaned_text = "\n".join(lines).strip()

    start = cleaned_text.find("{")
    end = cleaned_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    return cleaned_text[start:end + 1]

# ── Helper: classify a single chunk via Gemini ───────────────────────────────
def classify_chunk(
    client: genai.Client,
    chunk_text: str,
    model: str,
    extra_context: str | None = None,
) -> tuple[dict | None, str | None]:
    """
    Send chunk_text to Gemini and return (classification_dict, raw_text).

    `extra_context` (e.g. meeting type) is prepended to the prompt to help
    classification; it is never stored verbatim.

    On any failure (empty response, parse error, validation error),
    returns (None, raw_text). Never raises an exception.
    """
    context_prefix = f"{extra_context}\n\n" if extra_context else ""
    user_prompt = f"{context_prefix}Classify the following meeting note chunk:\n\n{chunk_text}"

    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                {"role": "user", "parts": [{"text": CLASSIFICATION_SYSTEM_PROMPT + "\n\n" + user_prompt}]}
            ],
        )
    except Exception as e:
        _log(f"  ERROR: Gemini API call failed: {e}")
        return None, None

    raw_text = response.text.strip()

    if not raw_text:
        _log("  ERROR: EMPTY RESPONSE from Gemini")
        return None, raw_text

    json_str = extract_json(raw_text)
    if json_str is None:
        _log(f"  ERROR: No JSON object found in response (first 200 chars: {raw_text[:200]})")
        return None, raw_text

    try:
        classification = json.loads(json_str)
    except json.JSONDecodeError as e:
        _log(f"  ERROR: Could not parse Gemini response as JSON: {e}")
        _log(f"  RAW RESPONSE (first 1000 chars): {raw_text[:1000]}")
        return None, raw_text

    required_keys = ["project_tags", "domain_tags", "people_tags", "topic_tags", "classification_confidence"]
    missing = [k for k in required_keys if k not in classification]
    if missing:
        _log(f"  ERROR: Missing keys in Gemini response: {missing}")
        _log(f"  RAW RESPONSE (first 1000 chars): {raw_text[:1000]}")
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

# ── Universe lookup ───────────────────────────────────────────────────────────
def get_universe_id_by_name(conn, name: str) -> str:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM universes WHERE name = %s", (name,))
        row = cur.fetchone()
    if row is None:
        raise ValueError(f"Universe '{name}' not found in universes table")
    return str(row[0])

# ── embedding_runs logging ───────────────────────────────────────────────────
def log_embedding_run(
    conn,
    *,
    universe_id: str,
    folders_scanned: list[str],
    files_found: int,
    files_embedded: int,
    files_skipped: int,
    files_failed: int,
    duration_seconds: float,
    error_details: dict | None = None,
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO embedding_runs
                (run_at, folders_scanned, files_found, files_embedded,
                 files_skipped, files_failed, duration_seconds, error_details, universe_id)
            VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                folders_scanned,
                files_found,
                files_embedded,
                files_skipped,
                files_failed,
                duration_seconds,
                Json(error_details) if error_details is not None else None,
                universe_id,
            ),
        )
        run_id = cur.fetchone()[0]
    conn.commit()
    return run_id

# ── Core: embed + classify + store a single document's text ──────────────────
def embed_and_store_text(
    conn,
    client: genai.Client,
    *,
    text: str,
    title: str,
    universe_id: str,
    meeting_date: str | None = None,
    filename: str | None = None,
    file_path: str | None = None,
    participants: list[str] | None = None,
    meeting_type: str | None = None,
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """
    Insert one `documents` row and one `chunks` row per chunk for `text`,
    all tagged with `universe_id`. Does not touch embedding_runs — call
    log_embedding_run() separately to record the run.

    `participants` are unioned into each chunk's people_tags (documents has
    no participants column). `meeting_type` is passed to the classifier as
    context but is not persisted verbatim (documents has no meeting_type
    column either).

    Raises on failure to insert the `documents` row. Per-chunk embedding/
    classification/insert failures are caught and counted in the returned
    `chunk_errors`, matching the original ingest script's behavior.
    """
    text = sanitize_text(text)

    if not text.strip():
        raise ValueError("text is empty")

    resolved_filename = filename or title
    resolved_file_path = file_path or f"pasted://{uuid.uuid4()}"

    context_lines = []
    if meeting_type:
        context_lines.append(f"Meeting type: {meeting_type}")
    if participants:
        context_lines.append(f"Participants: {', '.join(participants)}")
    extra_context = "\n".join(context_lines) if context_lines else None

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (filename, file_path, meeting_date, title, raw_text, universe_id)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (resolved_filename, resolved_file_path, meeting_date, title, text, universe_id),
        )
        doc_id = cur.fetchone()[0]
    conn.commit()
    _log(f"  Inserted document (id={doc_id})")

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
    _log(f"  Chunks: {len(chunks)}")

    chunk_errors = 0
    chunks_inserted = 0
    for ci, chunk in enumerate(chunks):
        try:
            embedding = generate_embedding(client, chunk)
        except Exception as e:
            chunk_errors += 1
            _log(f"  ERROR generating embedding for chunk {ci}: {e}")
            continue

        classification, _raw_text = classify_chunk(client, chunk, classifier_model, extra_context=extra_context)

        if classification is None:
            _log(f"  WARNING: chunk {ci} — classification failed, inserting with default tags")
            classification = {
                "project_tags": ["General"],
                "domain_tags": [],
                "people_tags": [],
                "topic_tags": ["unclassified"],
                "classification_confidence": 0.0,
            }

        people_tags = list(classification["people_tags"] or [])
        if participants:
            people_tags = sorted(set(people_tags) | set(participants))

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chunks
                        (document_id, chunk_index, chunk_text, embedding,
                         project_tags, domain_tags, people_tags, topic_tags,
                         classification_confidence, universe_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc_id,
                        ci,
                        chunk,
                        embedding,
                        classification["project_tags"],
                        classification["domain_tags"],
                        people_tags,
                        classification["topic_tags"],
                        classification["classification_confidence"],
                        universe_id,
                    ),
                )
            conn.commit()
            chunks_inserted += 1
        except Exception as e:
            chunk_errors += 1
            _log(f"  ERROR inserting chunk {ci}: {e}")
            continue

        word_count = len(chunk.split())
        _log(f"  Chunk {ci}: {word_count} words, embedding length={len(embedding)}, "
             f"project={classification['project_tags']}, "
             f"domain={classification['domain_tags']}")

        time.sleep(0.5)

    return {
        "document_id": doc_id,
        "chunk_count": len(chunks),
        "chunks_inserted": chunks_inserted,
        "chunk_errors": chunk_errors,
    }
