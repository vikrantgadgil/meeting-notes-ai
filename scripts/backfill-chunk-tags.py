"""
Backfill tags for chunks that don't have project/domain/person/topic tags yet.

Process:
1. Select chunks where project_tags IS NULL
2. For each chunk, send chunk_text to Gemini for classification
3. Update the chunks row with returned tags
4. Limit to first 10 untagged chunks for initial test

Does NOT re-embed anything — only adds metadata tags.
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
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
    raw = _read_env_raw(key)
    if raw:
        return raw
    val = os.getenv(key)
    return val.strip("\"'") if val else None


api_key = _get_env("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env")

database_url = _get_env("DATABASE_URL")
if not database_url:
    raise ValueError("DATABASE_URL is not set in .env")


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
def classify_chunk(client: genai.Client, chunk_text: str) -> tuple[dict | None, str | None]:
    """
    Send chunk_text to Gemini and return (classification_dict, raw_text).

    On any failure (empty response, parse error, validation error),
    returns (None, raw_text). Never raises an exception.
    """
    user_prompt = f"Classify the following meeting note chunk:\n\n{chunk_text}"

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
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


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    BATCH_LIMIT = 50

    print("=" * 60)
    print("BACKFILL CHUNK TAGS")
    print("=" * 60)
    print(f"Processing up to {BATCH_LIMIT} untagged chunks...\n")

    # Connect to database
    try:
        conn = psycopg.connect(database_url)
        print("Connected to database.")
    except Exception as e:
        print(f"ERROR: Could not connect to database: {e}")
        sys.exit(1)

    # Initialize Gemini client
    try:
        client = genai.Client(api_key=api_key)
        print("Gemini client initialized.\n")
    except Exception as e:
        print(f"ERROR: Could not initialize Gemini client: {e}")
        conn.close()
        sys.exit(1)

    # Select untagged chunks
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT c.id, c.chunk_text
                FROM chunks c
                WHERE c.project_tags IS NULL
                ORDER BY c.id ASC
                LIMIT %s
            """, (BATCH_LIMIT,))
            chunks = cur.fetchall()
    except Exception as e:
        print(f"ERROR: Could not query chunks: {e}")
        conn.close()
        sys.exit(1)

    if not chunks:
        print("No untagged chunks found. All chunks already have tags.")
        conn.close()
        return

    total = len(chunks)
    print(f"Found {total} untagged chunk(s) to process.\n")

    success_count = 0
    error_count = 0

    for idx, (chunk_id, chunk_text) in enumerate(chunks, 1):
        print(f"[{idx}/{total}] Processing chunk {chunk_id}...")

        classification, raw_text = classify_chunk(client, chunk_text)

        if classification is None:
            error_count += 1
            # classify_chunk already printed the error details
            continue

        # Update the database
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE chunks
                    SET
                        project_tags = %s,
                        domain_tags = %s,
                        people_tags = %s,
                        topic_tags = %s,
                        classification_confidence = %s
                    WHERE id = %s
                """, (
                    classification["project_tags"],
                    classification["domain_tags"],
                    classification["people_tags"],
                    classification["topic_tags"],
                    classification["classification_confidence"],
                    chunk_id,
                ))
            conn.commit()
            success_count += 1
        except Exception as e:
            conn.rollback()
            error_count += 1
            print(f"  ERROR: Database update failed for chunk {chunk_id}: {e}")
            continue

        # Print progress
        print(f"  chunk_id:              {chunk_id}")
        print(f"  project_tags:          {classification['project_tags']}")
        print(f"  domain_tags:           {classification['domain_tags']}")
        print(f"  people_tags:           {classification['people_tags']}")
        print(f"  topic_tags:            {classification['topic_tags']}")
        print(f"  classification_confidence: {classification['classification_confidence']}")
        print()

        # Small delay to avoid rate limiting
        time.sleep(0.5)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("BACKFILL SUMMARY")
    print("=" * 60)
    print(f"  Total chunks processed: {total}")
    print(f"  Successfully tagged:    {success_count}")
    print(f"  Errors:                 {error_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
