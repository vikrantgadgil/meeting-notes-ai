"""
Test Gemini chunk classification.

Reads one chunk from the chunks table, sends it to Gemini,
and asks it to classify the chunk into:
  - project_tags
  - domain_tags
  - people_tags
  - topic_tags
  - classification_confidence

Prints the chunk id, first 300 chars of chunk, and returned JSON.
Does NOT update the database.
"""

import json
import os
import re
import sys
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


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("CHUNK CLASSIFICATION TEST")
    print("=" * 60)

    # Connect to database
    try:
        conn = psycopg.connect(database_url)
        print("Connected to database.")
    except Exception as e:
        print(f"ERROR: Could not connect to database: {e}")
        sys.exit(1)

    # Read one chunk from the chunks table
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    c.id,
                    c.chunk_text,
                    d.filename,
                    d.meeting_date
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.id ASC
                LIMIT 1
            """)
            row = cur.fetchone()

            if not row:
                print("No chunks found in the database.")
                return

            chunk_id, chunk_text, filename, meeting_date = row
    finally:
        conn.close()

    print(f"\nChunk ID:       {chunk_id}")
    print(f"Filename:       {filename}")
    print(f"Meeting Date:   {meeting_date or 'N/A'}")
    print(f"\n--- First 300 chars of chunk ---")
    print(chunk_text[:300])
    print("--- End of chunk preview ---\n")

    # Send to Gemini for classification
    print("Sending to Gemini for classification...")
    try:
        client = genai.Client(api_key=api_key)

        user_prompt = f"Classify the following meeting note chunk:\n\n{chunk_text}"

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                {"role": "user", "parts": [{"text": CLASSIFICATION_SYSTEM_PROMPT + "\n\n" + user_prompt}]}
            ],
        )

        raw_text = response.text.strip()
        print(f"\n--- Raw Gemini response ---")
        print(raw_text)
        print("--- End raw response ---\n")

        # Try to parse as JSON
        # Strip any markdown fences if present
        parsed = raw_text
        if raw_text.startswith("```"):
            # Remove markdown code fences
            lines = raw_text.splitlines()
            cleaned_lines = []
            in_fence = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_fence = not in_fence
                    continue
                if not in_fence:
                    cleaned_lines.append(line)
            parsed = "\n".join(cleaned_lines).strip()

        classification = json.loads(parsed)

        print("=" * 60)
        print("CLASSIFICATION RESULT (parsed JSON)")
        print("=" * 60)
        print(json.dumps(classification, indent=2))
        print("=" * 60)

        # Validate structure
        required_keys = ["project_tags", "domain_tags", "people_tags", "topic_tags", "classification_confidence"]
        missing = [k for k in required_keys if k not in classification]
        if missing:
            print(f"\nWARNING: Missing keys in response: {missing}")
        else:
            print(f"\nAll required keys present ✓")
            print(f"  project_tags:           {classification['project_tags']}")
            print(f"  domain_tags:            {classification['domain_tags']}")
            print(f"  people_tags:            {classification['people_tags']}")
            print(f"  topic_tags:             {classification['topic_tags']}")
            print(f"  classification_confidence: {classification['classification_confidence']}")

    except json.JSONDecodeError as e:
        print(f"\nERROR: Could not parse Gemini response as JSON: {e}")
        print(f"Raw response was:\n{raw_text}")
    except Exception as e:
        print(f"\nERROR: Gemini API call failed: {e}")

    print("\nDone. Database was NOT modified.")


if __name__ == "__main__":
    main()
