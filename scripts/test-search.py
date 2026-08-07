"""
Test semantic search against the chunks table with Gemini answer generation.

Takes a hardcoded question, generates a Gemini embedding,
retrieves the top 5 most similar chunks using cosine distance,
then calls Gemini chat to answer the question using only those chunks.
"""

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

# ── Hardcoded question ───────────────────────────────────────────────────────
QUESTION = "What was discussed about PMO transformation?"

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("SEMANTIC SEARCH + ANSWER TEST")
    print("=" * 60)
    print(f"\nQuestion: {QUESTION}\n")

    # Generate embedding for the question
    print("Generating question embedding...")
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.embed_content(
            model="gemini-embedding-2",
            contents=QUESTION,
        )
        question_embedding = response.embeddings[0].values
        print(f"Embedding vector length: {len(question_embedding)}\n")
    except Exception as e:
        print(f"ERROR generating embedding: {e}")
        sys.exit(1)

    # Connect to database and search
    try:
        conn = psycopg.connect(database_url)
        print("Connected to database.\n")
    except Exception as e:
        print(f"ERROR: Could not connect to database: {e}")
        sys.exit(1)

    results = []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    c.id,
                    d.filename,
                    d.meeting_date,
                    c.chunk_index,
                    c.chunk_text,
                    c.embedding <=> %s::vector AS distance
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY distance ASC
                LIMIT 5
            """, (question_embedding,))

            results = cur.fetchall()

            if not results:
                print("No results found.")
                return

            print(f"Top {len(results)} results:\n")
            for rank, row in enumerate(results, 1):
                chunk_id, filename, meeting_date, chunk_index, chunk_text, distance = row
                print(f"--- Rank {rank} ---")
                print(f"  filename:      {filename}")
                print(f"  meeting_date:  {meeting_date or 'N/A'}")
                print(f"  distance:      {distance:.6f}")
                print(f"  chunk_text:    {chunk_text[:500]}")
                print()

    finally:
        conn.close()

    # ── Generate answer using Gemini chat ────────────────────────────────────
    print("=" * 60)
    print("GENERATING ANSWER FROM CHUNKS")
    print("=" * 60)

    # Build context from retrieved chunks
    context_parts = []
    for rank, row in enumerate(results, 1):
        chunk_id, filename, meeting_date, chunk_index, chunk_text, distance = row
        date_str = meeting_date.strftime("%Y-%m-%d") if meeting_date else "unknown date"
        context_parts.append(
            f"[Source {rank}] Filename: {filename}\n"
            f"Meeting Date: {date_str}\n"
            f"Content: {chunk_text}\n"
        )

    context = "\n---\n".join(context_parts)

    system_prompt = (
        "You are a helpful assistant that answers questions based strictly on the provided source documents. "
        "Do not invent facts beyond what is in the provided sources. "
        "If the sources are insufficient to fully answer the question, say so clearly.\n\n"
        "Structure your answer as follows:\n"
        "1. **Concise Answer** — A brief direct answer to the question.\n"
        "2. **Key Themes** — Bullet points of the main themes found in the sources.\n"
        "3. **Sources** — For each source used, cite the filename and meeting_date.\n"
        "4. **Limitations** — Note if evidence is limited or incomplete."
    )

    user_prompt = (
        f"Question: {QUESTION}\n\n"
        f"Here are the relevant source document excerpts:\n\n{context}\n\n"
        "Please answer the question using only the information above."
    )

    try:
        chat_client = genai.Client(api_key=api_key)
        chat_response = chat_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                {"role": "user", "parts": [{"text": system_prompt + "\n\n" + user_prompt}]}
            ],
        )
        print(f"\n{chat_response.text}\n")
    except Exception as e:
        print(f"ERROR generating answer: {e}")

    print("=" * 60)
    print("Search + answer complete.")
    print("=" * 60)

if __name__ == "__main__":
    main()
