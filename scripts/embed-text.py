"""
Embed pasted text into Supabase via the shared embedding_core pipeline.

Text in, Supabase write, JSON result out — never writes to NOTES_FOLDER,
02_NOTES, or any other file on disk.

Usage:
    echo "meeting notes..." | python embed-text.py --metadata '{
        "title": "2026-08-07 Standup",
        "date": "2026-08-07",
        "participants": ["Vikrant", "Ross"],
        "meeting_type": "standup",
        "universe_id": "..."
    }'

Prints a single JSON object to stdout:
    {"success": true, "document_id": 1, "chunk_count": 3,
     "chunks_inserted": 3, "chunk_errors": 0, "embedding_run_id": 7}
or on failure:
    {"success": false, "error": "..."}
"""

import argparse
import json
import sys
import time
from pathlib import Path

from google import genai
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embedding_core as core

dotenv_path = Path(__file__).resolve().parents[1] / ".env"


def _fail(message: str) -> None:
    print(json.dumps({"success": False, "error": message}))
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Embed pasted text into Supabase.")
    parser.add_argument(
        "--metadata",
        required=True,
        help="JSON object: title, date, participants, meeting_type, universe_id "
             "(title and universe_id are required)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    start_time = time.time()

    try:
        metadata = json.loads(args.metadata)
    except json.JSONDecodeError as e:
        _fail(f"Invalid --metadata JSON: {e}")
        return

    universe_id = metadata.get("universe_id")
    title = metadata.get("title")
    if not universe_id:
        _fail("metadata.universe_id is required")
        return
    if not title:
        _fail("metadata.title is required")
        return

    text = sys.stdin.read()
    if not text.strip():
        _fail("No text received on stdin")
        return

    api_key = core.get_env(dotenv_path, "GEMINI_API_KEY")
    if not api_key:
        _fail("GEMINI_API_KEY is not set in .env")
        return

    database_url = core.get_env(dotenv_path, "DATABASE_URL")
    if not database_url:
        _fail("DATABASE_URL is not set in .env")
        return

    classifier_model = core.get_env(dotenv_path, "GEMINI_CLASSIFIER_MODEL") or core.DEFAULT_CLASSIFIER_MODEL

    try:
        conn = psycopg.connect(database_url)
    except Exception as e:
        _fail(f"Could not connect to database: {e}")
        return

    client = genai.Client(api_key=api_key)

    try:
        core.ensure_tables(conn)

        result = core.embed_and_store_text(
            conn,
            client,
            text=text,
            title=title,
            universe_id=universe_id,
            meeting_date=metadata.get("date"),
            participants=metadata.get("participants"),
            meeting_type=metadata.get("meeting_type"),
            classifier_model=classifier_model,
        )

        duration = round(time.time() - start_time, 2)
        run_id = core.log_embedding_run(
            conn,
            universe_id=universe_id,
            folders_scanned=[],
            files_found=1,
            files_embedded=1 if result["chunk_errors"] == 0 else 0,
            files_skipped=0,
            files_failed=1 if result["chunk_errors"] > 0 else 0,
            duration_seconds=duration,
            error_details={"chunk_errors": result["chunk_errors"]} if result["chunk_errors"] else None,
        )

        print(json.dumps({
            "success": result["chunk_errors"] == 0,
            "document_id": result["document_id"],
            "chunk_count": result["chunk_count"],
            "chunks_inserted": result["chunks_inserted"],
            "chunk_errors": result["chunk_errors"],
            "embedding_run_id": run_id,
        }))
    except Exception as e:
        duration = round(time.time() - start_time, 2)
        try:
            core.log_embedding_run(
                conn,
                universe_id=universe_id,
                folders_scanned=[],
                files_found=1,
                files_embedded=0,
                files_skipped=0,
                files_failed=1,
                duration_seconds=duration,
                error_details={"error": str(e)},
            )
        except Exception:
            pass
        print(json.dumps({"success": False, "error": str(e)}))
        sys.exit(1)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
