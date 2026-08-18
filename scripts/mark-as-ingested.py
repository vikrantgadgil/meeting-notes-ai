"""
mark-as-ingested.py — ONE-TIME script. This one WRITES to Supabase.

For 7 local .docx files whose content already exists in the `documents` table
(via paste/upload under a different file_path), insert exactly one lightweight
"marker" row per file so that ingest-docx-to-db.py's dedup check
(`SELECT id FROM documents WHERE file_path = %s`) sees the file as already
ingested and skips it on future runs.

The marker rows carry ONLY metadata: filename, file_path (str(path.resolve()),
matching ingest-docx-to-db.py exactly), meeting_date, title, universe_id, and
empty raw_text. exclude_from_default_search is set TRUE and NO chunks are
created — the actual searchable content already lives under the original
duplicate row. No Gemini/embedding logic is imported or called.

Flow:
  1. Resolve each local file's absolute path via str(path.resolve()).
  2. Look up the candidate duplicate row(s) and pick the source to copy
     metadata from: prefer the AM-universe row (the most recently created
     paste/upload copy); otherwise the single / most-recent candidate.
  3. Print the full plan and PROMPT. Nothing is written until the user types
     "yes".
  4. On "yes", INSERT the marker rows and print the new ids.

Idempotent: before inserting, it checks whether file_path already exists and
skips any that do.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import psycopg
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


# ── The 7 target files -> candidate source document ids ─────────────────────
TARGETS: list[tuple[str, list[int], int | None]] = [
    ("2026_08_10 AI Pilot Closeout And Modernization Strategy.docx", [596], None),
    ("2026_08_10 IT Carve Out Strategy Planning.docx", [597], None),
    ("2026_08_11 UGI Divestiture Project Planning.docx", [598], None),
    ("2026_08_12 IT Carve-out and TSA Strategy.docx", [599], None),
    ("2026_08_12 ODD Knowledge Transfer and Assumptions.docx", [601, 603], 601),
    ("2026_08_12 UGI Meeting Preparation And Deliverables.docx", [600], None),
    ("2026_08_14 ERP System Day One TSA Planning.docx", [595, 602], None),
]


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


def clean_title(title: str) -> str:
    """Strip a trailing '.docx' suffix (artifact of paste/upload filenames)."""
    if title.lower().endswith(".docx"):
        return title[:-5]
    return title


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

    conn = psycopg.connect(database_url)

    plan: list[dict] = []

    try:
        with conn.cursor() as cur:
            for filename, candidate_ids, preferred_id in TARGETS:
                entry: dict = {"filename": filename}
                fp = name_index.get(filename)
                if fp is None:
                    entry["error"] = "FILE NOT FOUND in NOTES_FOLDER / 02_NOTES"
                    plan.append(entry)
                    continue

                file_path = str(fp.resolve())

                # Fetch candidate source rows.
                candidates: list[dict] = []
                for cid in candidate_ids:
                    cur.execute(
                        "SELECT d.id, d.title, d.meeting_date, d.universe_id, d.created_at, u.name "
                        "FROM documents d LEFT JOIN universes u ON u.id = d.universe_id "
                        "WHERE d.id = %s",
                        (cid,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        continue
                    candidates.append({
                        "id": row[0],
                        "title": row[1],
                        "meeting_date": row[2],
                        "universe_id": row[3],
                        "created_at": row[4],
                        "universe_name": row[5],
                    })

                if not candidates:
                    entry["error"] = f"no source rows found for ids {candidate_ids}"
                    plan.append(entry)
                    continue

                # Choose the source row to copy from. If an explicit preferred
                # id is given, use it; otherwise prefer the AM-universe row
                # (most recent paste), else the single/most-recent candidate.
                am = [c for c in candidates if c["universe_name"] == "AM"]
                if preferred_id is not None:
                    preferred = [c for c in candidates if c["id"] == preferred_id]
                    source = (
                        preferred[0]
                        if preferred
                        else max(am or candidates, key=lambda c: c["created_at"])
                    )
                else:
                    pool = am or candidates
                    source = max(pool, key=lambda c: c["created_at"])

                # Idempotency: check whether this file_path already exists.
                cur.execute("SELECT id FROM documents WHERE file_path = %s", (file_path,))
                existing = cur.fetchone()

                entry.update({
                    "file_path": file_path,
                    "title": clean_title(source["title"]),
                    "meeting_date": source["meeting_date"],
                    "universe_id": source["universe_id"],
                    "universe_name": source["universe_name"],
                    "source_id": source["id"],
                    "already_exists_id": existing[0] if existing else None,
                })
                plan.append(entry)

        # ── Print the plan (no writes yet) ───────────────────────────────────
        print("=" * 78)
        print("MARK-AS-INGESTED — PLAN (nothing written yet)")
        print("=" * 78)
        print("Each row: filename, file_path, meeting_date, title, universe_id.")
        print("raw_text is set to empty string; exclude_from_default_search=TRUE;")
        print("no chunks are created.")
        for i, p in enumerate(plan, 1):
            print(f"\n[{i}] file: {p['filename']}")
            if p.get("error"):
                print(f"    !! {p['error']}")
                continue
            print(f"    file_path    : {p['file_path']}")
            print(f"    title        : {p['title']}")
            print(f"    meeting_date : {p['meeting_date']}")
            print(f"    universe_id  : {p['universe_id']}  ({p['universe_name']})")
            print(f"    copied from  : documents.id={p['source_id']} ({p['universe_name']})")
            if p["already_exists_id"] is not None:
                print(f"    !! already ingested as documents.id={p['already_exists_id']} -> will SKIP")

        to_insert = [p for p in plan if not p.get("error") and p["already_exists_id"] is None]
        print(f"\n{len(to_insert)} row(s) would be inserted.")

        answer = input("\nType 'yes' to INSERT these rows now (anything else aborts): ")
        if answer.strip().lower() not in ("yes", "y"):
            print("Aborted — no rows were written.")
            return

        # ── Insert ───────────────────────────────────────────────────────────
        inserted: list[tuple[str, int]] = []
        with conn.cursor() as cur:
            for p in to_insert:
                cur.execute(
                    "INSERT INTO documents "
                    "(filename, file_path, meeting_date, title, raw_text, universe_id, exclude_from_default_search) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "RETURNING id",
                    (
                        p["filename"],
                        p["file_path"],
                        p["meeting_date"],
                        p["title"],
                        "",
                        p["universe_id"],
                        True,
                    ),
                )
                new_id = cur.fetchone()[0]
                inserted.append((p["filename"], new_id))
        conn.commit()

        print("\n" + "=" * 78)
        print("INSERTED (committed)")
        print("=" * 78)
        for fn, nid in inserted:
            print(f"  documents.id={nid}  <-  {fn}")
        print(f"\nTotal inserted: {len(inserted)}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

