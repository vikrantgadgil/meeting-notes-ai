"""
reconcile-notes.py — READ-ONLY reconciliation of local .docx files vs. the
Supabase `documents` table.

This script NEVER writes to Supabase, never modifies or moves any files, and
never calls Gemini or any embedding API. It only SELECTs from the database and
reads the local filesystem, then prints a report.

It mirrors the exact discovery + dedup logic from ingest-docx-to-db.py so the
"Already ingested" vs "Not yet ingested" split predicts what that script
(what the UI calls "Update Embeddings") would skip vs. embed fresh:

    file_path_str = str(filepath.resolve())
    SELECT id FROM documents WHERE file_path = %s   -- file_path_str

i.e. the match key is `documents.file_path` (the absolute, resolved local path
of the .docx file) — NOT filename and NOT title.
"""

from __future__ import annotations

import difflib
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


# ── Date-prefix normalization for duplicate-risk title matching ──────────────
# Covers the date formats used across this project: 2026_08_07, 2026-08-07,
# 2026 08 07, and compact 20260807, optionally followed by a time and/or
# trailing separator.
_DATE_PREFIX_RES = [
    re.compile(r"^\s*\d{4}\s*[-_ ]\s*\d{1,2}\s*[-_ ]\s*\d{1,2}(?:\s*[-_ ]\s*\d{1,2})?\s*[-_ ]*\s*"),
    re.compile(r"^\s*\d{8}\s*[-_ ]*\s*"),
]


def normalize_title(title: str) -> str:
    """Lowercase a title, strip a leading date prefix, collapse separators/whitespace."""
    t = (title or "").strip()
    for rx in _DATE_PREFIX_RES:
        t = rx.sub("", t)
    t = re.sub(r"[-_]+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip().lower()


def title_match(a: str, b: str):
    """Return (level, ratio) if titles match after normalization, else None."""
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb or len(na) < 3 or len(nb) < 3:
        return None
    if na == nb:
        return ("identical", 1.0)
    ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    if ratio >= 0.85:
        return ("similar", ratio)
    return None


def main() -> None:
    notes_folder = _get_env("NOTES_FOLDER")
    database_url = _get_env("DATABASE_URL")

    if not notes_folder:
        print("ERROR: NOTES_FOLDER is not set in .env")
        sys.exit(1)
    if not database_url:
        print("ERROR: DATABASE_URL is not set in .env")
        sys.exit(1)

    # ── 1. Discover local .docx files (same folders + dedup as the ingest script) ──
    # The ingest script scans TWO folders:
    #   folder_1 = NOTES_FOLDER
    #   folder_2 = NOTES_FOLDER.parent / "02_NOTES"
    folder_1 = Path(notes_folder)
    folder_2 = folder_1.parent / "02_NOTES"

    docx_files_1 = sorted(folder_1.rglob("*.docx")) if folder_1.exists() else []
    docx_files_2 = sorted(folder_2.rglob("*.docx")) if folder_2.exists() else []

    # Combine and deduplicate by resolved path (exactly like ingest-docx-to-db.py).
    seen_paths: set[str] = set()
    local_files: list[Path] = []
    for fp in docx_files_1 + docx_files_2:
        resolved = str(fp.resolve())
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            local_files.append(fp)

    local_file_paths: set[str] = {str(fp.resolve()) for fp in local_files}

    # ── 2. Read-only queries against Supabase ─────────────────────────────────
    print("Connecting to database (read-only SELECTs only)...")
    conn = psycopg.connect(database_url)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, filename, file_path, universe_id, created_at "
                "FROM documents ORDER BY id"
            )
            doc_rows = []
            for r in cur.fetchall():
                doc_rows.append({
                    "id": r[0],
                    "title": r[1],
                    "filename": r[2],
                    "file_path": r[3],
                    "universe_id": str(r[4]) if r[4] is not None else None,
                    "created_at": r[5],
                })

            cur.execute("SELECT id, name FROM universes ORDER BY name")
            universe_id_to_name = {str(r[0]): r[1] for r in cur.fetchall()}
    finally:
        conn.close()

    def uname(uid: str | None) -> str:
        if uid is None:
            return "(no universe)"
        return universe_id_to_name.get(uid, f"(unknown: {uid})")

    # ── 3. Classify each local .docx using the exact file_path dedup rule ────
    file_path_to_row = {d["file_path"]: d for d in doc_rows}

    already: list[tuple[Path, dict]] = []
    not_yet: list[Path] = []
    for fp in local_files:
        path_str = str(fp.resolve())
        match = file_path_to_row.get(path_str)
        if match is not None:
            already.append((fp, match))
        else:
            not_yet.append(fp)

    # ── 4. Documents rows with no corresponding local .docx file ──────────────
    orphaned = [d for d in doc_rows if d["file_path"] not in local_file_paths]

    # ── 5. Duplicate-risk flags for "not yet ingested" files ──────────────────
    dup_flags: list[tuple[Path, list[tuple[dict, str, float]]]] = []
    for fp in not_yet:
        local_title = fp.stem
        matches: list[tuple[dict, str, float]] = []
        for d in doc_rows:
            m = title_match(local_title, d["title"])
            if m:
                level, ratio = m
                matches.append((d, level, ratio))
        if matches:
            matches.sort(key=lambda t: (-t[2], t[0]["id"]))
            dup_flags.append((fp, matches))

    # ════════════════════════════════════════════════════════════════════════
    # Report
    # ════════════════════════════════════════════════════════════════════════
    bar = "=" * 72
    print()
    print(bar)
    print("NOTES RECONCILE REPORT  (read-only — no writes, no Gemini calls)")
    print(bar)
    print(f"NOTES_FOLDER : {folder_1}")
    print(f"  exists     : {folder_1.exists()}")
    print(f"  .docx count: {len(docx_files_1)}")
    print(f"Folder 2     : {folder_2}")
    print(f"  exists     : {folder_2.exists()}")
    print(f"  .docx count: {len(docx_files_2)}")
    print(f"Total unique .docx files scanned : {len(local_files)}")
    print(f"Documents rows in DB             : {len(doc_rows)}")
    print(f"Universes in DB                  : {len(universe_id_to_name)}")

    notesops_id = next(
        (uid for uid, name in universe_id_to_name.items() if name == "NotesOps"),
        None,
    )
    notesops_label = (
        f"NotesOps (id={notesops_id})" if notesops_id else "NotesOps (NOT FOUND in universes table)"
    )

    print()
    print(bar)
    print("SUMMARY")
    print(bar)
    print(f"  (a) Already ingested (Update Embeddings would SKIP) : {len(already)}")
    print(f"  (b) Not yet ingested (Update Embeddings would EMBED): {len(not_yet)}")
    print(f"  (c) Documents rows with no local .docx file         : {len(orphaned)}")
    print(f"  (d) Duplicate-risk flags (on 'not yet ingested')    : {len(dup_flags)}")

    # ── (a) Already ingested ────────────────────────────────────────────────
    print()
    print(bar)
    print(f"(a) ALREADY INGESTED  — Update Embeddings would SKIP these ({len(already)})")
    print(bar)
    if not already:
        print("  (none)")
    else:
        by_universe: dict[str, list[tuple[Path, dict]]] = {}
        for fp, row in already:
            by_universe.setdefault(uname(row["universe_id"]), []).append((fp, row))
        for name in sorted(by_universe):
            print(f"\n  Universe: {name}")
            for fp, row in sorted(by_universe[name], key=lambda t: t[0].name.lower()):
                print(f"    - {fp.name}")
                print(f"        documents.id={row['id']}  title=\"{row['title']}\"")
                print(f"        file_path=\"{row['file_path']}\"  created_at={row['created_at']}")

    # ── (b) Not yet ingested ────────────────────────────────────────────────
    print()
    print(bar)
    print(f"(b) NOT YET INGESTED  — Update Embeddings would EMBED these fresh ({len(not_yet)})")
    print(bar)
    print(f"  (ingest-docx-to-db.py always writes into universe: {notesops_label})")
    if not not_yet:
        print("  (none)")
    else:
        for fp in sorted(not_yet, key=lambda p: p.name.lower()):
            print(f"    - {fp.name}")
            print(f"        title (would be stem)=\"{fp.stem}\"")

    # ── (c) Documents rows with no local .docx file ─────────────────────────
    print()
    print(bar)
    print(f"(c) DOCUMENTS ROWS WITH NO LOCAL .docx FILE  (informational, {len(orphaned)})")
    print(bar)
    print("  (e.g. embedded via paste/upload, or the source .docx was moved/deleted.)")
    if not orphaned:
        print("  (none)")
    else:
        orphan_by_universe: dict[str, list[dict]] = {}
        for d in orphaned:
            orphan_by_universe.setdefault(uname(d["universe_id"]), []).append(d)
        for name in sorted(orphan_by_universe):
            print(f"\n  Universe: {name}")
            for d in sorted(orphan_by_universe[name], key=lambda r: r["id"]):
                print(f"    - [id={d['id']}] title=\"{d['title']}\"")
                print(f"        filename=\"{d['filename']}\"  file_path=\"{d['file_path']}\"")
                print(f"        created_at={d['created_at']}")

    # ── (d) Duplicate-risk flags ────────────────────────────────────────────
    print()
    print(bar)
    print(f"(d) DUPLICATE-RISK FLAGS  — 'not yet ingested' files with a title match ({len(dup_flags)})")
    print(bar)
    print("  (A matching existing row may mean the same content is already embedded,")
    print("   so re-embedding could create a duplicate.)")
    if not dup_flags:
        print("  (none)")
    else:
        for fp, matches in dup_flags:
            print(f"\n  Local file: {fp.name}")
            for d, level, ratio in matches:
                print(f"    -> {level} ({ratio:.2f})  [id={d['id']}] title=\"{d['title']}\"")
                print(f"         filename=\"{d['filename']}\"  universe={uname(d['universe_id'])}")

    print()
    print(bar)
    print("Done.")
    print(bar)


if __name__ == "__main__":
    main()
