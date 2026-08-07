import os
import re
from pathlib import Path
from dotenv import load_dotenv
from docx import Document
from google import genai

# Load .env from the project root
dotenv_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=dotenv_path, override=True)

# Read GEMINI_API_KEY and NOTES_FOLDER
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env")

notes_folder_raw = os.getenv("NOTES_FOLDER")
if not notes_folder_raw:
    raise ValueError("NOTES_FOLDER is not set in .env")

# Strip surrounding quotes
notes_folder = notes_folder_raw.strip("\"'")

# python-dotenv interprets \v, \t, \n as escape sequences on Windows.
# Read the raw .env line to get the uninterpreted path.
try:
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("NOTES_FOLDER") or line.startswith("export NOTES_FOLDER"):
                match = re.match(r'(?:export\s+)?NOTES_FOLDER\s*=\s*(.*)', line)
                if match:
                    raw_value = match.group(1).strip().strip("\"'")
                    if raw_value:
                        notes_folder = raw_value
                        break
except Exception:
    pass

folder = Path(notes_folder)

# Print folder path and whether it exists
print(f"Folder: {folder}")
print(f"Exists: {folder.exists()}")

if not folder.exists():
    raise FileNotFoundError(f"The folder does not exist: {folder}")

# Recursively find only *.docx files (audio files are ignored)
docx_files = list(folder.rglob("*.docx"))

print(f"Total .docx files: {len(docx_files)}")

# Extract date from filename using supported formats: YYYY_MM_DD or YYYY MM DD
def extract_date(filename: str) -> str | None:
    # Try YYYY_MM_DD first
    m = re.search(r'(\d{4})_(\d{2})_(\d{2})', filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    # Try YYYY MM DD
    m = re.search(r'(\d{4})\s+(\d{2})\s+(\d{2})', filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None

# Print first 10 files with extracted dates
if docx_files:
    print(f"\nFirst {min(10, len(docx_files))} files with dates:")
    for file in docx_files[:10]:
        date = extract_date(file.stem)
        if date:
            print(f"  {file.name} -> {date}")
        else:
            print(f"  {file.name} -> NO DATE FOUND")

    # Read the first .docx file and generate an embedding
    first_file = docx_files[0]
    print("\n---")
    print(f"File: {first_file.name}")

    try:
        doc = Document(first_file)
        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        char_count = len(text)
        print(f"Characters: {char_count}")

        # Generate ONE embedding vector for the document text
        client = genai.Client(api_key=api_key)
        response = client.models.embed_content(
            model="gemini-embedding-2",
            contents=text,
        )
        embedding = response.embeddings[0]
        print(f"Embedding vector length: {len(embedding.values)}")
    except Exception as e:
        print(f"Error: {e}")
else:
    print("\nNo .docx files found.")
