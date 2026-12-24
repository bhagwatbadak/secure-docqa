"""
loader.py - STEP 1: read documents from disk into plain text.

Flow:  files in docs/  -->  list of {"source": filename, "page": n, "text": "..."}
"""
from pathlib import Path

from pypdf import PdfReader


def load_documents(folder: str) -> list[dict]:
    """Read every .pdf and .txt file in a folder. Returns one record per page."""
    records = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))                 # open the PDF
            for page_no, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""          # text of one page
                if text.strip():                          # skip empty pages
                    records.append({"source": path.name, "page": page_no, "text": text})
        elif path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8")
            if text.strip():
                records.append({"source": path.name, "page": 1, "text": text})
    return records
