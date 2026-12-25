"""
loader.py - STEP 1: read documents from disk into plain text.

Flow:  files in docs/  -->  list of {"source": filename, "page": n, "text": "..."}
Also returns warnings, e.g. for scanned PDFs (images with no text) or PDFs whose
fonts extract as garbage (common with old Hindi/Marathi PDFs).
"""
from pathlib import Path

from pypdf import PdfReader


def load_documents_with_warnings(folder: str) -> tuple[list[dict], list[str]]:
    records, warnings = [], []
    for path in sorted(Path(folder).glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            file_chars, garbled = 0, 0
            for page_no, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    records.append({"source": path.name, "page": page_no, "text": text})
                    file_chars += len(text)
                    garbled += text.count("(cid:") + text.count("\ufffd")
            if file_chars == 0:
                warnings.append(f"{path.name}: no readable text. It may be a scanned "
                                "image PDF, which needs OCR first.")
            elif garbled > 20:
                warnings.append(f"{path.name}: the text looks garbled (old font encoding). "
                                "Try a PDF with Unicode text, or copy the text into a .txt file.")
        elif suffix == ".txt":
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            if text.strip():
                records.append({"source": path.name, "page": 1, "text": text})
    return records, warnings


def load_documents(folder: str) -> list[dict]:
    """Same as above but without the warnings (kept for older code and tests)."""
    return load_documents_with_warnings(folder)[0]
