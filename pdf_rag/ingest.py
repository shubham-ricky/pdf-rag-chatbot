"""Step 1 of RAG: read PDFs and split them into page-aware chunks.

Every chunk remembers which file and page it came from, so the final answer
can cite its sources.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    id: int
    source: str  # PDF file name, relative to the docs folder
    page: int  # 1-indexed page number
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(text: str) -> str:
    """Collapse the odd whitespace that PDF text extraction tends to produce."""
    text = text.replace("\u00ad", "")  # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping windows of roughly `chunk_size` characters.

    Windows end on a sentence or word boundary where possible, and consecutive
    windows share `overlap` characters so an idea that straddles a boundary is
    still retrievable.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            # Prefer to cut at a sentence end, then at a space.
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut < chunk_size * 0.5:
                cut = window.rfind(" ")
            if cut > chunk_size * 0.3:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def load_pdfs(folder: str | Path, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Read every PDF under `folder` (recursively) and return its chunks."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")

    chunks: list[Chunk] = []
    pdfs = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".pdf")
    for pdf in pdfs:
        try:
            reader = PdfReader(str(pdf))
        except Exception as exc:  # corrupt or encrypted files shouldn't stop the run
            print(f"  skipped {pdf.name}: {exc}")
            continue
        for page_no, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            for piece in split_text(text, chunk_size, overlap):
                chunks.append(
                    Chunk(
                        id=len(chunks),
                        source=str(pdf.relative_to(folder)),
                        page=page_no,
                        text=piece,
                    )
                )
    return chunks
