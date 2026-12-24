"""Step 3 of RAG: a tiny vector store.

Vectors live in a NumPy array, chunks in a JSON file. Search is a single
matrix-vector product (cosine similarity, since vectors are normalized).
That is all a vector database does at heart; swap in Chroma, pgvector or
FAISS when you have millions of chunks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import embed_query, load_embedder_state, make_embedder, save_embedder_state
from .ingest import Chunk, load_pdfs


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def build(
        cls,
        docs_dir: str | Path,
        embedder_kind: str = "fastembed",
        chunk_size: int = 800,
        overlap: int = 150,
    ) -> "Index":
        chunks = load_pdfs(docs_dir, chunk_size, overlap)
        if not chunks:
            raise SystemExit(f"No text found in PDFs under {docs_dir}")
        embedder = make_embedder(embedder_kind).fit([c.text for c in chunks])
        vectors = embedder.embed([c.text for c in chunks])
        return cls(chunks, vectors, embedder)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = embed_query(self.embedder, query)
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors)
        (out / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks], indent=1))
        save_embedder_state(self.embedder, out / "embedder.json")

    @classmethod
    def load(cls, index_dir: str | Path) -> "Index":
        d = Path(index_dir)
        if not (d / "vectors.npy").exists():
            raise SystemExit(f"No index in {d}. Run `python -m pdf_rag ingest <folder>` first.")
        chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
        vectors = np.load(d / "vectors.npy")
        embedder = load_embedder_state(d / "embedder.json")
        return cls(chunks, vectors, embedder)
