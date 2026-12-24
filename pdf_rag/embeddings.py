"""Step 2 of RAG: turn text into vectors.

Two interchangeable backends, both free and local (no API key):

* ``fastembed`` (default): a small neural embedding model
  (BAAI/bge-small-en-v1.5, ~130 MB, downloaded once from Hugging Face).
  Understands meaning, so "car" matches "automobile".
* ``tfidf``: classic TF-IDF word statistics in plain NumPy. No download,
  instant, but only matches shared words. Handy offline and for teaching
  the contrast between lexical and semantic search.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "a an the and or but if of to in on for with at by from as is are was were be been "
    "being it its this that these those there here which who whom what when where why how "
    "can could should would will shall may might do does did not no so than then too very "
    "into over under about between through during before after above below up down out off "
    "i you he she we they me him her us them my your his our their".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, vocab: dict[str, int] | None = None, idf: list[float] | None = None):
        self.vocab = vocab or {}
        self.idf = np.array(idf or [], dtype=np.float32)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[w])) + 1 for w in sorted(df)], dtype=np.float32
        )
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, t in enumerate(texts):
            counts = Counter(w for w in tokenize(t) if w in self.vocab)
            for w, c in counts.items():
                out[row, self.vocab[w]] = (1 + math.log(c)) * self.idf[self.vocab[w]]
        return _normalize(out)

    def state(self) -> dict:
        return {"vocab": self.vocab, "idf": self.idf.tolist()}


class FastEmbedder:
    name = "fastembed"

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise SystemExit(
                "fastembed is not installed. Run `pip install fastembed` "
                "or use `--embedder tfidf`."
            ) from exc
        self.model_name = model_name
        self._model = TextEmbedding(model_name)

    def fit(self, texts: list[str]) -> "FastEmbedder":
        return self  # pretrained; nothing to fit

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        return _normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        # bge models retrieve better when queries carry this instruction prefix.
        return _normalize(np.array(list(self._model.query_embed([text])), dtype=np.float32))

    def state(self) -> dict:
        return {"model_name": self.model_name}


def make_embedder(kind: str, state: dict | None = None):
    if kind == "tfidf":
        return TfidfEmbedder(**(state or {}))
    if kind == "fastembed":
        return FastEmbedder(**(state or {}))
    raise ValueError(f"Unknown embedder: {kind!r} (use 'fastembed' or 'tfidf')")


def embed_query(embedder, text: str) -> np.ndarray:
    if hasattr(embedder, "embed_query"):
        return embedder.embed_query(text)[0]
    return embedder.embed([text])[0]


def save_embedder_state(embedder, path: Path) -> None:
    path.write_text(json.dumps({"kind": embedder.name, "state": embedder.state()}))


def load_embedder_state(path: Path):
    data = json.loads(path.read_text())
    return make_embedder(data["kind"], data["state"])
