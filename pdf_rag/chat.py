"""Step 4 of RAG: retrieve, then ask Claude to answer from the retrieved text only."""

from __future__ import annotations

import os
from typing import Callable

import anthropic

from .index import Hit, Index

MODEL = os.environ.get("PDF_RAG_MODEL", "claude-opus-5-6")
EFFORT = os.environ.get("PDF_RAG_EFFORT", "medium")  # low | medium | high | xhigh | max

SYSTEM_PROMPT = """You answer questions about a set of lecture PDFs.

Each user turn contains numbered source excerpts followed by a question. Answer using only those excerpts. After each claim, cite the excerpt it came from in square brackets, like [2] or [1][3]. If the excerpts do not contain the answer, say so plainly and suggest what the user could ask instead; do not fill gaps from general knowledge.

Keep answers clear and compact, the way a good teaching assistant would explain it to a student."""


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        blocks.append(f'<source id="{n}" file="{c.source}" page="{c.page}">\n{c.text}\n</source>')
    return "\n\n".join(blocks)


def citation_footer(hits: list[Hit]) -> str:
    lines = [f"  [{n}] {h.chunk.source}, page {h.chunk.page}" for n, h in enumerate(hits, start=1)]
    return "Sources:\n" + "\n".join(lines)


class PdfChat:
    """Holds the index and the conversation so follow-up questions work."""

    def __init__(self, index: Index, k: int = 5, client: anthropic.Anthropic | None = None):
        self.index = index
        self.k = k
        self.client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        self.history: list[dict] = []

    def ask(self, question: str, on_text: Callable[[str], None] | None = None) -> tuple[str, list[Hit]]:
        hits = self.index.search(question, k=self.k)
        if not hits:
            return "I couldn't find anything related to that in your PDFs.", []

        user_turn = f"{format_sources(hits)}\n\nQuestion: {question}"
        messages = self.history + [{"role": "user", "content": user_turn}]

        with self.client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=messages,
            output_config={"effort": EFFORT},
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            for text in stream.text_stream:
                if on_text:
                    on_text(text)
            final = stream.get_final_message()

        if final.stop_reason == "refusal":
            answer = "Claude declined to answer this one."
        else:
            answer = "".join(b.text for b in final.content if b.type == "text")

        # Keep the full assistant content (thinking blocks included) for follow-ups.
        self.history = messages + [{"role": "assistant", "content": final.content}]
        return answer, hits
