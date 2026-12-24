"""Command line interface.

    python -m pdf_rag ingest ./lectures            # build the index
    python -m pdf_rag ask "What is backprop?"      # one question
    python -m pdf_rag chat                         # interactive session
    python -m pdf_rag search "gradient descent"    # retrieval only, no API call
"""

from __future__ import annotations

import argparse
import sys
import time

from .index import Index

DEFAULT_INDEX = ".pdf_rag_index"


def cmd_ingest(args: argparse.Namespace) -> None:
    t0 = time.time()
    index = Index.build(args.folder, args.embedder, args.chunk_size, args.overlap)
    index.save(args.index)
    files = {c.source for c in index.chunks}
    print(
        f"Indexed {len(index.chunks)} chunks from {len(files)} PDF(s) "
        f"with {args.embedder} in {time.time() - t0:.1f}s -> {args.index}/"
    )


def cmd_search(args: argparse.Namespace) -> None:
    index = Index.load(args.index)
    for n, hit in enumerate(index.search(args.query, k=args.k), start=1):
        c = hit.chunk
        print(f"[{n}] {c.source} p.{c.page}  score={hit.score:.3f}\n    {c.text[:220]}...\n")


def _answer(chat, question: str) -> None:
    from .chat import citation_footer

    answer, hits = chat.ask(question, on_text=lambda t: print(t, end="", flush=True))
    if not hits:
        print(answer)
    print("\n\n" + citation_footer(hits) if hits else "")


def cmd_ask(args: argparse.Namespace) -> None:
    from .chat import PdfChat

    _answer(PdfChat(Index.load(args.index), k=args.k), args.question)


def cmd_chat(args: argparse.Namespace) -> None:
    from .chat import PdfChat

    chat = PdfChat(Index.load(args.index), k=args.k)
    print("Ask about your PDFs. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print("claude> ", end="")
            _answer(chat, q)
            print()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pdf_rag", description="Chat with a folder of PDFs using Claude.")
    p.add_argument("--index", default=DEFAULT_INDEX, help=f"index folder (default {DEFAULT_INDEX})")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="read PDFs and build the index")
    s.add_argument("folder")
    s.add_argument("--embedder", choices=["fastembed", "tfidf"], default="fastembed")
    s.add_argument("--chunk-size", type=int, default=800)
    s.add_argument("--overlap", type=int, default=150)
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("search", help="show the chunks retrieved for a query (no Claude call)")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("ask", help="ask one question")
    s.add_argument("question")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("chat", help="interactive chat")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(func=cmd_chat)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
