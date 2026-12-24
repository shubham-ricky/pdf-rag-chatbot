"""Offline tests: no API key or model download needed (uses the tfidf embedder and a fake Claude client)."""

from pathlib import Path
from types import SimpleNamespace

from pdf_rag.chat import PdfChat, citation_footer
from pdf_rag.index import Index
from pdf_rag.ingest import load_pdfs, split_text

SAMPLES = Path(__file__).resolve().parent.parent / "sample_lectures"


def test_split_text_overlaps_and_covers_everything():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    pieces = split_text(text, chunk_size=300, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
    assert pieces[0][:20] == text[:20]
    assert pieces[-1].endswith("is here.")


def test_load_pdfs_keeps_file_and_page():
    chunks = load_pdfs(SAMPLES)
    assert {c.source for c in chunks} == {
        "week01_intro_to_ml.pdf",
        "week02_neural_networks.pdf",
        "week03_retrieval_augmented_generation.pdf",
    }
    assert all(c.page >= 1 for c in chunks)


def test_search_finds_the_right_page(tmp_path):
    index = Index.build(SAMPLES, embedder_kind="tfidf")
    top = index.search("what does backpropagation compute", k=1)[0].chunk
    assert (top.source, top.page) == ("week02_neural_networks.pdf", 2)

    index.save(tmp_path)
    reloaded = Index.load(tmp_path)
    assert reloaded.search("overfitting validation set", k=1)[0].chunk.source == "week01_intro_to_ml.pdf"


class FakeStream:
    def __init__(self, text):
        self.text_stream = iter([text])
        self._final = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)]
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._final


class FakeClient:
    def __init__(self):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream("Backprop applies the chain rule layer by layer [1].")


def test_chat_sends_sources_and_keeps_history():
    client = FakeClient()
    chat = PdfChat(Index.build(SAMPLES, embedder_kind="tfidf"), k=2, client=client)

    answer, hits = chat.ask("How is backpropagation computed?")
    assert "[1]" in answer
    sent = client.calls[0]["messages"][-1]["content"]
    assert 'file="week02_neural_networks.pdf" page="2"' in sent
    assert "week02_neural_networks.pdf, page 2" in citation_footer(hits)

    chat.ask("And what is the learning rate?")
    assert len(client.calls[1]["messages"]) == 3  # user, assistant, new user
