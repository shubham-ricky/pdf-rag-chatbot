# PDF RAG chatbot

Ask questions about a folder of lecture PDFs and get answers from Claude that cite the file and page they came from.

Example (answer wording will vary):

```
$ python -m pdf_rag ask "Why does a large learning rate break training?"
Gradient descent takes a step against the gradient, and the learning rate sets the size of that
step. If it is too large, training diverges instead of settling on lower loss [1].

Sources:
  [1] week02_neural_networks.pdf, page 2
  [2] week01_intro_to_ml.pdf, page 2
```

The whole pipeline is about 300 lines of plain Python with no framework, so every step of retrieval-augmented generation (RAG) is visible and easy to teach from.

## How it works

```
PDFs ──► 1. ingest ──► 2. embed ──► 3. index ──► 4. retrieve + answer
         page-aware     vectors      NumPy        top-k chunks → Claude
         chunks                      array        answers with [n] citations
```

| Step | File | What happens |
|---|---|---|
| 1. Ingest | `pdf_rag/ingest.py` | `pypdf` extracts text page by page, then it is split into overlapping ~800-character chunks that remember their file and page. |
| 2. Embed | `pdf_rag/embeddings.py` | Each chunk becomes a vector. Default: the local `BAAI/bge-small-en-v1.5` model via `fastembed` (free, no API key). Alternative: TF-IDF in pure NumPy. |
| 3. Index | `pdf_rag/index.py` | Vectors are saved as `vectors.npy` and chunks as `chunks.json`. Search is one matrix product (cosine similarity). |
| 4. Answer | `pdf_rag/chat.py` | The top-k chunks are sent to Claude as numbered `<source>` blocks. The system prompt tells Claude to answer only from them and cite each claim, or say the answer isn't there. |

## Setup

Python 3.10 or newer.

```bash
git clone <this repo> && cd pdf-rag-chatbot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Give the Anthropic SDK credentials (only the answer step calls the API; ingest and search are fully local):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## Usage

```bash
# 1. Build the index from a folder of PDFs (subfolders included)
python -m pdf_rag ingest sample_lectures          # or your own folder, e.g. ~/Teaching/C389

# 2. Check retrieval on its own, no API call
python -m pdf_rag search "overfitting"

# 3. Ask one question
python -m pdf_rag ask "What are the four steps of a RAG pipeline?"

# 4. Or chat, with follow-up questions
python -m pdf_rag chat
```

The first `ingest` with the default embedder downloads the embedding model (about 130 MB) from Hugging Face once. For a no-download run, use `--embedder tfidf`.

Options:

| Flag / variable | Default | Meaning |
|---|---|---|
| `--embedder` | `fastembed` | `fastembed` (semantic) or `tfidf` (keyword) |
| `--chunk-size`, `--overlap` | `800`, `150` | Characters per chunk and shared between chunks |
| `-k` | `5` | Chunks retrieved per question |
| `--index` | `.pdf_rag_index` | Where the index is stored (put it before the subcommand) |
| `PDF_RAG_MODEL` | `claude-opus-5-6` | Claude model. Opus 5.6 needs 30-day data retention; under zero data retention use `claude-opus-5-5`. |
| `PDF_RAG_EFFORT` | `medium` | `low`, `medium`, `high`, `xhigh` or `max` |

If Claude's safety classifier ever declines a request, the API's server-side fallback (`fallbacks="default"`) retries on another model in the same call.

## Try it in two minutes

`sample_lectures/` holds three short PDFs (intro to ML, neural networks, RAG) so you can test before pointing it at your own slides. Regenerate them with `pip install fpdf2 && python scripts/make_sample_pdfs.py`.

Good questions to try:

- "How do I know if my model is overfitting?" (one source)
- "How does backpropagation relate to gradient descent?" (one page, two ideas)
- "Compare chunk size trade-offs in RAG with overfitting in ML." (pulls from two PDFs)
- "Who won the 2022 World Cup?" (not in the PDFs, so Claude should say it can't answer)

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests run offline: they use the TF-IDF embedder and a fake Claude client.

## Teaching notes and extensions

Classroom exercises, roughly in order of difficulty:

1. **Semantic vs keyword search.** Ingest the samples twice, once with each embedder, and run `search` with a paraphrase that shares no words with the slides, such as "stop a model from memorising its examples". Why does only one embedder find the overfitting page?
2. **Chunk size sweep.** Rebuild with `--chunk-size 300` and `1500`. Which questions get better or worse?
3. **Retrieval eval.** Write 10 questions with the expected file and page, and measure hit rate at k=1, 3, 5 using `Index.search`. Evaluate retrieval before blaming the model.
4. **Faithfulness check.** Ask a question the PDFs don't cover. Does the model refuse, or make something up? Tweak `SYSTEM_PROMPT` in `chat.py` and compare.
5. **Hybrid search.** Combine TF-IDF and embedding scores (for example, 0.3 / 0.7) and compare on your eval.
6. **Reranking.** Retrieve 20 chunks, then ask Claude to pick the best 5 before answering.
7. **Scanned PDFs.** Image-only slides produce no text. Send those pages to Claude as images, or run OCR first.
8. **Swap the store.** Replace `index.py` with Chroma or pgvector and keep the same `search()` interface.
9. **Web UI.** Wrap `PdfChat` in Streamlit or Gradio in about 30 lines.
10. **Native citations.** Compare this prompt-based citing with the Claude API's built-in `citations` feature on PDF document blocks.

## Project layout

```
pdf_rag/
  ingest.py       PDF to page-aware chunks
  embeddings.py   fastembed and TF-IDF backends
  index.py        NumPy vector store, save/load, search
  chat.py         prompt, Claude call, conversation history
  cli.py          ingest / search / ask / chat commands
sample_lectures/  three small test PDFs
scripts/          sample PDF generator
tests/            offline tests
```
