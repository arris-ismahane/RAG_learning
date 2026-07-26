# PDF RAG Assistant

A small retrieval-augmented generation project. Drop some PDFs in `documents/`, ask a question, and it answers using only what's actually in those files.

## How it works

1. `document_loader.py` reads the PDFs and splits them into overlapping text chunks (skips table-of-contents pages, since those pollute retrieval).
2. `embedder.py` turns each chunk into a vector using a local embedding model (MiniLM, runs on CPU, no API key needed).
3. `retriever.py` compares a question's vector against every chunk and pulls back the closest few.
4. `generator.py` hands those chunks + the question to Gemini, which writes the answer.
5. `main.py` ties it all together into a simple question loop.

## Setup

```bash
python3 -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt
```

Get a free API key at [aistudio.google.com](https://aistudio.google.com) and put it in a `.env` file:

```
GEMINI_API_KEY=your-key-here
```

Add your PDFs to `documents/`.

## Run it

```bash
python main.py
```

Ask questions, type `quit` when done.

## Known limitation

Numbers in PDF tables (results, metrics, etc.) sometimes get jumbled during text extraction, so questions about specific figures may come back empty even when the data is technically in the document.
