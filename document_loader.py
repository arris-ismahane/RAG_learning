import re
from pathlib import Path
from pypdf import PdfReader

DOCUMENTS_DIR = Path("documents")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOC_LINE_PATTERN = re.compile(r"(?:\.\s+){3,}\d+\s*$")


def is_toc_page(page_text: str, threshold: float = 0.3) -> bool:
    """A page is treated as a table of contents / list of tables if a large
    share of its non-empty lines end in dot-leaders followed by a page number."""
    lines = [line for line in page_text.splitlines() if line.strip()]
    if not lines:
        return False
    toc_lines = [line for line in lines if TOC_LINE_PATTERN.search(line)]
    return len(toc_lines) / len(lines) >= threshold


def load_pdf_text(pdf_path: Path) -> str:
    """Read a PDF and return its text as one big string, skipping TOC-like pages."""
    reader = PdfReader(str(pdf_path))
    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if is_toc_page(text):
            continue
        pages_text.append(text)
    return "\n".join(pages_text)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping fixed-size chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def load_and_chunk_documents(documents_dir: Path) -> list[dict]:
    """Load every PDF in documents_dir and return a flat list of chunk records."""
    all_chunks = []
    for pdf_path in sorted(documents_dir.glob("*.pdf")):
        text = load_pdf_text(pdf_path)
        for i, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            all_chunks.append({
                "source": pdf_path.name,
                "chunk_index": i,
                "text": chunk,
            })
    return all_chunks


if __name__ == "__main__":
    chunks = load_and_chunk_documents(DOCUMENTS_DIR)
    print(f"Total chunks produced: {len(chunks)}\n")
    for c in chunks[:3]:
        print(f"--- [{c['source']} | chunk {c['chunk_index']}] ---")
        print(c["text"])
        print()
