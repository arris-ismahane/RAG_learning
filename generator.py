import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
GEMINI_MODEL = "gemini-3.6-flash"


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Combine the retrieved chunks and the question into one prompt for Gemini."""
    context = "\n\n".join(chunk["text"] for chunk in chunks)
    return f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say so instead of guessing.

Context:
\"\"\"
{context}
\"\"\"

Question: {query}"""


def generate_answer(query: str, chunks: list[dict]) -> str:
    prompt = build_prompt(query, chunks)
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    from document_loader import DOCUMENTS_DIR, load_and_chunk_documents
    from embedder import MODEL_NAME as EMBED_MODEL_NAME
    from embedder import embed_chunks
    from retriever import retrieve_top_k

    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    chunks = load_and_chunk_documents(DOCUMENTS_DIR)
    chunks = embed_chunks(chunks, EMBED_MODEL_NAME)

    query = "What is this thesis about?"
    top_chunks = retrieve_top_k(query, chunks, embed_model, k=3)
    answer = generate_answer(query, top_chunks)

    print(f"Question: {query}\n")
    print(f"Answer: {answer}")
