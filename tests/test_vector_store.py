from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import create_embeddings
from src.vector_store import store_chunks


text = load_pdf("docs/computer vision.pdf")

chunks = chunk_text(text)

embeddings = create_embeddings(chunks)

store_chunks(chunks, embeddings)

print("Stored Successfully!")