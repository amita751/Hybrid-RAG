from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import create_embeddings


text = load_pdf("docs/computer vision.pdf")

chunks = chunk_text(text)

embeddings = create_embeddings(chunks)

print("Total Chunks:", len(chunks))

print("Embedding Shape:", embeddings.shape)

print("\nFirst Embedding:\n")

print(embeddings[0][:10])