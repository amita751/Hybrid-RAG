from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.hybrid_search import HybridRetriever


pdf_path = "data/sample.pdf"

text = load_pdf(pdf_path)
chunks = chunk_text(text)

# Vector DB setup
embedder = Embedder()
embeddings = embedder.embed(chunks)

vector_store = VectorStore()
vector_store.add(chunks, embeddings)

# Hybrid system
hybrid = HybridRetriever(chunks, vector_store)

query = input("Ask question: ")

results = hybrid.hybrid_search(query)

print("\nVECTOR RESULTS:\n")
for r in results["vector"]:
    print(r)

print("\nBM25 RESULTS:\n")
for r in results["bm25"]:
    print(r)