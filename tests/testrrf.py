from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.hybrid_search import HybridRetriever


pdf_path = "data/sample.pdf"

text = load_pdf(pdf_path)
chunks = chunk_text(text)

embedder = Embedder()
embeddings = embedder.embed(chunks)

vector_store = VectorStore()
vector_store.add(chunks, embeddings)

hybrid = HybridRetriever(chunks, vector_store)

query = input("Ask: ")

results = hybrid.hybrid_search(query)

print("\nFINAL RRF RESULTS:\n")

for chunk, score in results:
    print("\nScore:", round(score, 6))
    print(chunk[:300])