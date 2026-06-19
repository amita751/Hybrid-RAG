from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.hybrid_search import HybridRetriever


text = load_pdf("data/sample.pdf")
chunks = chunk_text(text)

embedder = Embedder()
embeddings = embedder.embed(chunks)

vector_store = VectorStore()
vector_store.add(chunks, embeddings)

rag = HybridRetriever(chunks, vector_store)

query = input("Ask: ")

results = rag.hybrid_search(query)

print("\nFINAL ANSWERS (RERANKED):\n")

for chunk, score in results:
    print("\nScore:", score)
    print(chunk[:300])