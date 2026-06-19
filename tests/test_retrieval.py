from src.embedder import model
from src.vector_store import search

query = "What is computer vision?"

query_embedding = model.encode(
    query,
    convert_to_numpy=True
)

results = search(query_embedding)

print(results["documents"][0][0])