import chromadb
from chromadb.config import Settings


class VectorStore:

    def __init__(self, persist_directory="chroma_db"):

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name="rag_collection"
        )

    def add(self, chunks, embeddings):

        ids = [str(i) for i in range(len(chunks))]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist()
        )

    def search(self, query_embedding, top_k=5):

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        chunks = results["documents"][0]
        distances = results["distances"][0]

        return list(zip(chunks, distances))