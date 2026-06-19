import chromadb
import os
import re


class VectorStore:

    def __init__(self, persist_directory="chroma_db", file_name=None):

        self.persist_directory = persist_directory

        # 🧠 FIX: sanitize inside class too (double safety)
        if file_name is None:
            file_name = "default"

        file_name = re.sub(r"[^a-zA-Z0-9._-]", "_", file_name)

        self.collection_name = f"rag_{file_name}"

        # Initialize persistent client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        # Get or create collection (safe for reuse)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )

    def add(self, chunks, embeddings):

        # safer unique IDs (avoid overwriting issues)
        ids = [f"{self.collection_name}_chunk_{i}" for i in range(len(chunks))]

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