from src.bm25_search import BM25Retriever
from src.rrf_fusion import RRFFusion
from src.reranker import Reranker


class HybridRetriever:

    def __init__(self, chunks, vector_store, embedder):
        self.chunks = chunks
        self.vector_store = vector_store
        self.embedder = embedder

        self.bm25 = BM25Retriever(chunks)
        self.rrf = RRFFusion()
        self.reranker = Reranker()

    def vector_search(self, query, top_k=10):
        query_embedding = self.embedder.model.encode(
            query,
            convert_to_numpy=True,
        )
        return self.vector_store.search(query_embedding, top_k)

    def bm25_search(self, query, top_k=10):
        return self.bm25.search(query, top_k)

    def hybrid_search(self, query, top_k=5):
        retrieve_k = max(top_k * 2, 10)

        vector_results = self.vector_search(query, top_k=retrieve_k)
        bm25_results = self.bm25_search(query, top_k=retrieve_k)

        if not vector_results and not bm25_results:
            return []

        fused = self.rrf.fuse(vector_results, bm25_results, top_k=retrieve_k)
        if not fused:
            fallback = vector_results or bm25_results
            return [(chunk, float(score)) for chunk, score in fallback[:top_k]]

        fused_chunks = [chunk for chunk, _score in fused]

        reranked = self.reranker.rerank(query, fused_chunks, top_k)
        return [(chunk, float(score)) for chunk, score in reranked]
