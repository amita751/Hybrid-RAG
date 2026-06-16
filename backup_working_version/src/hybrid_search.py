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

    # -------------------------
    # VECTOR SEARCH (FIXED)
    # -------------------------
    def vector_search(self, query, top_k=10):

        query_embedding = self.embedder.model.encode(query)

        return self.vector_store.search(query_embedding, top_k)

    # -------------------------
    # BM25 SEARCH
    # -------------------------
    def bm25_search(self, query, top_k=10):
        return self.bm25.search(query, top_k)

    # -------------------------
    # FINAL HYBRID PIPELINE
    # -------------------------
    def hybrid_search(self, query, top_k=5):

        # Step 1: Retrieve
        vector_results = self.vector_search(query, top_k=10)
        bm25_results = self.bm25_search(query, top_k=10)

        # Step 2: RRF Fusion
        fused = self.rrf.fuse(vector_results, bm25_results, top_k=10)

        # Step 3: Extract chunks only
        fused_chunks = [item[0] for item in fused]

        # Step 4: Cross-encoder rerank
        final = self.reranker.rerank(query, fused_chunks, top_k)

        return final