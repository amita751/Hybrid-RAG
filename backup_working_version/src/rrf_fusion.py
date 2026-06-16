# src/rrf_fusion.py

from collections import defaultdict


class RRFFusion:

    def __init__(self, k=60):
        self.k = k

    def fuse(self, vector_results, bm25_results, top_k=5):

        scores = defaultdict(float)

        # ---- Vector results ----
        for rank, item in enumerate(vector_results, start=1):
            chunk = item[0] if isinstance(item, tuple) else item
            scores[chunk] += 1 / (self.k + rank)

        # ---- BM25 results ----
        for rank, item in enumerate(bm25_results, start=1):
            chunk = item[0] if isinstance(item, tuple) else item
            scores[chunk] += 1 / (self.k + rank)

        # ---- Sort final results ----
        fused = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return fused[:top_k]