import re

from rank_bm25 import BM25Okapi

_TOKEN_PATTERN = re.compile(r"\b\w+\b")


class BM25Retriever:

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.tokenized_chunks = [self._tokenize(chunk) for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_chunks) if self.chunks else None

    def _tokenize(self, text):
        return _TOKEN_PATTERN.findall(text.lower())

    def search(self, query, top_k=5):
        if not self.chunks or self.bm25 is None:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return [(chunk, 0.0) for chunk in self.chunks[:top_k]]

        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        return [
            (self.chunks[idx], float(scores[idx]))
            for idx in ranked_indices[:top_k]
        ]
