# src/context_builder.py

class ContextBuilder:

    def __init__(self, max_chars=3000):
        self.max_chars = max_chars

    def build(self, reranked_chunks):

        context_parts = []
        total_length = 0

        for chunk, score in reranked_chunks:

            clean_chunk = self._clean(chunk)

            if total_length + len(clean_chunk) > self.max_chars:
                break

            context_parts.append(clean_chunk)
            total_length += len(clean_chunk)

        return "\n\n---\n\n".join(context_parts)

    def _clean(self, text):

        # basic cleanup (can be improved later)
        text = text.replace("\n", " ")
        text = " ".join(text.split())

        return text