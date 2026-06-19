# src/rag_pipeline.py


from src.hybrid_search import HybridRetriever
from src.context_builder import ContextBuilder
from src.llm import HuggingFaceLLM




class RAGPipeline:

    def __init__(self, chunks, vector_store,embedder, api_key):

        
        self.retriever = HybridRetriever(chunks, vector_store, embedder)
        self.context_builder = ContextBuilder()
        self.llm=HuggingFaceLLM(api_key)

    def ask(self, query):

        # Step 1: Retrieve + rerank
        results = self.retriever.hybrid_search(query, top_k=5)

        # Step 2: Build clean context
        context = self.context_builder.build(results)

        # Step 3: Generate answer
        answer = self.llm.generate_answer(query, context)

        return {
            "answer": answer,
            "context_used": context,
            "sources": results
        }
    def create_rag(chunks, vector_store, embedder, api_key):
        return RAGPipeline(chunks, vector_store, embedder, api_key)