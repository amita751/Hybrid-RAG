from dotenv import load_dotenv
import os

from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline

# Load environment variables
load_dotenv()

# Get Hugging Face token from .env
api_key = os.getenv("HF_TOKEN")

print("API Key loaded:", api_key[:10] + "..." if api_key else "None")

# Load and process data
text = load_pdf("docs/sample.pdf")
chunks = chunk_text(text)

embedder = Embedder()
embeddings = embedder.embed(chunks)

vector_store = VectorStore()
vector_store.add(chunks, embeddings)

# Initialize RAG
rag = RAGPipeline(chunks, vector_store, embedder, api_key)

# Ask question
query = input("Ask: ")

result = rag.ask(query)

print("\nANSWER:\n")
print(result["answer"])

print("\nSOURCES USED:\n")
for chunk, score in result["sources"]:
    print(score, chunk[:200])