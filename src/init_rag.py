import os
import glob
from dotenv import load_dotenv

# Import the functional steps exactly as they are defined
from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline

def build_rag():
    # 1. Load environment variables (.env)
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN missing from environment variables in .env file.")

    # 2. Load and aggregate text from all PDFs in the data folder
    data_dir = "docs"
    combined_text = ""
    
    # Find all PDF files in the data directory
    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    
    if not pdf_files:
        print(f"Warning: No PDF files found in '{data_dir}' directory.")
    
    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path}")
        combined_text += load_pdf(pdf_path) + "\n"

    # 3. Chunk the combined text
    # Adjust chunk_size and overlap defaults here if needed
    chunks = chunk_text(combined_text, chunk_size=500, overlap=100)
    if not chunks:
        # Fallback to prevent downstream failures if no text was extracted
        chunks = ["No document content available."]

    # 4. Initialize Embedder and Vector Store
    embedder = Embedder()
    vector_store = VectorStore(persist_directory="chroma_db")

    # 5. Generate embeddings and populate the Chroma DB collection
    embeddings = embedder.embed(chunks)
    vector_store.add(chunks, embeddings)

    # 6. Initialize and return the pipeline
    rag_system = RAGPipeline(
        chunks=chunks, 
        vector_store=vector_store, 
        embedder=embedder, 
        api_key=hf_token
    )

    return rag_system