import streamlit as st
from dotenv import load_dotenv
import os

from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline

load_dotenv()

st.set_page_config(page_title="Hybrid RAG", layout="wide")

st.title("📄 Hybrid RAG Chatbot")
uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)
if uploaded_file is not None:
    with open("docs/uploaded.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

api_key = os.getenv("HF_TOKEN")

# Build RAG exactly like test_full_rag.py
if uploaded_file is not None:
    text = load_pdf("docs/uploaded.pdf")
else:
    st.warning("Please upload a PDF first.")
    st.stop()
chunks = chunk_text(text)

embedder = Embedder()
embeddings = embedder.embed(chunks)

vector_store = VectorStore()
vector_store.add(chunks, embeddings)

rag = RAGPipeline(chunks, vector_store, embedder, api_key)

question = st.text_input("Enter your question:")

if st.button("Ask") and question:

    result = rag.ask(question)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Sources")

    for i, (chunk, score) in enumerate(result["sources"], start=1):
        st.markdown(f"### Source {i}")
        st.write(chunk[:300] + "...")
        st.divider()