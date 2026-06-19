import os
import gc
import shutil
from flask import Flask, request, jsonify, render_template, session
from dotenv import load_dotenv

# Import backend modules
from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline

# =========================
# ENV SETUP
# =========================
load_dotenv()
api_key = os.getenv("HF_TOKEN")

# =========================
# FLASK APP
# =========================
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "hybrid-rag-secret-key")

# =========================
# UPLOAD CONFIG
# =========================
UPLOAD_FOLDER = 'docs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# =========================
# GLOBAL RAG STATE
# =========================
rag_system = None
active_document_name = "sample.pdf"


# =========================================================
# SESSION MEMORY INIT
# =========================================================
def init_chat_memory():
    if "chat_history" not in session:
        session["chat_history"] = []


# =========================================================
# BUILD RAG PIPELINE (ISOLATED)
# =========================================================
def build_rag_pipeline(pdf_path):
    global rag_system, active_document_name

    try:
        filename = os.path.basename(pdf_path)
        print(f"\n--- BUILDING RAG PIPELINE FOR: {filename} ---")

        active_document_name = filename

        # Clean previous pipeline
        if rag_system:
            del rag_system
        rag_system = None
        gc.collect()

        # Remove other PDFs
        for fn in os.listdir(UPLOAD_FOLDER):
            fp = os.path.join(UPLOAD_FOLDER, fn)
            if fn.endswith(".pdf") and os.path.abspath(fp) != os.path.abspath(pdf_path):
                try:
                    os.remove(fp)
                except:
                    pass

        # Clear Chroma DB
        for path in ['chroma_db', 'data/chroma_db']:
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)

        # Load + process PDF
        text = load_pdf(pdf_path)
        chunks = chunk_text(text)

        embedder = Embedder()
        embeddings = embedder.embed(chunks)

        vector_store = VectorStore()
        vector_store.add(chunks, embeddings)

        rag_system = RAGPipeline(chunks, vector_store, embedder, api_key)

        print(f"RAG READY FOR: {active_document_name}")

        return True

    except Exception as e:
        print(f"RAG BUILD ERROR: {e}")
        return False


# =========================================================
# ROUTES
# =========================================================

@app.route('/')
def index():
    return render_template('index.html')


# -------------------------
# UPLOAD ROUTE (RESET MEMORY)
# -------------------------
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file and file.filename.endswith('.pdf'):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        success = build_rag_pipeline(filepath)

        if success:
            # RESET CHAT MEMORY
            session["chat_history"] = []
            session.modified = True

            return jsonify({'message': f'{file.filename} loaded successfully'}), 200

        return jsonify({'error': 'RAG build failed'}), 500

    return jsonify({'error': 'Only PDF allowed'}), 400


# -------------------------
# CHAT ROUTE (MEMORY + RAG)
# -------------------------
@app.route('/chat', methods=['POST'])
def chat():
    global rag_system, active_document_name

    if not rag_system:
        return jsonify({'error': 'Upload a PDF first'}), 400

    data = request.json
    user_query = data.get('query')

    if not user_query:
        return jsonify({'error': 'Query missing'}), 400

    try:
        # INIT MEMORY
        init_chat_memory()
        chat_history = session["chat_history"][-8:]  # sliding window

        # BUILD HISTORY STRING
        memory_context = ""
        for msg in chat_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            memory_context += f"{role}: {msg['content']}\n"

        # SYSTEM PROMPT WITH RAG + MEMORY
        system_prompt = f"""
[SYSTEM: Only use document: {active_document_name}]

Use the context and conversation history below.

Conversation History:
{memory_context}

Rules:
- Use previous chat context if needed
- Resolve pronouns like "it", "that", "this"
- Do not hallucinate outside document
"""

        # RUN RAG
        result = rag_system.ask(system_prompt + "\nUser Question: " + user_query)
        answer = result["answer"]

        # UPDATE MEMORY
        session["chat_history"].append({"role": "user", "content": user_query})
        session["chat_history"].append({"role": "assistant", "content": answer})
        session.modified = True

        return jsonify({'response': answer})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# -------------------------
# SETTINGS PAGE
# -------------------------
@app.route('/settings')
def settings():
    return render_template('settings.html')


# =========================================================
# START APP
# =========================================================
if __name__ == '__main__':
    default_pdf = os.path.join(UPLOAD_FOLDER, "sample.pdf")

    if os.path.exists(default_pdf):
        build_rag_pipeline(default_pdf)

    app.run(debug=True, use_reloader=False)