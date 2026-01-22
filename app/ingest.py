# app/ingest.py
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document

DATA_DIR = "data/policies"
VECTOR_DIR = "vectorstore"

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
sources = []

def read_txt_file(path):
    """Read text file safely with fallback encodings"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="latin-1") as f:
            return f.read()

def read_docx_file(path):
    doc = Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def read_pdf_file(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text

for file in os.listdir(DATA_DIR):
    path = os.path.join(DATA_DIR, file)

    if file.lower().endswith(".pdf"):
        text = read_pdf_file(path)

    elif file.lower().endswith(".docx"):
        text = read_docx_file(path)

    elif file.lower().endswith(".txt"):
        text = read_txt_file(path)

    else:
        print(f"⚠️ Skipping unsupported file: {file}")
        continue

    # Chunk text
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]

    for chunk in chunks:
        if chunk.strip():
            documents.append(chunk)
            sources.append(file)

# Create embeddings
embeddings = model.encode(documents).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Save vector store
os.makedirs(VECTOR_DIR, exist_ok=True)
faiss.write_index(index, f"{VECTOR_DIR}/faiss.index")

with open(f"{VECTOR_DIR}/meta.pkl", "wb") as f:
    pickle.dump(
        {
            "docs": documents,
            "sources": sources
        },
        f
    )

print("✅ Ingestion complete. Documents indexed:", len(documents))
