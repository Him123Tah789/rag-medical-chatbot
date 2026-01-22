# app/rag.py
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in environment")

client = OpenAI(api_key=OPENAI_API_KEY)

model = SentenceTransformer("all-MiniLM-L6-v2")

# Load vector store
INDEX_PATH = "vectorstore/faiss.index"
META_PATH = "vectorstore/meta.pkl"

index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

# -------------------------------------------------
# RETRIEVAL FUNCTION (THIS WAS MISSING)
# -------------------------------------------------
def retrieve(query, k=4):
    q_emb = model.encode([query]).astype("float32")
    distances, indices = index.search(q_emb, k)

    contexts = []
    sources = set()

    for idx in indices[0]:
        contexts.append(meta["docs"][idx])
        sources.add(meta["sources"][idx])

    return contexts, list(sources)

# -------------------------------------------------
# GENERATION FUNCTION
# -------------------------------------------------
def generate_answer(query, contexts):
    if not contexts:
        return "I could not find relevant information in the policy documents."

    prompt = f"""
You are a medical policy assistant.
Answer ONLY using the context below.
Do NOT add information that is not present.
If the answer is not found, say "I don't know."

Context:
{chr(10).join(contexts)}

Question:
{query}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print("🔥 OpenAI Error:", str(e))
        return "An error occurred while generating the answer."
