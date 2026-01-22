# app/main.py
from fastapi import FastAPI
from app.schemas import ChatRequest, ChatResponse
from app.rag import retrieve, generate_answer
from app.memory import get_history, add_message

app = FastAPI(title="Medical Policy RAG Chatbot")

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    history = get_history(req.session_id)

    contexts, sources = retrieve(req.question)
    answer = generate_answer(req.question, contexts)

    add_message(req.session_id, "user", req.question)
    add_message(req.session_id, "assistant", answer)

    follow_up = None
    if "leave" in req.question.lower():
        follow_up = "May I proceed to explain the leave process?"

    return ChatResponse(
        answer=answer,
        sources=sources,
        follow_up=follow_up
    )
