# app/memory.py
conversation_store = {}

def get_history(session_id):
    return conversation_store.get(session_id, [])

def add_message(session_id, role, content):
    conversation_store.setdefault(session_id, []).append(
        {"role": role, "content": content}
    )
