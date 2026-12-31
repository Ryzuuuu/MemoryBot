import threading

from core.chain import ChatbotChain
from core.llm_engine import LLMEngine

sessions = {}
_shared_llm = None
_sessions_lock = threading.Lock()

# FastAPI runs sync endpoints in a thread pool, and one LlamaCpp model
# cannot generate for two callers at once, so hold this while generating.
generation_lock = threading.Lock()

def _get_llm():
    """Load the model once. A copy per session would need ~4.5GB RAM each."""
    global _shared_llm
    if _shared_llm is None:
        _shared_llm = LLMEngine().llm
    return _shared_llm

def get_session(session_id: str) -> ChatbotChain:
    with _sessions_lock:
        if session_id not in sessions:
            sessions[session_id] = ChatbotChain(
                memory_type="summary_buffer", llm=_get_llm()
            )
        return sessions[session_id]

def delete_session(session_id: str):
    with _sessions_lock:
        bot = sessions.pop(session_id, None)
    if bot is not None:
        bot.clear()
