import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.language_models.llms import LLM

from api import session_store
from api.main import app


class FakeLLM(LLM):
    """Stands in for LlamaCpp and records how many calls overlap."""

    prompts: list = []
    active: int = 0
    max_active: int = 0

    @property
    def _llm_type(self):
        return "fake"

    def get_num_tokens(self, text):
        return len(text.split())

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        self.prompts.append(prompt)
        self.active -= 1
        return "ok"


class SharedModelTests(unittest.TestCase):
    def setUp(self):
        self.llm = FakeLLM()
        self.loads = 0

        def load_engine():
            time.sleep(0.05)  # widen the window for a double load
            self.loads += 1
            return type("Engine", (), {"llm": self.llm})()

        for patcher in (
            patch.object(session_store, "sessions", {}),
            patch.object(session_store, "_shared_llm", None),
            patch.object(session_store, "LLMEngine", load_engine),
            # Also cover a chain that loads a model for itself.
            patch("core.chain.LLMEngine", load_engine),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app)

    def chat(self, session_id, message):
        response = self.client.post(
            "/chat", json={"session_id": session_id, "message": message}
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_model_is_loaded_once_for_all_sessions(self):
        for session_id in ("a", "b", "c"):
            self.chat(session_id, "hello")
        self.assertEqual(self.loads, 1)

    def test_simultaneous_first_requests_load_one_model(self):
        barrier = threading.Barrier(4)

        def open_session(n):
            barrier.wait()
            return session_store.get_session(f"s{n}")

        with ThreadPoolExecutor(4) as pool:
            bots = list(pool.map(open_session, range(4)))
        self.assertEqual(self.loads, 1)
        self.assertEqual(len({id(bot) for bot in bots}), 4)

    def test_sessions_do_not_share_memory(self):
        self.chat("a", "my name is Asha")
        self.chat("b", "who am I?")
        self.assertNotIn("Asha", self.llm.prompts[-1])
        self.chat("a", "who am I?")
        self.assertIn("Asha", self.llm.prompts[-1])

    def test_replies_are_generated_one_at_a_time(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda n: self.chat(f"s{n}", "hello"), range(4)))
        self.assertEqual(len(self.llm.prompts), 4)
        self.assertEqual(self.llm.max_active, 1)

    def test_clearing_a_session_keeps_the_model_loaded(self):
        self.chat("a", "my name is Asha")
        self.assertEqual(self.client.delete("/chat/a").status_code, 200)
        self.assertEqual(self.chat("a", "who am I?")["turn_count"], 1)
        self.assertNotIn("Asha", self.llm.prompts[-1])
        self.assertEqual(self.loads, 1)


if __name__ == "__main__":
    unittest.main()
