import os
import threading
import unittest
from unittest.mock import patch
from uuid import UUID

import memory
from embeddings import EmbeddingError
from memory import (
    RETRIEVAL_WARNING,
    SAVE_WARNING,
    remember_turn,
    retrieve_memory,
    wait_for_background_embeddings,
)

SESSION_ID = UUID("fdde5172-0d09-4eb6-8502-ad4a65448b19")


class MemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        # These cover the save-then-embed path; background mode has its own tests below.
        patcher = patch.dict(
            os.environ,
            {"MEMORY_EMBEDDINGS": "on", "OLLAMA_EMBED_MODEL": "", "MEMORY_EMBED_IN_BACKGROUND": "off"},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_hybrid_retrieval_passes_query_vector(self) -> None:
        with (
            patch("memory.embed_text", return_value=[0.1, 0.2]) as embed,
            patch("memory.database.find_conversation_context", return_value=[]) as find,
        ):
            result = retrieve_memory(SESSION_ID, "Which squad do I root for?")

        embed.assert_called_once_with("Which squad do I root for?", "query")
        find.assert_called_once_with(
            SESSION_ID,
            "Which squad do I root for?",
            query_embedding=[0.1, 0.2],
            embedding_model="nomic-embed-text",
        )
        self.assertEqual(result.mode, "hybrid")
        self.assertIsNone(result.warning)

    def test_embedding_failure_falls_back_to_keyword_with_warning(self) -> None:
        with (
            patch("memory.embed_text", side_effect=EmbeddingError("offline")),
            patch("memory.database.find_conversation_context", return_value=[]) as find,
            self.assertLogs("memory", level="WARNING"),
        ):
            result = retrieve_memory(SESSION_ID, "hello")

        find.assert_called_once_with(
            SESSION_ID, "hello", query_embedding=None, embedding_model=None
        )
        self.assertEqual(result.mode, "keyword")
        self.assertEqual(result.warning, RETRIEVAL_WARNING)

    def test_disabled_embeddings_use_keyword_without_warning(self) -> None:
        with (
            patch.dict(os.environ, {"MEMORY_EMBEDDINGS": "off"}),
            patch("memory.embed_text") as embed,
            patch("memory.database.find_conversation_context", return_value=[]),
        ):
            result = retrieve_memory(SESSION_ID, "hello")

        embed.assert_not_called()
        self.assertEqual(result.mode, "keyword")
        self.assertIsNone(result.warning)

    def test_database_errors_are_not_swallowed(self) -> None:
        with (
            patch("memory.embed_text", return_value=[0.1]),
            patch("memory.database.find_conversation_context", side_effect=RuntimeError("db down")),
            self.assertRaises(RuntimeError),
        ):
            retrieve_memory(SESSION_ID, "hello")

    def test_remember_turn_saves_document_vector(self) -> None:
        with (
            patch("memory.embed_text", return_value=[0.5]) as embed,
            patch("memory.database.save_conversation_turn") as save,
        ):
            warning = remember_turn(SESSION_ID, "Q", "A")

        embed.assert_called_once_with("User: Q\nJarvis: A", "document")
        save.assert_called_once_with(
            SESSION_ID, "Q", "A", embedding=[0.5], embedding_model="nomic-embed-text"
        )
        self.assertIsNone(warning)

    def test_remember_turn_saves_without_vector_on_embedding_failure(self) -> None:
        with (
            patch("memory.embed_text", side_effect=EmbeddingError("offline")),
            patch("memory.database.save_conversation_turn") as save,
            self.assertLogs("memory", level="WARNING"),
        ):
            warning = remember_turn(SESSION_ID, "Q", "A")

        save.assert_called_once_with(SESSION_ID, "Q", "A", embedding=None, embedding_model=None)
        self.assertEqual(warning, SAVE_WARNING)


class BackgroundEmbeddingTests(unittest.TestCase):
    """The default: the turn is saved at once and the vector comes afterwards."""

    def setUp(self) -> None:
        patcher = patch.dict(
            os.environ,
            {"MEMORY_EMBEDDINGS": "on", "OLLAMA_EMBED_MODEL": "", "MEMORY_EMBED_IN_BACKGROUND": "on"},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        memory._background_failures.clear()

    def test_turn_is_saved_without_waiting_for_the_vector(self) -> None:
        release = threading.Event()
        started = threading.Event()

        def slow_embed(text, kind):
            started.set()
            release.wait(timeout=5)
            return [0.5]

        with (
            patch("memory.embed_text", side_effect=slow_embed) as embed,
            patch("memory.database.save_conversation_turn", return_value=41) as save,
            patch("memory.database.set_turn_embedding", return_value=True) as attach,
        ):
            warning = remember_turn(SESSION_ID, "Q", "A")  # must return while embedding is blocked
            self.assertTrue(started.wait(timeout=5), "background embedding should start")
            self.assertIsNone(warning)
            save.assert_called_once_with(SESSION_ID, "Q", "A")  # saved with no vector
            attach.assert_not_called()  # vector not attached yet
            release.set()
            wait_for_background_embeddings()

        embed.assert_called_once_with("User: Q\nJarvis: A", "document")
        attach.assert_called_once_with(41, [0.5], "nomic-embed-text")

    def test_vectors_are_computed_one_at_a_time_in_order(self) -> None:
        order: list[str] = []
        with (
            patch("memory.embed_text", side_effect=lambda text, kind: order.append(text) or [0.1]),
            patch("memory.database.save_conversation_turn", side_effect=[1, 2, 3]),
            patch("memory.database.set_turn_embedding", return_value=True),
        ):
            for index in range(3):
                remember_turn(SESSION_ID, f"Q{index}", "A")
            wait_for_background_embeddings()
        self.assertEqual(order, ["User: Q0\nJarvis: A", "User: Q1\nJarvis: A", "User: Q2\nJarvis: A"])

    def test_embedding_failure_is_reported_with_the_next_turn(self) -> None:
        with (
            patch("memory.embed_text", side_effect=[EmbeddingError("offline"), [0.2]]),
            patch("memory.database.save_conversation_turn", side_effect=[1, 2]),
            patch("memory.database.set_turn_embedding", return_value=True) as attach,
            self.assertLogs("memory", level="WARNING"),
        ):
            first = remember_turn(SESSION_ID, "Q1", "A1")
            wait_for_background_embeddings()  # the first vector fails now
            second = remember_turn(SESSION_ID, "Q2", "A2")
            wait_for_background_embeddings()
        self.assertIsNone(first, "the failure is not known yet when the first turn returns")
        self.assertEqual(second, SAVE_WARNING)
        attach.assert_called_once_with(2, [0.2], "nomic-embed-text")  # only the turn that worked

    def test_warning_is_reported_once_and_per_session(self) -> None:
        other_session = UUID("00000000-0000-4000-8000-000000000001")
        with (
            patch("memory.embed_text", side_effect=EmbeddingError("offline")),
            patch("memory.database.save_conversation_turn", return_value=1),
            self.assertLogs("memory", level="WARNING"),
        ):
            remember_turn(SESSION_ID, "Q1", "A1")
            wait_for_background_embeddings()
        with (
            patch("memory.embed_text", return_value=[0.3]),
            patch("memory.database.save_conversation_turn", return_value=2),
            patch("memory.database.set_turn_embedding", return_value=True),
        ):
            self.assertIsNone(remember_turn(other_session, "Q", "A"), "other session unaffected")
            wait_for_background_embeddings()
            self.assertEqual(remember_turn(SESSION_ID, "Q2", "A2"), SAVE_WARNING)
            wait_for_background_embeddings()
            self.assertIsNone(remember_turn(SESSION_ID, "Q3", "A3"), "reported only once")
            wait_for_background_embeddings()

    def test_database_failure_in_worker_is_logged_and_reported(self) -> None:
        with (
            patch("memory.embed_text", return_value=[0.5]),
            patch("memory.database.save_conversation_turn", side_effect=[1, 2]),
            patch("memory.database.set_turn_embedding", side_effect=RuntimeError("db down")),
            self.assertLogs("memory", level="ERROR"),
        ):
            remember_turn(SESSION_ID, "Q1", "A1")
            wait_for_background_embeddings()
            self.assertEqual(remember_turn(SESSION_ID, "Q2", "A2"), SAVE_WARNING)
            wait_for_background_embeddings()

    def test_saving_errors_still_reach_the_caller(self) -> None:
        with (
            patch("memory.embed_text") as embed,
            patch("memory.database.save_conversation_turn", side_effect=RuntimeError("db down")),
            self.assertRaises(RuntimeError),
        ):
            remember_turn(SESSION_ID, "Q", "A")
        embed.assert_not_called()

    def test_disabled_embeddings_save_plainly(self) -> None:
        with (
            patch.dict(os.environ, {"MEMORY_EMBEDDINGS": "off"}),
            patch("memory.embed_text") as embed,
            patch("memory.database.save_conversation_turn", return_value=1) as save,
        ):
            self.assertIsNone(remember_turn(SESSION_ID, "Q", "A"))
            wait_for_background_embeddings()
        embed.assert_not_called()
        save.assert_called_once_with(SESSION_ID, "Q", "A")


if __name__ == "__main__":
    unittest.main()
