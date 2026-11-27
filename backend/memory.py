"""Conversation-memory orchestration: retrieval (keyword + optional embeddings)
and saving turns with their embeddings.

Failure policy for embeddings (documented in docs/overnight/memory-engineer.md):
if the local embedding model fails, retrieval falls back to keyword search and
the caller receives an explicit ``warning`` string that the API returns to the
UI. Turns are still saved without a vector; ``backfill_embeddings.py`` fills
them in later. Database failures are never swallowed.

Saving a turn does not wait for its vector by default: the vector is computed
by a background worker after the answer has been sent (``embed_in_background``).
A failure there is reported with the next turn's warning.
"""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from uuid import UUID

import database
from embeddings import (
    EmbeddingError,
    embed_text,
    embedding_model,
    embeddings_enabled,
    turn_document_text,
)

logger = logging.getLogger(__name__)

RETRIEVAL_WARNING = (
    "Semantic memory search is unavailable right now, so Jarvis used keyword "
    "search only. Check that Ollama has the embedding model installed."
)
SAVE_WARNING = (
    "This turn was saved without a semantic-search embedding. Run "
    "backend/backfill_embeddings.py once Ollama's embedding model is available."
)


@dataclass
class RetrievedMemory:
    turns: list[dict[str, str]]
    mode: str  # "hybrid" or "keyword"
    warning: str | None = None


def retrieve_memory(session_id: UUID, transcript: str) -> RetrievedMemory:
    """Find the turns to show the LLM. Raises database errors unchanged."""
    query_vector = None
    warning = None
    if embeddings_enabled():
        try:
            query_vector = embed_text(transcript, "query")
        except EmbeddingError:
            logger.warning("Query embedding failed; using keyword-only memory search", exc_info=True)
            warning = RETRIEVAL_WARNING

    turns = database.find_conversation_context(
        session_id,
        transcript,
        query_embedding=query_vector,
        embedding_model=embedding_model() if query_vector else None,
    )
    return RetrievedMemory(turns, "hybrid" if query_vector else "keyword", warning)


def embed_in_background() -> bool:
    """Whether saving a turn returns before its vector is computed (default).

    Computing the vector loads the embedding model, which took about 2-3 s on
    this laptop, so doing it after the answer is already shown makes every turn
    finish sooner. ``MEMORY_EMBED_IN_BACKGROUND=off`` restores the old
    save-with-vector-then-return behavior.
    """
    return os.getenv("MEMORY_EMBED_IN_BACKGROUND", "on").strip().lower() not in {
        "off", "0", "false", "no",
    }


# One worker: vectors are computed one at a time (the embedding model is a
# real RAM cost on this machine) and in the order the turns were saved.
_embed_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn-embed")
# Sessions whose last background embedding failed -> reported on the next turn,
# because by the time it fails the response has already been sent.
_background_failures: dict[UUID, str] = {}
_failures_lock = threading.Lock()


def _embed_saved_turn(session_id: UUID, turn_id: int, transcript: str, response: str) -> None:
    """Compute and attach a turn's vector. Runs in the worker thread, so any
    failure is logged and remembered for the next response, never raised."""
    try:
        vector = embed_text(turn_document_text(transcript, response), "document")
        database.set_turn_embedding(turn_id, vector, embedding_model())
    except EmbeddingError:
        logger.warning("Background turn embedding failed; turn %s has no vector", turn_id, exc_info=True)
        _remember_failure(session_id)
    except Exception:  # noqa: BLE001 - a worker thread must not die silently
        logger.exception("Could not save the vector for turn %s", turn_id)
        _remember_failure(session_id)


def _remember_failure(session_id: UUID) -> None:
    with _failures_lock:
        _background_failures[session_id] = SAVE_WARNING


def _take_failure(session_id: UUID) -> str | None:
    with _failures_lock:
        return _background_failures.pop(session_id, None)


def wait_for_background_embeddings(timeout: float = 60.0) -> None:
    """Block until queued vectors are done (tests, scripts, shutdown)."""
    _embed_executor.submit(lambda: None).result(timeout=timeout)


def remember_turn(session_id: UUID, transcript: str, response: str) -> str | None:
    """Save a turn and make it searchable by meaning.

    Returns a warning string when embeddings are not working. Raises database
    errors unchanged. By default the turn is saved at once and its vector is
    computed in the background (see ``embed_in_background``); the warning then
    describes a *previous* turn whose background embedding failed, since that is
    the only failure that can be known by now. The turn itself is still found
    through recent-turn and keyword retrieval in the meantime.
    """
    if not embeddings_enabled():
        database.save_conversation_turn(session_id, transcript, response)
        return None

    if embed_in_background():
        turn_id = database.save_conversation_turn(session_id, transcript, response)
        _embed_executor.submit(_embed_saved_turn, session_id, turn_id, transcript, response)
        return _take_failure(session_id)

    vector = None
    warning = None
    try:
        vector = embed_text(turn_document_text(transcript, response), "document")
    except EmbeddingError:
        logger.warning("Turn embedding failed; saving without a vector", exc_info=True)
        warning = SAVE_WARNING

    database.save_conversation_turn(
        session_id,
        transcript,
        response,
        embedding=vector,
        embedding_model=embedding_model() if vector else None,
    )
    return warning
