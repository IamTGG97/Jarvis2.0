import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
import io
import json
import logging
import os
import threading
import time
from typing import AsyncIterator
from uuid import UUID

import av
import httpx
import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUpload

import lookup
import reasoning
import statements
import vision
import web_search
from database import initialize_database
from memory import remember_turn, retrieve_memory
from memory_prompt import build_chat_messages
from retention import start_retention_task
from sessions_api import router as sessions_router
from vision_api import (
    ALLOWED_CONTENT_TYPES,
    MAX_IMAGE_BYTES,
    TOO_LARGE_DETAIL,
    read_form_in_memory,
)
from vision_api import router as vision_router

load_dotenv()

logger = logging.getLogger(__name__)
transcription_model = None
transcription_lock = threading.Lock()
# One vision-language model call at a time: two would not fit in RAM.
vlm_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        await run_in_threadpool(initialize_database)
    except (psycopg.Error, RuntimeError) as error:
        logger.exception("Could not initialize PostgreSQL conversation memory")
        raise RuntimeError(
            "Could not connect to PostgreSQL or initialize the Jarvis memory tables. "
            "Check DB_* settings in the backend .env file."
        ) from error
    retention_task = start_retention_task()
    try:
        yield
    finally:
        if retention_task is not None:
            retention_task.cancel()


app = FastAPI(title="Jarvis2.0 Local API", lifespan=lifespan)
app.include_router(sessions_router)
app.include_router(vision_router)


class RespondRequest(BaseModel):
    transcript: str
    session_id: UUID


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


DEFAULT_WHISPER_MODEL = "base.en"
DEFAULT_WHISPER_PROMPT = "Jarvis, a voice assistant with a camera."


def _whisper_options() -> dict:
    """Decoding settings, chosen with ``backend/eval_transcription.py``.

    On synthetic speech at several volumes, noise levels and a reverberant
    room, ``base.en`` with a wider search (beam 5) and a short hint of expected
    words made 1.9% word errors against 4.0% for the old ``tiny.en`` / beam 1
    setting, at about 2.7 s instead of 1.3 s per utterance. The silence filter
    stays on: real recordings have silence around the speech, where Whisper can
    invent words; on the hardest test conditions it cost about 0.2 points.
    """
    options: dict = {
        "language": "en",
        "beam_size": max(1, int(os.getenv("WHISPER_BEAM_SIZE", "5"))),
        "vad_filter": os.getenv("WHISPER_VAD_FILTER", "on").strip().lower()
        not in {"off", "0", "false", "no"},
        # Each utterance is independent; earlier text would only add drift.
        "condition_on_previous_text": False,
    }
    prompt = os.getenv("WHISPER_INITIAL_PROMPT", DEFAULT_WHISPER_PROMPT).strip()
    if prompt:
        options["initial_prompt"] = prompt
    return options


def _transcribe_audio(audio: bytes) -> str:
    from faster_whisper import WhisperModel, decode_audio

    global transcription_model
    with transcription_lock:
        if transcription_model is None:
            model_name = os.getenv("WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
            transcription_model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
            )

        samples = decode_audio(io.BytesIO(audio), sampling_rate=16_000)
        segments, _ = transcription_model.transcribe(samples, **_whisper_options())
        return " ".join(segment.text.strip() for segment in segments).strip()


MAX_AUDIO_BYTES = 25 * 1024 * 1024
AUDIO_TOO_LARGE_DETAIL = "Audio must be 25 MB or smaller."
MISSING_AUDIO_DETAIL = [
    {"type": "missing", "loc": ["body", "file"], "msg": "Field required", "input": None}
]
TRANSCRIBE_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "Recorded audio (webm/mp4/wav), at most 25 MB.",
                        }
                    },
                }
            }
        },
    }
}


async def _read_audio_upload(request: Request) -> bytes:
    """Return the ``file`` field's bytes, parsed entirely in memory.

    FastAPI's ``UploadFile`` parameter would spool recordings over 1 MB into a
    temporary file on disk; raw audio must never be stored, even briefly.
    """
    form = await read_form_in_memory(
        request,
        max_request_bytes=MAX_AUDIO_BYTES + 64 * 1024,
        too_large_detail=AUDIO_TOO_LARGE_DETAIL,
    )
    try:
        upload = form.get("file")
        if not isinstance(upload, StarletteUpload):
            raise HTTPException(status_code=422, detail=MISSING_AUDIO_DETAIL)
        return await upload.read(MAX_AUDIO_BYTES + 1)
    finally:
        await form.close()


@app.post("/api/transcribe", openapi_extra=TRANSCRIBE_BODY)
async def transcribe(request: Request) -> dict[str, str]:
    audio = await _read_audio_upload(request)
    if not audio:
        raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=AUDIO_TOO_LARGE_DETAIL)

    try:
        transcript = await run_in_threadpool(_transcribe_audio, audio)
    except ImportError as error:
        logger.exception("Local speech recognition dependencies are unavailable")
        raise HTTPException(
            status_code=503,
            detail="Local speech recognition is not installed. Install backend requirements.",
        ) from error
    except (
        OSError,
        RuntimeError,
        av.error.FFmpegError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
    ) as error:
        logger.exception("Local speech recognition failed")
        raise HTTPException(
            status_code=502,
            detail=(
                "Local transcription failed. Check that the speech model downloaded "
                "successfully and that the audio format is supported."
            ),
        ) from error

    return {"transcript": transcript}


def _ollama_chat_options() -> dict[str, float | int]:
    options: dict[str, float | int] = {"num_ctx": 2048, "num_predict": 160}
    temperature = os.getenv("OLLAMA_TEMPERATURE", "").strip()
    if temperature:
        options["temperature"] = float(temperature)
    return options


TokenCallback = Callable[[str], Awaitable[None]]


class _OllamaStreamError(Exception):
    """Ollama reported an error inside the stream (e.g. the runner crashed)."""


async def _stream_chat(client: httpx.AsyncClient, url: str, body: dict, on_token: TokenCallback) -> str:
    """Ollama streams one JSON object per line: {"message": {"content": "..."},
    "done": false}. Forward each piece as it arrives; return the full text."""
    parts: list[str] = []
    async with client.stream("POST", url, json={**body, "stream": True}) as result:
        result.raise_for_status()
        async for line in result.aiter_lines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise _OllamaStreamError(str(chunk["error"]))
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                parts.append(piece)
                await on_token(piece)
            if chunk.get("done"):
                break
    return "".join(parts)


async def _generate_response(
    transcript: str,
    conversation_context: list[dict[str, str]],
    vision_context: str | None = None,
    on_token: TokenCallback | None = None,
) -> str:
    """Ask the local chat model. With ``on_token``, the answer is streamed and
    each piece is passed to the callback as soon as Ollama produces it."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    messages = build_chat_messages(transcript, conversation_context, vision_context)
    body = {
        "model": model,
        "stream": False,
        "messages": messages,
        "options": _ollama_chat_options(),
        "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "0"),
    }
    url = f"{base_url}/api/chat"

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            if on_token is not None:
                answer = (await _stream_chat(client, url, body, on_token)).strip()
            else:
                result = await client.post(url, json=body)
                result.raise_for_status()
                answer = result.json().get("message", {}).get("content", "").strip()
    except httpx.ConnectError as error:
        logger.warning("Could not connect to the local Ollama service")
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Start Ollama and make sure its local service is available.",
        ) from error
    except httpx.TimeoutException as error:
        logger.exception("Ollama response timed out")
        raise HTTPException(
            status_code=504,
            detail="Ollama took too long to respond. Try again or use a smaller local model.",
        ) from error
    except httpx.HTTPStatusError as error:
        logger.exception("Ollama returned an unsuccessful response")
        raise HTTPException(
            status_code=502,
            detail=(
                f"Ollama returned HTTP {error.response.status_code}. "
                f"Make sure the '{model}' model is installed with `ollama pull {model}`."
            ),
        ) from error
    except _OllamaStreamError as error:
        logger.error("Ollama reported an error while streaming: %s", error)
        raise HTTPException(status_code=502, detail=f"Ollama failed while answering: {error}") from error
    except httpx.TransportError as error:
        # The stream broke off partway (e.g. the Ollama runner crashed).
        logger.exception("Ollama connection failed during the response")
        raise HTTPException(
            status_code=502,
            detail="Ollama stopped responding partway through the answer. Try again.",
        ) from error
    except ValueError as error:
        logger.exception("Ollama returned invalid JSON")
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an invalid response.",
        ) from error

    if not answer:
        raise HTTPException(status_code=502, detail="Ollama returned an empty response.")
    return answer


async def _retrieve(session_id: UUID, transcript: str):
    try:
        return await run_in_threadpool(retrieve_memory, session_id, transcript)
    except (psycopg.Error, RuntimeError) as error:
        logger.exception("Could not retrieve conversation memory")
        raise HTTPException(
            status_code=503,
            detail="Conversation memory is unavailable. Check PostgreSQL and DB_* settings.",
        ) from error


async def _save(session_id: UUID, transcript: str, response: str) -> str | None:
    """Save the text turn only (never the image). Returns an embedding warning."""
    try:
        return await run_in_threadpool(remember_turn, session_id, transcript, response)
    except (psycopg.Error, RuntimeError) as error:
        logger.exception("Could not save conversation turn")
        raise HTTPException(
            status_code=503,
            detail="Jarvis responded but could not save this turn to conversation memory.",
        ) from error


def _vlm_fallback(
    decision: reasoning.RouteDecision,
    detections: list[reasoning.Detection],
    error: str,
    detector_answer: reasoning.Answer | None,
) -> reasoning.Answer | None:
    """What to say when the VLM failed: the labeled detector-only answer, or,
    when the question was escalated from the detection route, that route's own
    (already hedged) answer. None means there is nothing honest to fall back on."""
    fallback = reasoning.vlm_failure_answer(decision, detections, error)
    if fallback is None and detector_answer is not None:
        fallback = reasoning.Answer(
            "I tried to take a closer look, but the vision model failed. "
            + detector_answer.response,
            detector_answer.route,
            True,
            detector_answer.objects_referenced,
            "low",
            "vision model failed; detector answer kept",
            vision_warning=error,
        )
    return fallback


async def _answer_with_vlm(
    transcript: str,
    decision: reasoning.RouteDecision,
    image,
    detections: list[reasoning.Detection],
    detector_answer: reasoning.Answer | None = None,
) -> reasoning.Answer:
    if not reasoning.vlm_enabled():
        return reasoning.vlm_disabled_answer(decision, detections, detector_answer)
    focus, note = reasoning.choose_vlm_focus(decision, detections)
    region = reasoning.crop_for(image, focus)
    cropped = region is not image
    try:
        settings = reasoning.vlm_settings()
        image_b64 = await run_in_threadpool(reasoning.encode_for_vlm, region, settings["max_edge"])
        prompt = reasoning.build_vlm_prompt(transcript, focus, cropped)
        async with vlm_lock:
            raw = await reasoning.ask_vlm(prompt, image_b64, settings)
            if not raw:
                # Small VLMs sometimes stop at once on terse questions; one
                # rephrased retry, then give up honestly.
                raw = await reasoning.ask_vlm(
                    reasoning.retry_prompt(transcript, focus), image_b64, settings
                )
    except reasoning.VlmError as error:
        logger.warning("Vision-language model failed: %s", error)
        fallback = _vlm_fallback(decision, detections, str(error), detector_answer)
        if fallback is None:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        return fallback
    if not raw:
        message = "The vision model gave no answer for this picture."
        fallback = _vlm_fallback(decision, detections, message, detector_answer)
        if fallback is None:
            raise HTTPException(status_code=502, detail=message + " Try asking another way.")
        return fallback
    text = reasoning.tidy_vlm_answer(raw)
    if note:
        text = f"{note} {text}"
    return reasoning.Answer(
        text,
        "vlm",
        True,
        [d.as_reference() for d in focus],
        "medium",
        decision.reason + (" (cropped to the object)" if cropped else ""),
    )


async def _answer_with_web(decision: reasoning.RouteDecision) -> reasoning.Answer:
    """Look the question up on the web and answer from the results (no language
    model, so nothing is invented). Only the search words leave this computer.
    A search that can't be done is reported plainly, never replaced by a guess."""
    intent = decision.lookup
    assert intent is not None  # the router only picks "web" with an intent

    def reply(text, *, sources=None, confidence=None, warning=None):
        return reasoning.Answer(
            text, "web", False, [], confidence, decision.reason,
            sources=sources or [], web_warning=warning,
        )

    if not web_search.web_search_enabled():
        return reply(
            "Web search is turned off, so I can't look that up. Everything stays on this computer.",
            warning="Web search is turned off (WEB_SEARCH_ENABLED=off).",
        )
    if intent.needs_item:
        return reply(lookup.needs_item_answer(intent))
    try:
        results = await web_search.search_web(intent.query)
    except web_search.WebSearchError as error:
        logger.warning("Web lookup failed: %s", error)
        return reply(f"I couldn't search the web just now. {error}", warning=str(error))
    result = lookup.compose(intent, results)
    return reply(result.text, sources=result.sources, confidence=result.confidence)


async def _answer(
    session_id: UUID,
    transcript: str,
    image=None,
    detections: list[reasoning.Detection] | None = None,
    vision_warning: str | None = None,
    on_token: TokenCallback | None = None,
) -> tuple[reasoning.Answer, str | None]:
    """Route the question and answer it. Returns (answer, memory warning).

    ``on_token`` streams the text route's answer as it is generated. The other
    routes produce their answer in one piece (detector answers are instant; the
    VLM answer is tidied before it is shown).

    Memory: the text route retrieves notes as before. Vision routes answer from
    the frame only (small VLMs get confused by extra text, and retrieval adds
    seconds), but every route saves the text turn so later questions like
    "what color did you say my mug was?" work. Images are never saved.
    """
    decision = reasoning.route_question(transcript, image is not None, detections)
    memory_warning = None
    answer: reasoning.Answer | None = None
    detector_answer: reasoning.Answer | None = None

    if decision.route == "detections":
        outcome = reasoning.answer_from_detections(decision, detections or [])
        if outcome.escalate and image is not None:
            decision.reason = f"escalated to VLM: {outcome.reason}"
            decision.route = "vlm"
            detector_answer = outcome.answer
        else:
            answer = outcome.answer

    if decision.route == "vlm":
        answer = await _answer_with_vlm(
            transcript, decision, image, detections or [], detector_answer
        )
    elif decision.route == "web":
        answer = await _answer_with_web(decision)
    elif decision.route == "remember":
        # A plain fact about the user: acknowledge it directly. The turn is saved
        # below, so "I'll remember that" is true whenever this answer is returned.
        text = statements.acknowledge(transcript)
        assert text is not None  # the router only picks "remember" for statements
        answer = reasoning.Answer(text, "remember", False, [], None, decision.reason)
    elif decision.route == "no_vision":
        answer = reasoning.honest_no_vision(decision)
    elif decision.route == "text":
        memory = await _retrieve(session_id, transcript)
        memory_warning = memory.warning
        response = await _generate_response(
            transcript, memory.turns, reasoning.vision_summary(detections), on_token=on_token
        )
        answer = reasoning.Answer(response, "text", False, [], None, decision.reason)

    assert answer is not None
    answer.vision_warning = answer.vision_warning or vision_warning
    if answer.route == "web" and answer.web_warning:
        # A search that could not be done is not an answer worth remembering:
        # a later "what did you say?" must not recall a failure as if it were one.
        return answer, memory_warning
    save_warning = await _save(session_id, transcript, answer.response)
    return answer, memory_warning or save_warning


@app.post("/api/respond")
async def respond(request: RespondRequest) -> dict[str, str | None]:
    """Answer with conversation memory (text only, no camera data).

    Returns ``{"response": str, "memory_warning": str | None}``. The warning is
    set when semantic (embedding) memory was unavailable for this turn, so the
    UI can say that recall was keyword-only instead of pretending it worked.
    Clearly visual questions ("what do you see?") get an honest "I can't see
    right now" here; use ``POST /api/respond/vision`` to send the camera frame
    and detections.
    """
    transcript = request.transcript.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript is required.")
    answer, memory_warning = await _answer(request.session_id, transcript)
    return {"response": answer.response, "memory_warning": memory_warning}


class RoutePreviewRequest(BaseModel):
    transcript: str
    has_image: bool = False
    detections: dict | list | None = None


@app.post("/api/respond/route")
async def respond_route(request: RoutePreviewRequest) -> dict:
    """Which route ``/api/respond/vision`` will take for this question, without
    answering it. No model runs and nothing is saved. The UI calls this next
    to the real request so it can say "looking closely" (minutes on this
    laptop) only when the vision model will really be used.

    Returns ``{"route", "uses_vision_model", "reason"}``.
    """
    transcript = request.transcript.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript is required.")
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Transcript must be {MAX_TRANSCRIPT_CHARS} characters or fewer.",
        )
    detections = None
    if request.detections is not None:
        try:
            detections = reasoning.parse_detections(request.detections)
        except ValueError as error:
            raise _validation_error("detections", f"Invalid detections: {error}") from None
    decision, uses_vlm = reasoning.expected_route(transcript, request.has_image, detections)
    if decision.reason == reasoning.IMAGE_WITHOUT_DETECTIONS:
        # "Can you see me?" with a frame but no detections: the real request
        # runs the detector first, so the route isn't known yet.
        return {"route": None, "uses_vision_model": None, "reason": "depends on the detector result"}
    route = "vlm" if uses_vlm else decision.route
    return {"route": route, "uses_vision_model": uses_vlm, "reason": decision.reason}


VISION_RESPOND_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["transcript", "session_id"],
                    "properties": {
                        "transcript": {"type": "string"},
                        "session_id": {"type": "string", "format": "uuid"},
                        "detections": {
                            "type": "string",
                            "description": "Optional JSON: the /api/detect result for this frame "
                            "(or just its detections list).",
                        },
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "Optional JPEG or PNG camera frame, at most 5 MB. "
                            "Used in memory only, never stored.",
                        },
                    },
                }
            }
        },
    }
}


def _validation_error(field: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail=[{"type": "value_error", "loc": ["body", field], "msg": message, "input": None}],
    )


# A spoken question is a few hundred characters; this only stops huge bodies.
MAX_TRANSCRIPT_CHARS = 4000

MISSING_TRANSCRIPT = [
    {"type": "missing", "loc": ["body", "transcript"], "msg": "Field required", "input": None}
]


@dataclass
class VisionQuestion:
    session_id: UUID
    transcript: str
    image: object | None
    detections: list[reasoning.Detection] | None
    vision_warning: str | None


async def _parse_vision_question(request: Request) -> VisionQuestion:
    """Validate and decode a /api/respond/vision(/stream) request, in memory.

    ``multipart/form-data`` fields: ``transcript`` and ``session_id``
    (required), ``detections`` (optional JSON string, the /api/detect result)
    and ``file`` (optional JPEG/PNG frame). The frame is parsed and decoded in
    memory and dropped after the answer; it is never written to disk, the
    database, or logs. If an image comes without detections, the local
    detector runs on it first.
    """
    form = await read_form_in_memory(request, missing_detail=MISSING_TRANSCRIPT)
    try:
        transcript = form.get("transcript")
        session_raw = form.get("session_id")
        detections_raw = form.get("detections")
        upload = form.get("file")
        if not isinstance(transcript, str):
            raise _validation_error("transcript", "Field required")
        if not isinstance(session_raw, str):
            raise _validation_error("session_id", "Field required")
        if detections_raw is not None and not isinstance(detections_raw, str):
            raise _validation_error("detections", "Must be a JSON text field")
        image_bytes = None
        if isinstance(upload, StarletteUpload):
            content_type = (upload.content_type or "").split(";")[0].strip().lower()
            if content_type and content_type not in ALLOWED_CONTENT_TYPES | {"application/octet-stream"}:
                raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported.")
            image_bytes = await upload.read(MAX_IMAGE_BYTES + 1)
        elif upload is not None:
            raise _validation_error("file", "Must be a file upload")
    finally:
        await form.close()

    transcript = transcript.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript is required.")
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Transcript must be {MAX_TRANSCRIPT_CHARS} characters or fewer.",
        )
    try:
        session_id = UUID(session_raw.strip())
    except ValueError:
        raise _validation_error("session_id", "Input should be a valid UUID") from None

    detections = None
    if detections_raw and detections_raw.strip():
        try:
            detections = reasoning.parse_detections(json.loads(detections_raw))
        except (ValueError, RecursionError) as error:  # JSONDecodeError is a ValueError
            raise _validation_error("detections", f"Invalid detections: {error}") from None

    image = None
    vision_warning = None
    if image_bytes is not None:
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The uploaded image is empty.")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=TOO_LARGE_DETAIL)
        try:
            image = await run_in_threadpool(vision.decode_image, image_bytes)
        except vision.ImageValidationError as error:
            status = 415 if isinstance(error, vision.UnsupportedImageFormatError) else 400
            raise HTTPException(status_code=status, detail=str(error)) from error
        del image_bytes
        if detections is None:
            try:
                result = await run_in_threadpool(vision.detect, image)
                detections = reasoning.parse_detections(result.as_dict())
            except (vision.ModelUnavailableError, vision.DetectionError, ValueError,
                    RuntimeError, OSError) as error:
                # The VLM can still look at the image; say detection is missing.
                logger.warning("Object detection failed inside respond/vision: %s", error)
                vision_warning = f"Object detection was unavailable: {error}"

    return VisionQuestion(session_id, transcript, image, detections, vision_warning)


def _answer_payload(answer: reasoning.Answer, memory_warning: str | None, started: float) -> dict:
    return {
        "response": answer.response,
        "memory_warning": memory_warning,
        "route": answer.route,
        "used_vision": answer.used_vision,
        "objects_referenced": answer.objects_referenced,
        "confidence": answer.confidence,
        "reason": answer.reason,
        "vision_warning": answer.vision_warning,
        "sources": answer.sources,
        "web_warning": answer.web_warning,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }


@app.post("/api/respond/vision", openapi_extra=VISION_RESPOND_BODY)
async def respond_vision(request: Request) -> dict:
    """Answer a spoken question using the camera frame and/or detections.
    See ``_parse_vision_question`` for the fields."""
    started = time.perf_counter()
    question = await _parse_vision_question(request)
    answer, memory_warning = await _answer(
        question.session_id, question.transcript, question.image,
        question.detections, question.vision_warning,
    )
    return _answer_payload(answer, memory_warning, started)


# Answers still being generated after their client went away. They finish
# (and save the turn, like a non-streamed request) instead of being dropped.
_background_answers: set[asyncio.Task] = set()


def _ndjson(event: dict) -> bytes:
    return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")


@app.post("/api/respond/vision/stream", openapi_extra=VISION_RESPOND_BODY)
async def respond_vision_stream(request: Request) -> StreamingResponse:
    """Same input and answer as ``/api/respond/vision``, streamed as NDJSON so
    the UI can show (and speak) the answer while it is being generated.

    One JSON object per line:

    - ``{"type": "delta", "text": "..."}``: the next piece of the answer.
      Text-route answers arrive token by token; other routes in one piece.
    - ``{"type": "done", ...}``: the final ``/api/respond/vision`` payload,
      sent after the turn was saved. Its ``response`` is authoritative.
    - ``{"type": "error", "status": int, "detail": str}``: the answer failed
      (same status codes as the non-streamed endpoint). Nothing is saved.

    Invalid requests fail before the stream starts, with a normal HTTP error.
    """
    started = time.perf_counter()
    question = await _parse_vision_question(request)
    events: asyncio.Queue[dict] = asyncio.Queue()

    async def on_token(piece: str) -> None:
        await events.put({"type": "delta", "text": piece})

    async def work() -> None:
        try:
            answer, memory_warning = await _answer(
                question.session_id, question.transcript, question.image,
                question.detections, question.vision_warning, on_token=on_token,
            )
            await events.put({"type": "done", **_answer_payload(answer, memory_warning, started)})
        except HTTPException as error:
            await events.put({"type": "error", "status": error.status_code, "detail": error.detail})
        except Exception:  # noqa: BLE001 - the stream must always end with an event
            logger.exception("Streamed answer failed")
            await events.put({"type": "error", "status": 500, "detail": "Jarvis hit an unexpected error."})

    task = asyncio.create_task(work())
    _background_answers.add(task)
    task.add_done_callback(_background_answers.discard)

    async def stream() -> AsyncIterator[bytes]:
        streamed = False
        while True:
            event = await events.get()
            if event["type"] == "delta":
                streamed = True
            elif event["type"] == "done" and not streamed:
                # Detector, no-vision and VLM answers come in one piece.
                yield _ndjson({"type": "delta", "text": event["response"]})
            yield _ndjson(event)
            if event["type"] != "delta":
                return

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
