import json
import os
import unittest
from unittest.mock import patch
from uuid import UUID

import httpx
from fastapi import HTTPException
from fastapi.testclient import TestClient

from main import RespondRequest, _ollama_chat_options, _transcribe_audio, _whisper_options, app, respond
from memory import RetrievedMemory

TEST_SESSION_ID = UUID("fdde5172-0d09-4eb6-8502-ad4a65448b19")


class SpeechApiTests(unittest.IsolatedAsyncioTestCase):
    def test_routes_are_registered(self) -> None:
        # Included routers are not plain routes in this FastAPI version, so read
        # the paths from the OpenAPI schema instead of app.routes.
        route_paths = set(app.openapi()["paths"])

        self.assertIn("/api/health", route_paths)
        self.assertIn("/api/transcribe", route_paths)
        self.assertIn("/api/respond", route_paths)
        self.assertIn("/api/sessions", route_paths)
        self.assertIn("/api/sessions/{session_id}", route_paths)
        self.assertIn("/api/sessions/{session_id}/turns", route_paths)

    def test_rejects_empty_audio(self) -> None:
        response = TestClient(app).post(
            "/api/transcribe", files={"file": ("empty.webm", b"", "audio/webm")}
        )

        self.assertEqual(response.status_code, 400)

    def test_transcribes_audio_locally(self) -> None:
        with patch("main._transcribe_audio", return_value="recognized words") as model:
            response = TestClient(app).post(
                "/api/transcribe", files={"file": ("utterance.webm", b"audio", "audio/webm")}
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"transcript": "recognized words"})
        model.assert_called_once_with(b"audio")

    def test_whisper_defaults_and_overrides(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            for name in ("WHISPER_BEAM_SIZE", "WHISPER_VAD_FILTER", "WHISPER_INITIAL_PROMPT"):
                os.environ.pop(name, None)
            options = _whisper_options()
        self.assertEqual(options["language"], "en")
        self.assertEqual(options["beam_size"], 5)
        self.assertTrue(options["vad_filter"])
        self.assertFalse(options["condition_on_previous_text"])
        self.assertIn("Jarvis", options["initial_prompt"])

        with patch.dict(os.environ, {
            "WHISPER_BEAM_SIZE": "0", "WHISPER_VAD_FILTER": "off", "WHISPER_INITIAL_PROMPT": "  ",
        }):
            options = _whisper_options()
        self.assertEqual(options["beam_size"], 1, "beam size is never below 1")
        self.assertFalse(options["vad_filter"])
        self.assertNotIn("initial_prompt", options, "blank prompt disables the hint")

    def test_transcription_uses_the_chosen_model_and_options(self) -> None:
        import sys
        import types

        calls = {}

        class FakeModel:
            def __init__(self, name, **kwargs):
                calls["model"] = (name, kwargs)

            def transcribe(self, samples, **kwargs):
                calls["options"] = kwargs
                return iter([types.SimpleNamespace(text=" Hello"), types.SimpleNamespace(text=" there. ")]), None

        fake = types.SimpleNamespace(WhisperModel=FakeModel, decode_audio=lambda *a, **k: [0.0])
        env = {k: v for k, v in os.environ.items() if not k.startswith("WHISPER_")}
        with patch.dict(sys.modules, {"faster_whisper": fake}), \
                patch.dict(os.environ, env, clear=True), \
                patch("main.transcription_model", None):
            self.assertEqual(_transcribe_audio(b"audio"), "Hello there.")

        self.assertEqual(calls["model"], ("base.en", {"device": "cpu", "compute_type": "int8"}))
        self.assertEqual(calls["options"]["beam_size"], 5)

    def test_missing_audio_field(self) -> None:
        response = TestClient(app).post("/api/transcribe", files={"other": ("a.webm", b"x")})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(TestClient(app).post("/api/transcribe", json={}).status_code, 422)

    def test_rejects_audio_over_limit_from_header(self) -> None:
        response = TestClient(app).post(
            "/api/transcribe",
            content=b"x",
            headers={
                "content-type": "multipart/form-data; boundary=abc",
                "content-length": str(26 * 1024 * 1024),
            },
        )
        self.assertEqual(response.status_code, 413)

    def test_rejects_audio_over_limit_while_streaming(self) -> None:
        # No usable content-length: the size cap must still apply mid-stream.
        def chunks():
            yield b"--abc\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.webm\"\r\n\r\n"
            for _ in range(27):
                yield b"\0" * (1024 * 1024)

        with patch("main._transcribe_audio") as model:
            response = TestClient(app).post(
                "/api/transcribe",
                content=chunks(),
                headers={"content-type": "multipart/form-data; boundary=abc"},
            )
        self.assertEqual(response.status_code, 413)
        model.assert_not_called()

    def test_long_recording_is_never_spooled_to_disk(self) -> None:
        # Regression: FastAPI's UploadFile spooled audio over 1 MB into a temp
        # file. A 2 MB recording must reach the model straight from memory.
        audio = os.urandom(2 * 1024 * 1024)
        with patch("main._transcribe_audio", return_value="words") as model, \
                patch("tempfile.TemporaryFile", side_effect=AssertionError("temp file created")), \
                patch("tempfile.NamedTemporaryFile", side_effect=AssertionError("temp file created")), \
                patch("builtins.open", side_effect=AssertionError("open() called")), \
                patch("os.open", side_effect=AssertionError("os.open() called")):
            response = TestClient(app).post(
                "/api/transcribe", files={"file": ("long.webm", audio, "audio/webm")}
            )

        self.assertEqual(response.status_code, 200, response.text)
        model.assert_called_once_with(audio)

    async def test_rejects_blank_transcript(self) -> None:
        with self.assertRaises(HTTPException) as error:
            await respond(
                RespondRequest(transcript="  \n ", session_id=TEST_SESSION_ID)
            )

        self.assertEqual(error.exception.status_code, 400)

    async def test_generates_response_with_local_ollama(self) -> None:
        request_data: dict[str, object] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            request_data["url"] = str(request.url)
            request_data["body"] = await request.aread()
            return httpx.Response(
                200,
                json={"message": {"content": "Hello there."}},
                request=request,
            )

        local_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with (
            patch.dict(
                os.environ,
                {
                    "OLLAMA_BASE_URL": "http://localhost:11434",
                    "OLLAMA_MODEL": "qwen2.5:1.5b",
                },
            ),
            patch("main.httpx.AsyncClient", return_value=local_client),
            patch(
                "main.retrieve_memory",
                return_value=RetrievedMemory(
                    [
                        {
                            "transcript": "My name is George.",
                            "response": "Nice to meet you, George.",
                        }
                    ],
                    "hybrid",
                ),
            ) as find_context,
            patch("main.remember_turn", return_value=None) as save_turn,
        ):
            result = await respond(
                RespondRequest(
                    transcript="  What is my name?  ",
                    session_id=TEST_SESSION_ID,
                )
            )

        self.assertEqual(result, {"response": "Hello there.", "memory_warning": None})
        self.assertEqual(request_data["url"], "http://localhost:11434/api/chat")
        self.assertIn(b'"model":"qwen2.5:1.5b"', request_data["body"])
        self.assertEqual(json.loads(request_data["body"])["keep_alive"], "0")
        messages = json.loads(request_data["body"])["messages"]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("User: My name is George.", messages[0]["content"])
        self.assertIn("Jarvis: Nice to meet you, George.", messages[0]["content"])
        self.assertIn("Never guess or invent personal details", messages[0]["content"])
        self.assertEqual(messages[-1], {"role": "user", "content": "What is my name?"})
        find_context.assert_called_once_with(TEST_SESSION_ID, "What is my name?")
        save_turn.assert_called_once_with(
            TEST_SESSION_ID,
            "What is my name?",
            "Hello there.",
        )

    async def test_returns_memory_warning_when_embeddings_fail(self) -> None:
        with (
            patch(
                "main.retrieve_memory",
                return_value=RetrievedMemory([], "keyword", "keyword only"),
            ),
            patch("main._generate_response", return_value="Hi."),
            patch("main.remember_turn", return_value="saved without vector"),
        ):
            result = await respond(RespondRequest(transcript="Hello", session_id=TEST_SESSION_ID))

        self.assertEqual(result["response"], "Hi.")
        self.assertEqual(result["memory_warning"], "keyword only")

        with (
            patch("main.retrieve_memory", return_value=RetrievedMemory([], "hybrid")),
            patch("main._generate_response", return_value="Hi."),
            patch("main.remember_turn", return_value="saved without vector"),
        ):
            result = await respond(RespondRequest(transcript="Hello", session_id=TEST_SESSION_ID))

        self.assertEqual(result["memory_warning"], "saved without vector")

    def test_ollama_options_default_and_override(self) -> None:
        with patch.dict(os.environ, {"OLLAMA_TEMPERATURE": ""}):
            self.assertEqual(_ollama_chat_options(), {"num_ctx": 2048, "num_predict": 160})
        with patch.dict(os.environ, {"OLLAMA_TEMPERATURE": "0.2"}):
            self.assertEqual(_ollama_chat_options()["temperature"], 0.2)

    async def test_reports_ollama_not_running(self) -> None:
        with (
            patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:1"}),
            patch("main.httpx.AsyncClient", side_effect=httpx.ConnectError("offline")),
            patch("main.retrieve_memory", return_value=RetrievedMemory([], "keyword")),
            self.assertRaises(HTTPException) as error,
        ):
            await respond(
                RespondRequest(transcript="Hello", session_id=TEST_SESSION_ID)
            )

        self.assertEqual(error.exception.status_code, 503)
        self.assertIn("Ollama is not running", error.exception.detail)

    async def test_database_failure_returns_service_error(self) -> None:
        with (
            patch(
                "main.retrieve_memory",
                side_effect=RuntimeError("database configuration missing"),
            ),
            self.assertRaises(HTTPException) as error,
        ):
            await respond(
                RespondRequest(transcript="Hello", session_id=TEST_SESSION_ID)
            )

        self.assertEqual(error.exception.status_code, 503)
        self.assertIn("Conversation memory is unavailable", error.exception.detail)


if __name__ == "__main__":
    unittest.main()
