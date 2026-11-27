"""Tests for streamed answers (Phase 6): POST /api/respond/vision/stream and
the Ollama token streaming in main._generate_response. Services are mocked."""

import json
import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import UUID

import httpx
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from memory import RetrievedMemory
from test_respond_vision import SCENE, SESSION, Mocks, jpeg


def stream_post(data, image=None):
    files = {"file": ("frame.jpg", image, "image/jpeg")} if image is not None else {"_": (None, "")}
    return TestClient(main.app).post("/api/respond/vision/stream", data=data, files=files)


def events_of(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def streaming_chat(*pieces):
    """A fake _generate_response that streams `pieces` through on_token."""
    async def fake(transcript, context, vision_context=None, on_token=None):
        for piece in pieces:
            if on_token is not None:
                await on_token(piece)
        return "".join(pieces).strip()
    return AsyncMock(side_effect=fake)


class StreamEndpointTests(unittest.TestCase):
    def test_route_registered_with_same_body_as_vision(self):
        paths = main.app.openapi()["paths"]
        self.assertIn("/api/respond/vision/stream", paths)
        self.assertEqual(
            paths["/api/respond/vision/stream"]["post"]["requestBody"],
            paths["/api/respond/vision"]["post"]["requestBody"],
        )

    def test_text_route_streams_tokens_then_done(self):
        with Mocks() as m, patch("main._generate_response", streaming_chat("Paris ", "is the ", "capital.")):
            response = stream_post({"transcript": "What is the capital of France?", "session_id": SESSION})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.headers["content-type"].startswith("application/x-ndjson"))
        events = events_of(response)
        self.assertEqual([e["type"] for e in events], ["delta", "delta", "delta", "done"])
        self.assertEqual("".join(e["text"] for e in events[:-1]), "Paris is the capital.")
        done = events[-1]
        self.assertEqual(done["response"], "Paris is the capital.")
        self.assertEqual(done["route"], "text")
        self.assertEqual(
            set(done) - {"type"},
            {"response", "memory_warning", "route", "used_vision", "objects_referenced",
             "confidence", "reason", "vision_warning", "sources", "web_warning", "latency_ms"},
        )
        m.save.assert_called_once_with(UUID(SESSION), "What is the capital of France?", "Paris is the capital.")

    def test_detection_route_sends_whole_answer_as_one_delta(self):
        with Mocks() as m:
            response = stream_post({"transcript": "How many laptops do you see?", "session_id": SESSION,
                                    "detections": json.dumps(SCENE)})
        events = events_of(response)
        self.assertEqual([e["type"] for e in events], ["delta", "done"])
        self.assertEqual(events[0]["text"], "I count two laptops.")
        self.assertEqual(events[1]["route"], "detections")
        m.chat.assert_not_called()

    def test_remembered_fact_streams_its_acknowledgement_after_saving(self):
        with Mocks() as m:
            response = stream_post({"transcript": "I drink black coffee every morning.", "session_id": SESSION})
        events = events_of(response)
        self.assertEqual([e["type"] for e in events], ["delta", "done"])
        self.assertEqual(events[0]["text"], "Got it, you drink black coffee every morning. I'll remember that.")
        self.assertEqual(events[1]["route"], "remember")
        m.chat.assert_not_called()
        m.save.assert_called_once()

    def test_vlm_route_streams_final_tidied_answer(self):
        with Mocks(vlm_answers=["The bottle is clear."]):
            response = stream_post({"transcript": "What color is the bottle?", "session_id": SESSION,
                                    "detections": json.dumps(SCENE)}, jpeg())
        events = events_of(response)
        self.assertEqual([e["type"] for e in events], ["delta", "done"])
        self.assertEqual(events[0]["text"], events[1]["response"])
        self.assertEqual(events[1]["route"], "vlm")

    def test_model_failure_ends_with_error_event_and_saves_nothing(self):
        failing = AsyncMock(side_effect=HTTPException(status_code=503, detail="Ollama is not running."))
        with Mocks() as m, patch("main._generate_response", failing):
            response = stream_post({"transcript": "Tell me a joke", "session_id": SESSION})
        self.assertEqual(response.status_code, 200)  # the stream had already started
        events = events_of(response)
        self.assertEqual(events, [{"type": "error", "status": 503, "detail": "Ollama is not running."}])
        m.save.assert_not_called()

    def test_failure_after_some_tokens_still_reports_error(self):
        async def partial(transcript, context, vision_context=None, on_token=None):
            await on_token("Once upon ")
            raise HTTPException(status_code=502, detail="Ollama stopped responding partway through the answer.")
        with Mocks() as m, patch("main._generate_response", AsyncMock(side_effect=partial)):
            response = stream_post({"transcript": "Tell me a story", "session_id": SESSION})
        events = events_of(response)
        self.assertEqual([e["type"] for e in events], ["delta", "error"])
        self.assertEqual(events[1]["status"], 502)
        m.save.assert_not_called()

    def test_unexpected_exception_still_ends_the_stream(self):
        with Mocks(), patch("main._generate_response", AsyncMock(side_effect=KeyError("boom"))):
            response = stream_post({"transcript": "Hello there", "session_id": SESSION})
        self.assertEqual(events_of(response), [
            {"type": "error", "status": 500, "detail": "Jarvis hit an unexpected error."}
        ])

    def test_invalid_requests_fail_before_streaming(self):
        with Mocks() as m:
            self.assertEqual(stream_post({"transcript": " ", "session_id": SESSION}).status_code, 400)
            self.assertEqual(stream_post({"transcript": "hi", "session_id": "nope"}).status_code, 422)
            self.assertEqual(stream_post({"session_id": SESSION}).status_code, 422)
        m.save.assert_not_called()

    def test_non_streamed_endpoint_unchanged(self):
        with Mocks(chat_answer="Hi there."):
            response = TestClient(main.app).post(
                "/api/respond/vision", data={"transcript": "Hello", "session_id": SESSION},
                files={"_": (None, "")},
            )
        self.assertEqual(response.json()["response"], "Hi there.")
        self.assertNotIn("type", response.json())


class OllamaStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def run_with_ollama_lines(self, lines, status=200):
        captured = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(await request.aread())
            content = "".join(json.dumps(line) + "\n" for line in lines).encode()
            return httpx.Response(status, content=content, request=request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pieces: list[str] = []

        async def on_token(piece):
            pieces.append(piece)

        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://localhost:11434"}), \
                patch("main.httpx.AsyncClient", return_value=client):
            answer = await main._generate_response("Hi", [], None, on_token=on_token)
        return answer, pieces, captured["body"]

    async def test_streams_pieces_in_order_and_requests_stream(self):
        answer, pieces, body = await self.run_with_ollama_lines([
            {"message": {"content": "Hello"}, "done": False},
            {"message": {"content": " there"}, "done": False},
            {"message": {"content": "."}, "done": False},
            {"message": {"content": ""}, "done": True},
        ])
        self.assertEqual(pieces, ["Hello", " there", "."])
        self.assertEqual(answer, "Hello there.")
        self.assertTrue(body["stream"])

    async def test_ollama_error_line_becomes_502(self):
        with self.assertRaises(HTTPException) as error:
            await self.run_with_ollama_lines([{"error": "model runner crashed"}])
        self.assertEqual(error.exception.status_code, 502)
        self.assertIn("model runner crashed", error.exception.detail)

    async def test_empty_streamed_answer_is_an_error(self):
        with self.assertRaises(HTTPException) as error:
            await self.run_with_ollama_lines([{"message": {"content": " "}, "done": True}])
        self.assertEqual(error.exception.status_code, 502)

    async def test_http_error_status_maps_to_502(self):
        with self.assertRaises(HTTPException) as error:
            await self.run_with_ollama_lines([{"error": "model not found"}], status=404)
        self.assertEqual(error.exception.status_code, 502)
        self.assertIn("ollama pull", error.exception.detail)

    async def test_without_callback_uses_non_streamed_request(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertFalse(json.loads(await request.aread())["stream"])
            return httpx.Response(200, json={"message": {"content": "Hi."}}, request=request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("main.httpx.AsyncClient", return_value=client), \
                patch("main.retrieve_memory", return_value=RetrievedMemory([], "hybrid")):
            self.assertEqual(await main._generate_response("Hi", []), "Hi.")


if __name__ == "__main__":
    unittest.main()
