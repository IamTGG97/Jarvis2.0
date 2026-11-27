"""Endpoint tests for the web lookup route (no network: search is mocked)."""

import json
import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import UUID

from fastapi.testclient import TestClient

import main
import web_search
from web_search import SearchResult
from test_respond_vision import SCENE, SESSION, Mocks, jpeg, post

RESULTS = [
    SearchResult("How much does the Sony WH-1000XM5 cost? - Back Market",
                 "https://www.backmarket.com/p", "Prices starts at $229.00 for refurbished.", "backmarket.com"),
    SearchResult("Sony WH-1000XM5 - Best Buy", "https://www.bestbuy.com/p", "Only $279.99 today.", "bestbuy.com"),
    SearchResult("Sony headphones - Target", "https://www.target.com/p", "Read reviews and buy.", "target.com"),
]
EIFFEL = [
    SearchResult("Eiffel Tower official site", "https://www.toureiffel.paris/en",
                 "YOUR VISIT, YOUR EXPERIENCE. The best prices are guaranteed.", "toureiffel.paris"),
    SearchResult("Eiffel Tower - Wikipedia", "https://en.wikipedia.org/wiki/Eiffel_Tower",
                 "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.", "en.wikipedia.org"),
]


class Web:
    """Mock the network search; record the calls."""

    def __init__(self, results=RESULTS, error=None, enabled=True):
        self.search = AsyncMock(side_effect=error) if error else AsyncMock(return_value=results)
        self.patches = [
            patch("main.web_search.search_web", self.search),
            patch.dict(os.environ, {"WEB_SEARCH_ENABLED": "on" if enabled else "off"}),
        ]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


class WebRouteTests(unittest.TestCase):
    def ask(self, transcript, mocks, data=None, image=None):
        return post({"transcript": transcript, "session_id": SESSION, **(data or {})}, image)

    def test_price_question_is_answered_from_the_web_without_any_model(self):
        with Mocks() as m, Web() as w:
            response = self.ask("How much does the Sony WH-1000XM5 cost?", m)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["route"], "web")
        self.assertIn("Back Market lists it starting at $229.", body["response"])
        self.assertIn("Best Buy lists it at $279.99.", body["response"])
        self.assertIn("seller, condition and storage", body["response"])
        self.assertEqual(body["confidence"], "medium")
        self.assertFalse(body["used_vision"])
        self.assertIsNone(body["web_warning"])
        self.assertEqual(
            [(s["site"], s["url"]) for s in body["sources"]][:2],
            [("Back Market", "https://www.backmarket.com/p"), ("Best Buy", "https://www.bestbuy.com/p")],
        )
        w.search.assert_awaited_once_with("sony wh-1000xm5 price")  # only the words leave the computer
        m.chat.assert_not_called()  # the language model never sees web text
        m.vlm.assert_not_called()
        m.retrieve.assert_not_called()
        m.save.assert_called_once_with(UUID(SESSION), "How much does the Sony WH-1000XM5 cost?", body["response"])

    def test_the_camera_frame_is_never_part_of_a_lookup(self):
        # The app sends the frame and detections with every question.
        with Mocks() as m, Web() as w:
            response = self.ask("How much does the Sony WH-1000XM5 cost?", m,
                                {"detections": json.dumps(SCENE)}, jpeg())
        self.assertEqual(response.json()["route"], "web")
        self.assertEqual(w.search.await_args.args, ("sony wh-1000xm5 price",))
        m.vlm.assert_not_called()

    def test_look_up_quotes_wikipedia_when_the_results_include_it(self):
        with Mocks() as m, Web(results=EIFFEL) as w:
            body = self.ask("Look up the Eiffel Tower", m).json()
        self.assertEqual(body["route"], "web")
        self.assertEqual(
            body["response"],
            "According to Wikipedia: The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
        )
        self.assertEqual(body["sources"][0]["site"], "Wikipedia")
        w.search.assert_awaited_once_with("eiffel tower")

    def test_pointing_at_something_asks_which_one_and_searches_nothing(self):
        with Mocks() as m, Web() as w:
            body = self.ask("How much does this iPhone cost?", m).json()
        self.assertEqual(body["route"], "web")
        self.assertIn("Which one do you mean?", body["response"])
        self.assertEqual(body["sources"], [])
        w.search.assert_not_called()

    def test_a_blocked_search_is_reported_honestly_and_not_remembered(self):
        error = web_search.WebSearchBlocked("The search service asked me to slow down. Try again in a minute or two.")
        with Mocks() as m, Web(error=error):
            body = self.ask("How much does the iPhone 15 cost?", m).json()
        self.assertEqual(body["route"], "web")
        self.assertIn("I couldn't search the web just now.", body["response"])
        self.assertIn("slow down", body["response"])
        self.assertIn("slow down", body["web_warning"])
        self.assertNotIn("$", body["response"])  # no guessed price
        self.assertEqual(body["sources"], [])
        m.chat.assert_not_called()  # not replaced by a made-up answer from the model
        m.save.assert_not_called()

    def test_offline_and_other_failures(self):
        for message in ["I couldn't reach the internet.", "The web search took too long."]:
            with self.subTest(message=message), Mocks() as m, Web(error=web_search.WebSearchError(message)):
                body = self.ask("How much does the iPhone 15 cost?", m).json()
                self.assertIn(message, body["response"])
                self.assertEqual(body["web_warning"], message)
                m.save.assert_not_called()

    def test_web_search_can_be_turned_off(self):
        with Mocks() as m, Web(enabled=False) as w:
            body = self.ask("How much does the iPhone 15 cost?", m).json()
        self.assertIn("Web search is turned off", body["response"])
        self.assertIn("stays on this computer", body["response"].replace("Everything stays", "stays"))
        self.assertIn("turned off", body["web_warning"])
        w.search.assert_not_called()
        m.save.assert_not_called()

    def test_no_results(self):
        with Mocks() as m, Web(results=[]):
            body = self.ask("How much does the iPhone 15 cost?", m).json()
        self.assertIn("didn't find anything", body["response"])
        self.assertIsNone(body["web_warning"])
        self.assertIsNone(body["confidence"])

    def test_ordinary_questions_do_not_search(self):
        with Mocks(chat_answer="Paris.") as m, Web() as w:
            body = self.ask("What is the capital of France?", m).json()
        self.assertEqual(body["route"], "text")
        w.search.assert_not_called()

    def test_plain_json_respond_can_look_things_up_too(self):
        with Mocks() as m, Web():
            response = TestClient(main.app).post(
                "/api/respond",
                json={"transcript": "How much does the Sony WH-1000XM5 cost?", "session_id": SESSION},
            )
        self.assertIn("Back Market lists it", response.json()["response"])
        self.assertEqual(set(response.json()), {"response", "memory_warning"})

    def test_preview_says_no_vision_model_and_names_the_route(self):
        with Mocks(), Web():
            body = TestClient(main.app).post(
                "/api/respond/route",
                json={"transcript": "How much does the Sony WH-1000XM5 cost?", "has_image": True, "detections": SCENE},
            ).json()
        self.assertEqual(body["route"], "web")
        self.assertFalse(body["uses_vision_model"])

    def test_streamed_lookup(self):
        with Mocks() as m, Web():
            response = TestClient(main.app).post(
                "/api/respond/vision/stream",
                data={"transcript": "How much does the Sony WH-1000XM5 cost?", "session_id": SESSION},
                files={"_": (None, "")},
            )
        events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        self.assertEqual([e["type"] for e in events], ["delta", "done"])
        self.assertEqual(events[0]["text"], events[1]["response"])
        self.assertEqual(events[1]["route"], "web")
        self.assertEqual(len(events[1]["sources"]), 3)
        m.chat.assert_not_called()

    def test_sources_only_contain_web_links(self):
        with Mocks() as m, Web():
            body = self.ask("How much does the Sony WH-1000XM5 cost?", m).json()
        for source in body["sources"]:
            self.assertRegex(source["url"], r"^https?://")
            self.assertEqual(set(source), {"title", "url", "site"})


if __name__ == "__main__":
    unittest.main()
