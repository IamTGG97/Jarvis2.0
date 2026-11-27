"""End-to-end check of the question pipeline against the REAL local services.

Needs a running backend (uvicorn), PostgreSQL, Ollama (qwen2.5:1.5b,
nomic-embed-text, moondream) and the detector weights. It sends the public-domain
office photo (backend/test_data) with spoken-style questions, covers every
route plus memory follow-ups, prints pass/fail and latency per case, and
deletes its test conversation afterwards (also before starting, in case an
earlier run was interrupted).

    .\\.venv\\Scripts\\python.exe backend\\e2e_check.py            # default: the vision model is off
    .\\.venv\\Scripts\\python.exe backend\\e2e_check.py --vlm-on   # backend started with VLM_ENABLED=on (can take minutes)
    .\\.venv\\Scripts\\python.exe backend\\e2e_check.py --out results.json

Nothing is written except the text turns of the test session, which are
deleted at the end. Images are sent from memory and never saved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import httpx

PHOTO = Path(__file__).resolve().parent / "test_data" / "office_public_domain.jpg"
SESSION = "6a0c1d7e-3b52-4c1e-9f7a-0000000e2e01"
VLM_TIMEOUT = 480.0  # two moondream attempts of up to 180 s each, plus loading
DEFAULT_TIMEOUT = 240.0


@dataclass
class Result:
    name: str
    passed: bool
    route: str | None
    expected_route: str
    preview_route: str | None
    seconds: float
    server_ms: int | None
    answer: str
    notes: list[str] = field(default_factory=list)


def contains_any(*words: str) -> Callable[[str], str | None]:
    def check(answer: str) -> str | None:
        lowered = answer.lower()
        return None if any(w in lowered for w in words) else f"answer lacks any of {words}"
    return check


class Runner:
    def __init__(self, base: str, photo: bytes) -> None:
        self.base = base.rstrip("/")
        self.photo = photo
        self.client = httpx.Client(timeout=DEFAULT_TIMEOUT)
        self.results: list[Result] = []
        self.detections: dict | None = None

    def detect(self) -> dict:
        started = time.perf_counter()
        response = self.client.post(f"{self.base}/api/detect",
                                    files={"file": ("frame.jpg", self.photo, "image/jpeg")})
        response.raise_for_status()
        result = response.json()
        print(f"detect: {len(result['detections'])} objects in {time.perf_counter() - started:.2f} s "
              f"(model {result['inference_ms']:.0f} ms)")
        return result

    def preview(self, transcript: str, frame: bool, detections: dict | None) -> str | None:
        try:
            response = self.client.post(f"{self.base}/api/respond/route", json={
                "transcript": transcript, "has_image": frame, "detections": detections})
            return response.json().get("route") if response.status_code == 200 else None
        except httpx.HTTPError:
            return None

    def ask(
        self,
        name: str,
        transcript: str,
        expected_route: str | set[str],
        *,
        frame: bool = True,
        send_detections: bool = True,
        check: Callable[[str], str | None] | None = None,
        extra: Callable[[dict], str | None] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> Result:
        expected = {expected_route} if isinstance(expected_route, str) else expected_route
        detections = self.detections if send_detections else None
        preview = self.preview(transcript, frame, detections)
        data = {"transcript": transcript, "session_id": SESSION}
        if detections is not None:
            data["detections"] = json.dumps(detections)
        files = {"file": ("frame.jpg", self.photo, "image/jpeg")} if frame else {"_": (None, "")}
        print(f"\n> {name}: {transcript!r} (frame={frame}, detections={detections is not None})", flush=True)
        started = time.perf_counter()
        notes: list[str] = []
        body: dict = {}
        try:
            response = self.client.post(f"{self.base}/api/respond/vision", data=data, files=files,
                                        timeout=timeout)
            seconds = time.perf_counter() - started
            body = response.json()
            if response.status_code != 200:
                notes.append(f"HTTP {response.status_code}: {body.get('detail')}")
        except httpx.HTTPError as error:
            seconds = time.perf_counter() - started
            notes.append(f"request failed: {type(error).__name__}: {error}")
        route = body.get("route")
        answer = body.get("response", "")
        if route not in expected:
            notes.append(f"route {route!r}, expected {sorted(expected)}")
        if preview is not None and route is not None and preview != route:
            # Not a failure by itself: the VLM fallback keeps route "vlm", but
            # an escalated detection answer can come back as "detections".
            notes.append(f"preview said {preview!r}")
        if answer and check:
            problem = check(answer)
            if problem:
                notes.append(problem)
        if body and extra:
            problem = extra(body)
            if problem:
                notes.append(problem)
        failed = [n for n in notes if not n.startswith("preview said") and not n.startswith("info:")]
        result = Result(name, bool(body) and not failed, route, "/".join(sorted(expected)), preview,
                        round(seconds, 1), body.get("latency_ms"), answer, notes)
        status = "PASS" if result.passed else "FAIL"
        print(f"  {status} route={route} conf={body.get('confidence')} {seconds:.1f} s "
              f"(server {body.get('latency_ms')} ms)")
        print(f"  answer: {answer}")
        for key in ("vision_warning", "memory_warning"):
            if body.get(key):
                print(f"  {key}: {body[key]}")
        for note in notes:
            print(f"  note: {note}")
        self.results.append(result)
        return result

    def ask_stream(
        self,
        name: str,
        transcript: str,
        expected_route: str,
        *,
        check: Callable[[str], str | None] | None = None,
        max_first_word_s: float | None = None,
    ) -> Result:
        """POST to /api/respond/vision/stream (what the app uses). Checks the
        NDJSON protocol (deltas, then one done event whose text matches the
        deltas) and records the time until the first word arrived."""
        print(f"\n> {name} [stream]: {transcript!r}", flush=True)
        data = {"transcript": transcript, "session_id": SESSION, "detections": json.dumps(self.detections)}
        files = {"file": ("frame.jpg", self.photo, "image/jpeg")}
        started = time.perf_counter()
        first_word_s: float | None = None
        deltas: list[str] = []
        final: dict = {}
        notes: list[str] = []
        try:
            with self.client.stream("POST", f"{self.base}/api/respond/vision/stream", data=data,
                                    files=files, timeout=DEFAULT_TIMEOUT) as response:
                if response.status_code != 200:
                    notes.append(f"HTTP {response.status_code}")
                else:
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        event = json.loads(line)
                        if event["type"] == "delta":
                            if first_word_s is None:
                                first_word_s = time.perf_counter() - started
                            deltas.append(event["text"])
                        elif event["type"] == "done":
                            final = event
                        elif event["type"] == "error":
                            notes.append(f"error event {event.get('status')}: {event.get('detail')}")
        except (httpx.HTTPError, ValueError) as error:
            notes.append(f"stream failed: {type(error).__name__}: {error}")
        seconds = time.perf_counter() - started
        answer = final.get("response", "")
        if not final:
            notes.append("no done event")
        else:
            if "".join(deltas).strip() != answer.strip():
                notes.append("streamed text differs from the final answer")
            if final.get("route") != expected_route:
                notes.append(f"route {final.get('route')!r}, expected {expected_route!r}")
            if check and (problem := check(answer)):
                notes.append(problem)
        if max_first_word_s is not None and first_word_s is not None and first_word_s > max_first_word_s:
            notes.append(f"first word after {first_word_s:.1f} s (limit {max_first_word_s} s)")
        result = Result(f"{name}-stream", bool(final) and not notes, final.get("route"), expected_route,
                        None, round(seconds, 1), final.get("latency_ms"), answer, notes)
        first = f"{first_word_s:.1f} s" if first_word_s is not None else "never"
        print(f"  {'PASS' if result.passed else 'FAIL'} first word {first}, finished {seconds:.1f} s, "
              f"{len(deltas)} piece(s)")
        print(f"  answer: {answer}")
        for note in notes:
            print(f"  note: {note}")
        self.results.append(result)
        return result

    def respond_json(self, transcript: str) -> Result:
        print(f"\n> /api/respond (JSON, backward compatible): {transcript!r}", flush=True)
        started = time.perf_counter()
        response = self.client.post(f"{self.base}/api/respond",
                                    json={"transcript": transcript, "session_id": SESSION})
        seconds = time.perf_counter() - started
        body = response.json()
        notes = []
        if response.status_code != 200:
            notes.append(f"HTTP {response.status_code}: {body.get('detail')}")
        elif set(body) != {"response", "memory_warning"}:
            notes.append(f"keys changed: {sorted(body)}")
        result = Result("respond-json-compat", not notes, None, "(json)", None, round(seconds, 1), None,
                        body.get("response", ""), notes)
        print(f"  {'PASS' if result.passed else 'FAIL'} {seconds:.1f} s keys={sorted(body)}")
        print(f"  answer: {result.answer}")
        self.results.append(result)
        return result

    def cleanup(self) -> None:
        response = self.client.delete(f"{self.base}/api/sessions/{SESSION}")
        if response.status_code not in (204, 404):
            print(f"WARNING: could not delete test session {SESSION}: HTTP {response.status_code}")


def fallback_is_labeled(body: dict) -> str | None:
    """A VLM answer passes when it answered (medium) or when the failure is
    labeled honestly (low confidence + vision_warning + says it failed)."""
    if body.get("confidence") == "medium" and not body.get("vision_warning"):
        return None
    if body.get("confidence") == "low" and body.get("vision_warning") and "failed" in body.get("response", ""):
        return "info: VLM failed; labeled detector fallback"
    return "VLM answer neither answered nor labeled its failure"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--vlm-on", action="store_true",
                        help="the backend runs with VLM_ENABLED=on: test the (slow) vision-model case "
                             "instead of the default 'vision model is off' case")
    parser.add_argument("--out", help="write the results as JSON here")
    args = parser.parse_args()

    runner = Runner(args.base, PHOTO.read_bytes())
    try:
        runner.client.get(f"{runner.base}/api/health").raise_for_status()
    except httpx.HTTPError as error:
        print(f"Backend not reachable at {runner.base}: {error}")
        return 2
    runner.cleanup()
    started = time.perf_counter()
    try:
        runner.detections = runner.detect()

        # detections route (the browser sends the frame and its detections)
        runner.ask("detections-count", "How many people are here?", "detections",
                   check=contains_any("three people", "3 people"))
        runner.ask("detections-where", "Where is the bottle?", "detections",
                   check=contains_any("side of the screen", "of the screen"),
                   extra=lambda b: None if b["objects_referenced"] else "no objects_referenced")
        runner.ask("detections-list", "What do you see?", "detections", check=contains_any("laptop"))
        runner.ask("detections-absent", "Do you see a dog?", "detections", check=contains_any("don't see"))
        runner.ask("detections-server-detector", "Can you see me?", "detections", send_detections=False,
                   check=contains_any("person", "people"))
        # text route with a frame attached; must not invent what it sees
        runner.ask("text-general", "What is the capital of France?", "text", check=contains_any("paris"))
        # no camera data at all
        runner.ask("no-vision", "What do you see?", "no_vision", frame=False, send_detections=False,
                   check=contains_any("can't see"))
        # memory: a fact, then a paraphrased follow-up with a frame attached
        runner.ask("memory-tell", "My favorite drink is mango lassi.", "remember",
                   check=contains_any("mango lassi"),
                   extra=lambda b: "claims it was said before" if any(
                       w in b["response"].lower() for w in ("mentioned", "told me", "before", "again")
                   ) else None)
        runner.ask("memory-recall", "What is my favorite drink?", "text", check=contains_any("mango"))
        # memory of an earlier vision answer
        runner.ask("memory-of-vision", "Where did you say the bottle was?", "text",
                   check=contains_any("right", "screen"))
        runner.respond_json("What did I tell you my favorite drink was?")
        # web lookups (real internet; searches are spaced 6 s apart by the backend)
        def has_sources(body: dict) -> str | None:
            sources = body.get("sources") or []
            if not sources:
                return "no sources"
            if any(not str(s.get("url", "")).startswith(("http://", "https://")) for s in sources):
                return "a source is not a web link"
            return None

        runner.ask("web-price", "How much does the Sony WH-1000XM5 cost?", "web",
                   frame=False, send_detections=False,
                   check=contains_any("$", "none of the results showed a clear price"),
                   extra=has_sources)
        runner.ask("web-lookup", "Look up the Eiffel Tower", "web", frame=False, send_detections=False,
                   check=contains_any("according to"), extra=has_sources)
        runner.ask("web-needs-item", "How much does this iPhone cost?", "web", frame=False,
                   send_detections=False, check=contains_any("which one do you mean"))
        # streamed answers, as the app requests them (Phase 6)
        runner.ask_stream("detections", "How many people are here?", "detections",
                          check=contains_any("three people", "3 people"))
        runner.ask_stream("text", "Which drink do I like the most?", "text", check=contains_any("mango"))
        if args.vlm_on:
            # The server must run with VLM_ENABLED=on; this can take minutes.
            runner.ask("vlm-color", "What color is the bottle?", "vlm", extra=fallback_is_labeled,
                       timeout=VLM_TIMEOUT)
        else:
            # The default (VLM_ENABLED=off): an instant, honest answer, no waiting.
            runner.ask("vlm-off-color", "What color is the bottle?", "detections",
                       check=contains_any("turned off"),
                       extra=lambda b: None if b["response"] and "red" not in b["response"].lower()
                       and "blue" not in b["response"].lower() else "invented a color")
    finally:
        runner.cleanup()
        total = time.perf_counter() - started

    print("\n| case | result | route (preview) | wall s | server ms |")
    print("|---|---|---|---|---|")
    for r in runner.results:
        print(f"| {r.name} | {'PASS' if r.passed else 'FAIL'} | {r.route} ({r.preview_route}) | "
              f"{r.seconds} | {r.server_ms} |")
    failed = [r for r in runner.results if not r.passed]
    print(f"\n{len(runner.results) - len(failed)}/{len(runner.results)} passed in {total:.0f} s; "
          f"test session {SESSION} deleted.")
    if args.out:
        Path(args.out).write_text(json.dumps([asdict(r) for r in runner.results], indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
