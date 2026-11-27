"""Repeatable transcription accuracy/latency evaluation for Jarvis 2.0.

Generates spoken fixtures locally with the Windows speech synthesizer (SAPI),
degrades them the way a laptop mic does (quiet input, background noise), and
measures word error rate (WER) and latency for several Faster-Whisper settings.

Run from the repo root:

    .\\.venv\\Scripts\\python.exe backend\\eval_transcription.py
    .\\.venv\\Scripts\\python.exe backend\\eval_transcription.py --configs tiny-b1 base-b5-prompt

Fixtures are cached in ``backend/eval_audio/`` (git-ignored). Results print as
a table and are written to ``docs/eval/transcription-<timestamp>.json``.

Limits: synthetic voices are cleaner and more regular than a real person on a
real mic, so absolute WER is optimistic. Use the numbers to compare settings,
then confirm with the real microphone.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "eval_audio"
RESULTS_DIR = ROOT.parent / "docs" / "eval"
SAMPLE_RATE = 16_000

# Things people actually say to Jarvis: names, the wake word, objects,
# memory facts, and general questions.
PHRASES = [
    "Hey Jarvis, what do you see on my desk?",
    "How many people are in the room right now?",
    "Do you see a phone in my hand?",
    "My favorite team is the Chicago Bulls.",
    "Which team did I say I root for?",
    "I drink black coffee every morning before class.",
    "What is the capital of France?",
    "Remind me what my sister's name is.",
    "Is there a water bottle next to the laptop?",
    "Jarvis, describe what I am holding.",
    "My dog is named Biscuit and he is three years old.",
    "What did I tell you about my car yesterday?",
]
VOICES = ["Microsoft David Desktop", "Microsoft Zira Desktop"]
RATES = {"normal": 0, "fast": 2}

# How a laptop mic degrades speech. gain scales the signal; snr_db adds
# white noise at that signal-to-noise ratio (None = no noise).
CONDITIONS = {
    "clean": {"gain": 1.0, "snr_db": None},
    "quiet": {"gain": 0.08, "snr_db": 20},
    "noisy": {"gain": 1.0, "snr_db": 8},
    "very_quiet": {"gain": 0.015, "snr_db": 12},
    "very_noisy": {"gain": 1.0, "snr_db": 2},
    "room": {"gain": 0.3, "snr_db": 10, "reverb": True},
}

INITIAL_PROMPT = "Jarvis, a voice assistant with a camera."


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    beam_size: int
    vad_filter: bool
    initial_prompt: str | None = None


CONFIGS = {
    c.name: c
    for c in [
        Config("tiny-b1", "tiny.en", 1, True),  # the original setting
        Config("tiny-b1-novad", "tiny.en", 1, False),
        Config("tiny-b5-prompt", "tiny.en", 5, False, INITIAL_PROMPT),
        Config("base-b1-novad", "base.en", 1, False),
        Config("base-b5-prompt", "base.en", 5, False, INITIAL_PROMPT),
        Config("base-b5-prompt-vad", "base.en", 5, True, INITIAL_PROMPT),
        Config("small-b5-prompt", "small.en", 5, False, INITIAL_PROMPT),
    ]
}

NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
}


def normalize(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [NUMBER_WORDS.get(word, word) for word in text.split()]


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edit distance in words, reference length)."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_word != hyp_word),
            ))
        previous = current
    return previous[-1], len(ref)


def _synthesize(text: str, voice: str, rate: int, path: Path) -> None:
    # Text is passed through an environment variable, not interpolated into
    # the PowerShell command.
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$s.SelectVoice($env:JARVIS_VOICE); $s.Rate = [int]$env:JARVIS_RATE;"
        "$s.SetOutputToWaveFile($env:JARVIS_OUT); $s.Speak($env:JARVIS_TEXT); $s.Dispose()"
    )
    env = {
        **__import__("os").environ,
        "JARVIS_VOICE": voice, "JARVIS_RATE": str(rate),
        "JARVIS_OUT": str(path), "JARVIS_TEXT": text,
    }
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        check=True, env=env, capture_output=True,
    )


def build_fixtures() -> list[dict]:
    from faster_whisper import decode_audio

    AUDIO_DIR.mkdir(exist_ok=True)
    fixtures = []
    for p_index, phrase in enumerate(PHRASES):
        for voice in VOICES:
            for rate_name, rate in RATES.items():
                short_voice = voice.split()[1].lower()
                path = AUDIO_DIR / f"p{p_index:02d}-{short_voice}-{rate_name}.wav"
                if not path.exists():
                    _synthesize(phrase, voice, rate, path)
                samples = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
                fixtures.append({
                    "id": path.stem, "text": phrase, "samples": samples,
                })
    return fixtures


def _room_reverb(samples: np.ndarray, seed: int) -> np.ndarray:
    # A simple synthetic room: exponentially decaying noise impulse response
    # (~0.4 s RT60), like a laptop mic an arm's length away in a bedroom.
    rng = np.random.default_rng(1000 + seed)
    length = int(0.4 * SAMPLE_RATE)
    decay = np.exp(-6.9 * np.arange(length) / length)
    impulse = rng.normal(0, 1, length) * decay
    impulse[0] = 1.0
    impulse /= np.sqrt(np.sum(impulse ** 2))
    wet = np.convolve(samples, impulse)[: len(samples)]
    return wet.astype(np.float32)


def degrade(
    samples: np.ndarray, gain: float, snr_db: float | None, seed: int, reverb: bool = False
) -> np.ndarray:
    out = samples.astype(np.float32)
    if reverb:
        out = _room_reverb(out, seed)
    out = out * gain
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        signal_power = float(np.mean(out ** 2)) or 1e-12
        noise_power = signal_power / (10 ** (snr_db / 10))
        out = out + rng.normal(0, np.sqrt(noise_power), out.shape).astype(np.float32)
    # Half a second of silence on each side, like a real recording.
    pad = np.zeros(SAMPLE_RATE // 2, np.float32)
    return np.clip(np.concatenate([pad, out, pad]), -1.0, 1.0)


def run_config(config: Config, fixtures: list[dict], conditions: list[str]) -> dict:
    from faster_whisper import WhisperModel

    load_start = time.perf_counter()
    model = WhisperModel(config.model, device="cpu", compute_type="int8")
    load_s = time.perf_counter() - load_start

    per_condition: dict[str, dict] = {}
    worst: list[dict] = []
    for cond_name in conditions:
        cond = CONDITIONS[cond_name]
        errors = words = 0
        latencies = []
        for index, fixture in enumerate(fixtures):
            audio = degrade(
                fixture["samples"], cond["gain"], cond["snr_db"], seed=index,
                reverb=cond.get("reverb", False),
            )
            start = time.perf_counter()
            segments, _ = model.transcribe(
                audio,
                language="en",
                beam_size=config.beam_size,
                vad_filter=config.vad_filter,
                initial_prompt=config.initial_prompt,
                condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            latencies.append(time.perf_counter() - start)
            e, n = word_errors(fixture["text"], text)
            errors += e
            words += n
            if e:
                worst.append({"condition": cond_name, "id": fixture["id"],
                              "expected": fixture["text"], "heard": text, "errors": e})
        per_condition[cond_name] = {
            "wer": round(errors / words, 3),
            "median_s": round(float(np.median(latencies)), 2),
        }
    all_wer = round(float(np.mean([c["wer"] for c in per_condition.values()])), 3)
    worst.sort(key=lambda item: -item["errors"])
    return {
        "config": config.__dict__, "load_s": round(load_s, 1),
        "mean_wer": all_wer, "conditions": per_condition, "worst": worst[:8],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS),
                        help="only these audio conditions (default: all)")
    args = parser.parse_args()

    fixtures = build_fixtures()
    print(f"{len(fixtures)} fixtures x {len(args.conditions)} conditions", flush=True)
    results = []
    for name in args.configs:
        result = run_config(CONFIGS[name], fixtures, args.conditions)
        results.append(result)
        conds = "  ".join(
            f"{c}: WER {v['wer']:.1%} ({v['median_s']:.2f}s)" for c, v in result["conditions"].items()
        )
        print(f"{name:16} mean WER {result['mean_wer']:.1%} | load {result['load_s']}s | {conds}",
              flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"transcription-{datetime.now():%Y%m%d-%H%M}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
