# Speech recognition evaluation (2026-11-26/27)

Measured with `backend/eval_transcription.py` on the project laptop (2-core
AMD Athlon 3150U, CPU only, int8).

## Method

- 12 phrases people say to Jarvis (wake word, objects, memory facts, names,
  numbers) spoken by 2 Windows voices at 2 speeds = 48 recordings.
- Each recording is degraded the way a laptop mic degrades speech:

  | Condition | What it simulates |
  |---|---|
  | clean | no degradation |
  | quiet | 8% volume + light noise (SNR 20 dB) |
  | noisy | full volume, SNR 8 dB |
  | very_quiet | 1.5% volume + noise (SNR 12 dB) |
  | very_noisy | SNR 2 dB |
  | room | 30% volume, synthetic echo (about 0.4 s decay) + noise (SNR 10 dB) |

- Score: word error rate (WER) = word edits / words spoken (numbers normalized,
  punctuation and case ignored). Latency is the median time to transcribe one
  utterance.

**Limit:** synthetic voices are cleaner and more regular than a person on a
real microphone, so absolute numbers are optimistic. Use them to compare
settings, then confirm with the real microphone (`docs/REAL-DEVICE-TEST.md`).

## Results (word error rate, lower is better)

| Setup | Mean | clean | quiet | noisy | very_quiet | very_noisy | room | Median s |
|---|---|---|---|---|---|---|---|---|
| tiny.en, beam 1, silence filter on (the old setting) | 4.0% | 0.3 | 0.5 | 2.3 | 1.3 | 7.7 | 11.9 | 1.4 |
| tiny.en, beam 1, filter off | 3.8% | 0.0 | 0.5 | 1.0 | 1.0 | 8.0 | 12.6 | 1.3 |
| tiny.en, beam 5, hint words, filter off | 2.9% | 0.0 | 0.0 | 1.0 | 0.8 | 7.0 | 8.5 | 1.3 |
| base.en, beam 1, filter off | 2.0% | 0.0 | 0.0 | 1.5 | 0.8 | 5.4 | 4.4 | 2.8 |
| **base.en, beam 5, hint words, filter off** | **1.9%** | 0.0 | 0.0 | 1.0 | 0.8 | 5.7 | 3.6 | 2.7 |
| base.en, beam 5, hint words, **filter on** (chosen) | 3.1%* | 0.0 | | | | 6.2 | 3.6 | 3.0 |

\* Only clean, very_noisy and room were run for this setup. On those same three
conditions the filter-off setup scores 3.1% as well (0.0, 5.7, 3.6) vs 3.3% with
the filter on: a difference of two words, within noise.

`small.en` was not run: it was stopped as too slow for this laptop (it would
need several times the `base.en` time per utterance).

## Decision

`WHISPER_MODEL=base.en`, beam 5, short hint prompt, silence filter **on**.

- About half the errors of the old setting overall, and about a third in an
  echoey room.
- About 1.4 s more per utterance, small next to the 5-60 s a language-model
  answer takes.
- The silence filter stays on because real recordings contain silence before
  and after speech, where Whisper is known to invent words; this was not
  measured because the test recordings are padded with only 0.5 s of silence.
  Turn it off with `WHISPER_VAD_FILTER=off` if real-mic testing shows it clipping
  words.
- All settings are environment variables (see `.env.example`), so going back
  to `tiny.en` (`WHISPER_MODEL=tiny.en`) needs no code change.
