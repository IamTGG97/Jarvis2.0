# Jarvis 2.0: final demo script (about 8 minutes)

Rehearse this exactly as written. Change it only if something breaks.
Timings marked "typical" are from this laptop under normal memory conditions;
update them after your rehearsal.

## Setup (15 minutes before)

1. Restart the laptop, then open **nothing** except VS Code and one browser
   window. Free RAM decides how fast Jarvis is.
2. Start Ollama, then the backend and frontend (see `docs/REAL-DEVICE-TEST.md`).
3. Open the app in Chrome or Edge, allow camera and mic, and check the speaker
   button is **not** greyed out and shows sound on.
4. **Warm up**, because the first run of each model is slow. Press the mic and ask
   "What do you see?" and then "What is the capital of France?". Wait for both
   to finish and be spoken. Then open the conversation menu and **start a new
   conversation** so the demo starts clean.
5. Put these on the desk, in view: your phone, a cup, a bottle. Sit about 50 cm
   from the camera with the light in front of you, not behind.
6. Close the laptop lid for nothing; set Windows sleep to Never and plug in.

## The demo

### 1. Say what it is (30 s)
"Jarvis is a voice assistant with a camera that runs entirely on this laptop. No
cloud AI. Speech recognition, object detection, memory and the language model are
all local."

### 2. Voice, streaming and spoken answers (1 min)
- Press the mic. Point at the ring: "It grows with my voice."
- Say: **"Tell me one fun fact."**
- Point out: words appear as they're written, and it starts speaking before it
  has finished the answer. The highlighted sentence is the one being spoken.
- Press the mic mid-answer to show it stops immediately.

*If the answer is slow to start:* "It's loading the language model onto this
small laptop; that's the cost of running locally." Keep talking; don't wait
silently.

### 3. Seeing: object detection (2 min)
- Say: **"What do you see?"** Boxes appear on the phone, cup, bottle and you.
- Say: **"How many people are here?"**
- Say: **"Do you see a phone?"** then **"Do you see a dog?"** (it says no).
- Point out the tag under the answer ("Looked at camera") and that a person is
  only ever "present", never identified.

*If a box is missing:* move the object closer, face it toward the camera, and
ask again. Don't blame the camera; say detection is a small model chosen to run
fast locally.

### 4. Memory (2 min)
- Say: **"My favorite team is the Chicago Bulls."**
- Say: **"What is the capital of France?"** (an unrelated question in between)
- Say: **"Which team do I root for?"** It recalls the Bulls even though the
  words differ. Mention: keyword search plus meaning-based search; reworded
  questions went from 8% to 85% correct in testing.
- Open the conversation menu, start a **New conversation**, and ask the team
  question again. It says you haven't mentioned it. "Each conversation has its
  own memory and I can delete it."

### 5. Honesty (30 s)
- Say: **"What is on my left wrist?"** or another thing the detector can't
  know. Jarvis should say it can't tell instead of inventing something. Without
  the camera data it says "I can't see anything right now" rather than guessing.

*Do not ask color, text or brand questions* ("What color is the cup?"). They go
to a small vision model that takes minutes here and often fails; if asked, say
that is the next step on better hardware.

### 6. Close (1 min)
Show the measured results slide: tests (210+ backend, 54 frontend), memory
recall 57% to 89%, microphone speech detection 0 missed utterances at 1/16 mic
volume (36 of 48 missed before), detection about 0.15 s per frame.

## If something goes wrong

| Problem | Do this |
|---|---|
| Jarvis doesn't hear you | Move closer, raise input volume in Windows Sound settings, press the mic again |
| An answer takes more than a minute | Say it's the local model on a small laptop, then ask a camera question instead (those answer in seconds) |
| The mic is stuck on "Transcribing" | Reload the page (the conversation is saved) and continue |
| Spoken voice is silent | Unmute with the speaker button; the text still streams, so carry on |
| "Ollama is not running" | Open Ollama from the Start menu, then ask again |
| Nothing works | Show the recorded backup: record a screen capture of a good run beforehand |

## Before the real demo
- [ ] Do a full rehearsal with a friend watching, using this script word for word.
- [ ] Record a screen capture of a good run as a backup.
- [ ] Update the timing note at the top with what you actually saw.
