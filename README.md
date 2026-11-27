# Jarvis2.0

Local-first capstone demo: a browser camera preview, microphone capture with
voice-activity detection, local speech-to-text, and a local AI response.
Audio and transcript requests stay on this computer; no paid API key is used.

## One-time setup

1. Make sure PostgreSQL is installed and running. Create a dedicated local
   database user and database. In PowerShell, connect with the PostgreSQL
   administrator account (the password is entered at a hidden prompt):

   ```powershell
   & 'C:\Program Files\PostgreSQL\18\bin\psql.exe' -h 127.0.0.1 -U postgres -d postgres -W
   ```

   At the `psql` prompt, run:

   ```sql
   CREATE ROLE jarvis_app WITH LOGIN;
   \password jarvis_app
   CREATE DATABASE jarvis2 OWNER jarvis_app;
   \q
   ```

   `\password` prompts for the new app user's password without putting it in
   the SQL command or shell history.

2. Copy `.env.example` to `.env` and set `DB_PASSWORD` to the password you just
   created. Keep `.env` private; Git ignores it. The backend creates its
   conversation tables and indexes on startup.

3. Install [Ollama](https://ollama.com/download) and download the small chat
   model and the embedding model used for semantic memory search:

   ```powershell
   ollama pull qwen2.5:1.5b
   ollama pull nomic-embed-text
   ```

4. Install the Python backend dependencies:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   ```

   The first transcription downloads the `tiny.en` speech model automatically.
   That one-time download requires an internet connection; subsequent
   transcription runs locally.

5. Download the object detection model (YOLOX-Tiny, Apache-2.0, about 20 MB).
   The script verifies the SHA-256 checksum and saves it to the git-ignored
   `backend\models\` folder:

   ```powershell
   .\.venv\Scripts\python.exe backend\download_vision_model.py
   ```

No paid API key is required. The first transcription downloads the `tiny.en`
speech model automatically; that one-time download requires an internet
connection.

## Run the demo

Start FastAPI in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Start the frontend in another:

```powershell
npm run dev
```

Open the localhost URL printed by Vite and allow camera/microphone access.
Press the microphone button, speak, and pause. After silence is detected, the
recorded batch is transcribed locally and sent, together with the camera frame
captured at the press and its detections, to `/api/respond/vision`, which
answers from the object detector, the local vision model, or Ollama with
conversation memory (see below).
Completed transcripts and responses are saved in PostgreSQL for the current
conversation. Jarvis includes up to three recent turns and up to three relevant
earlier turns as context for its next response. Audio and camera images are not
stored.

### Microphone and speech detection

The mic ring grows with the sound it hears, so you can see Jarvis is hearing
you. Recording stops after about 1.6 s of silence once you have spoken. If no
speech is heard within 8 s, Jarvis says so instead of recording forever.

Speech detection (`src/vad.ts`) learns the room's background noise during the
first 0.3 s and counts speech as clearly louder than that, so a quiet laptop mic
works. (The old fixed threshold never heard 75% of recordings at a quarter of
normal mic volume; the adaptive one heard them all in the same simulation.)
The browser's noise suppression, echo cancellation and automatic gain control
are turned on. If Jarvis still can't hear you, check Windows **Settings ->
System -> Sound -> Input** and raise the input volume.

### Looking things up on the web

Questions that need the internet are answered from a web search, with the
sources shown as links under the answer and a "Searched the web" tag:

- **Prices:** "How much does the Sony WH-1000XM5 cost?", "What's the price of a
  PS5?"
- **Look up:** "Look up the Eiffel Tower", "Search for electric cars"
- **Winners, release dates, news:** "Who won the World Series in 2025?", "When
  does the Nintendo Switch 2 come out?", "Latest news about OpenAI"

Ordinary questions ("What is the capital of France?") still go to the local
language model. Saying "this" or "it" ("How much does this iPhone cost?") makes
Jarvis ask which product you mean, because it can't read a model off the camera.

How it works and what to expect:

- **Only the search words leave the computer**, sent to DuckDuckGo (no key, no
  account). Never audio, camera images, or the conversation. Set
  `WEB_SEARCH_ENABLED=off` to keep everything local.
- **No language model reads the web text.** The answer is quoted from the
  search result summaries, so nothing is made up, and it takes about 1-7 s.
- **Prices come from result summaries only.** Store pages block automated
  visits, so only about a third of searches show a price. Jarvis skips old
  prices, ranges, discounts and monthly plans, names the site for each price,
  and says that prices vary by seller, condition and storage. If no price shows
  up it says so instead of guessing.
- **Searches are spaced at least 6 s apart** and cached for 10 minutes,
  because DuckDuckGo blocks quick bursts. If it does block, Jarvis says so and
  waits 90 seconds before trying again. A failed search is not saved to
  memory.
- Wikipedia's own API was tried and dropped (it requires contact details in
  the request); Wikipedia pages still appear in the search results and are
  preferred for "look up" questions.

### Streaming answers and spoken replies

Answers appear word by word as the model writes them (`POST
/api/respond/vision/stream`, newline-delimited JSON: `delta` pieces, then one
`done` event with the full structured answer, or an `error` event). Jarvis speaks
each sentence as soon as it is finished, using a **voice installed on this
computer** (browser speech synthesis; online "cloud" voices are skipped so the
text never leaves the machine). The sentence being spoken is highlighted. Use the
speaker button next to the mic to mute; your choice is remembered. Pressing the
mic interrupts Jarvis. If no local English voice is installed the button is
disabled and replies stay text only. Use Chrome or Edge; install an English
voice under **Settings -> Time & language -> Speech** if there is none.

To override defaults, set `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `WHISPER_MODEL`
in `.env`. The default chat model is intentionally small for computers with limited
memory; response quality and speed depend on the machine. For a lower-memory
fallback, install `qwen2.5:0.5b` and set `OLLAMA_MODEL=qwen2.5:0.5b`. See
`.env.example` for every optional setting.

### Conversation memory

- **Search:** relevant earlier turns are found with PostgreSQL full-text
  keyword search fused with local `nomic-embed-text` embeddings (meaning-based
  search), so "Which squad do I root for?" finds "My favorite basketball team
  is the Chicago Bulls." Set `MEMORY_EMBEDDINGS=off` for keyword-only search.
  If the embedding model is unavailable, Jarvis falls back to keyword search and
  shows a warning under its answer.
- **Speed:** a turn is saved as soon as the answer is done, and its embedding is
  computed in the background, which makes each answer finish about 2-3 s sooner
  on a 2-core laptop. The newest turns are still found right away (they are
  always included as recent turns). A failure in the background step shows up
  as a warning with the next answer. Set `MEMORY_EMBED_IN_BACKGROUND=off` to
  embed before finishing (useful for memory evaluations).
- **Existing turns:** turns saved before embeddings existed (or while the
  embedding model was down) can be embedded with:

  ```powershell
  .\.venv\Scripts\python.exe backend\backfill_embeddings.py
  ```

- **Conversations:** the menu button (top right) lists conversations and lets
  you start a new one, switch, or delete one (with a confirmation step).
- **Retention:** set `MEMORY_RETENTION_DAYS=30` (for example) to delete
  conversations idle for that many days. It is off by default.
- **No accounts:** there is no login. Anyone who can reach the backend can read
  and delete every conversation, so run it only on your own machine.
- **Evaluation:** `.\.venv\Scripts\python.exe backend\eval_memory.py` measures
  recall on a seeded test conversation (add `--e2e` to also grade real Ollama
  answers, `--mode keyword` to compare against keyword-only search). It deletes
  its test rows when done.

### Object detection

`POST /api/detect` accepts one JPEG or PNG image (multipart field `file`, up to
5 MB) and returns COCO object labels, confidences, and boxes normalized to 0-1,
plus `person_present`. It runs locally with YOLOX-Tiny on `onnxruntime`, about
0.15 s per image on a 2-core laptop. Person detection is presence-only (no face
recognition), and images are decoded in memory and never saved. Settings:
`VISION_MODEL` (`yolox_tiny` or the lighter `yolox_nano`), `VISION_CONFIDENCE`,
`VISION_THREADS`, `VISION_KEEP_LOADED`. Try it with the backend running:

```powershell
curl.exe -F "file=@backend/test_data/office_public_domain.jpg;type=image/jpeg" http://127.0.0.1:8000/api/detect
.\.venv\Scripts\python.exe backend\bench_vision.py
```

When you press the microphone button, the app captures one camera frame and
sends it (as a JPEG, in memory) to `/api/detect` while it is already listening.
Boxes and labels are drawn over the camera view for a few seconds, and a small
"Seen: ..." summary with a person indicator appears at the top. If detection
fails, a short note appears there instead and the voice flow carries on.

### Answering questions about the camera frame

`POST /api/respond/vision` takes `multipart/form-data` with `transcript`,
`session_id`, and optionally `detections` (the `/api/detect` JSON) and `file`
(the JPEG/PNG frame, up to 5 MB, kept in memory only). A keyword router picks
one route per question:

- `text`: no vision needed, the normal memory + qwen answer.
- `detections`: "what do you see", "how many people", "is there a cup",
  "where is my bottle". These are answered straight from the detector in
  milliseconds, with weak detections (under 0.5) phrased as "might be".
- `vlm`: color, text/brand, comparison, "what is this". The frame (cropped to
  the object when one is named) goes to a local vision-language model
  (`VLM_MODEL`, default `moondream`, Apache-2.0). **This is off by default**
  (`VLM_ENABLED=off`): on this laptop it took minutes and was mostly wrong, so
  those questions get an instant honest answer instead ("I can't read colors,
  text, brands or fine details on this computer yet, because the close-look
  vision model is turned off", plus what the detector can see). Set
  `VLM_ENABLED=on` in `.env` to use it, e.g. on a stronger computer.
- `no_vision`: a visual question arrived without a frame, so Jarvis says it
  can't see.

The reply is `{"response", "memory_warning", "route", "used_vision",
"objects_referenced", "confidence", "reason", "vision_warning", "latency_ms"}`.
Only the text of the turn is saved. Settings: `VLM_MODEL`, `VLM_KEEP_ALIVE`,
`VLM_TIMEOUT_SECONDS`, `VLM_MAX_IMAGE_EDGE`, `VLM_NUM_PREDICT`. On this 2-core,
5.9 GB laptop the VLM route is slow and unreliable (see
`docs/overnight/phase4-vlm-benchmark.md`), and Jarvis says so when it fails.

```powershell
curl.exe -F "transcript=How many people are here?" -F "session_id=00000000-0000-4000-8000-000000000001" -F "file=@backend/test_data/office_public_domain.jpg;type=image/jpeg" http://127.0.0.1:8000/api/respond/vision
.\.venv\Scripts\python.exe backend\eval_router.py
.\.venv\Scripts\python.exe backend\bench_vlm.py --models moondream
```

(The curl example saves a turn under that session id. Delete it afterwards
from the conversation menu or with `curl.exe -X DELETE
http://127.0.0.1:8000/api/sessions/00000000-0000-4000-8000-000000000001`.)

**In the app**, every question goes to `/api/respond/vision` with the frame and
detections from the mic press. Under the answer a small tag says where it came
from: "Looked at camera" (detector), "Looked closely" (vision model), "From
memory" (qwen, no camera needed), "Camera, detector only" (the vision model
failed), or "No camera data". Hover it for details. The objects the answer
used are outlined in yellow over the video (dashed with "?" when the detector
was unsure). The app first asks `POST /api/respond/route` (no model runs) which
route the question will take, so it can say **"Looking closely at the
camera…"** with a timer only when the slow vision model is really used; that
can take minutes on a small laptop. A **Stop waiting** button stops waiting in
the browser (the backend may still finish and save the turn). Detector and
vision-model warnings appear in small amber text.

End-to-end check against the real backend, PostgreSQL and Ollama (sends the
test photo with questions for every route plus memory follow-ups, prints
pass/fail and latency, and deletes its test conversation):

```powershell
.\.venv\Scripts\python.exe backend\e2e_check.py            # default: the vision model is off
.\.venv\Scripts\python.exe backend\e2e_check.py --vlm-on   # backend started with VLM_ENABLED=on; can take minutes
```

Frontend helper tests (box math for the mirrored `object-fit: cover` video,
summary text, the vision answer client, route tags, waiting text, API errors)
run without extra packages:

```powershell
$env:OPENSSL_CONF = ''
npm run test:frontend
```

Run backend tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py" -v
```
