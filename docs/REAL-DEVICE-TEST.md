# Real-device test (about 15 minutes)

Everything here has only been tested with synthetic voices and a simulated
camera. This checklist is the part only you can do: your real microphone,
speakers, webcam, and room. Write down anything that fails and how it failed.

## Before you start

- Close Chrome tabs and other apps. Free RAM is the biggest speed factor on this
  laptop.
- Make sure Ollama is running and PostgreSQL is running (it starts with Windows).
- Use **Chrome or Edge**. Check you have a local English voice: Windows
  **Settings -> Time & language -> Speech -> Manage voices**.
- Start the app (two terminals in the project folder):

```powershell
# Terminal 1
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```
```powershell
# Terminal 2
$env:OPENSSL_CONF = ''
npm run dev
```

Open the printed `http://localhost:...` link and allow camera and microphone.

## 1. Microphone

| Do this | Expect | Result |
|---|---|---|
| Press the mic, say nothing, wait about 8 s | The mic stops and says it didn't hear anything | |
| Press the mic and watch the ring while you talk | The ring grows when you speak and shrinks when you stop | |
| Say "What is the capital of France?" at normal volume, 40-50 cm from the laptop | Transcript matches what you said; recording stops about 1.5 s after you finish | |
| Same question, quietly | Still heard (if not: raise the input volume in Windows Sound settings, then retry) | |
| Same question, with music or a fan on | Still heard; no early cut-off | |
| Say a longer sentence with a pause in the middle (about 1 s) | It does not cut you off at the pause | |
| Say "Hey Jarvis, my dog is named Biscuit." | Transcript includes "Biscuit" | |

Note any words it gets wrong. Names and unusual words are the usual problem.

## 2. Streaming and spoken replies

| Do this | Expect | Result |
|---|---|---|
| Ask "Tell me one fun fact." | Words appear one after another, not all at once | |
| Same | Jarvis starts speaking before the whole answer has appeared; the sentence being spoken is highlighted | |
| Press the mic while Jarvis is talking | Speech stops immediately and recording starts | |
| Click the speaker button (next to the mic) | The icon changes; Jarvis stays silent but the text still streams | |
| Reload the page | The mute choice is remembered | |
| Ask a camera question ("How many people are here?") | The answer is spoken too, after a few seconds | |

If the speaker button is greyed out, no local English voice is installed.

## 3. Camera and objects

Hold each object about 40-60 cm from the camera in normal room light, fully
visible, then press the mic and ask "What do you see?"

| Object | Seen? | Box in the right place? |
|---|---|---|
| Phone | | |
| Cup or mug | | |
| Bottle | | |
| Laptop or book | | |
| Yourself ("Person in view") | | |

Then: "Do you see a phone?" (with the phone out), and "Do you see a dog?" (it
should say it doesn't).

Try a dimmer room or a window behind you and note what changes.

## 4. Memory

1. Say "My favorite team is the Chicago Bulls."
2. Ask "What is the capital of France?"
3. Ask "Which team do I root for?" and expect the Bulls.
4. Open the conversation menu (top right), start a **New conversation**, and
   ask the same question. Jarvis should say you haven't mentioned it.
5. Switch back to the first conversation and ask again.
6. Delete the new conversation from the menu.

## 5. Things that should *not* happen

- Jarvis claims to see something that isn't there ("I can see your phone" with
  no phone).
- The page freezes or the mic gets stuck on "Transcribing" for more than a
  minute.
- Jarvis keeps talking after you press the mic.
- An error message you don't understand. Copy it exactly.

## Known slow spots (not bugs)

- Text and memory answers can take 20-60 s to *start* when RAM is low; this is
  the language model loading.
- Color, text and brand questions ("What color is the bottle?") use a vision
  model that takes minutes on this laptop and often fails. Jarvis says so.
  Don't include them in the demo.
