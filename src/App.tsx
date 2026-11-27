import { useEffect, useRef, useState } from 'react'
import './App.css'
import DetectionOverlay, { type AnswerHighlight } from './DetectionOverlay'
import SessionMenu from './SessionMenu'
import {
  canvasToJpeg,
  detectFrame,
  DetectionRequestError,
  type DetectionResult,
  type VisionState,
} from './detection'
import { fetchSessionTurns, SESSION_STORAGE_KEY } from './sessionsApi'
import { SentenceChunker, Speaker, type Segment, type SynthLike, type UtteranceLike } from './speech'
import { createVad, frameRms } from './vad'
import {
  askVisionStream,
  buildVisionForm,
  previewUsesVisionModel,
  RespondError,
  routeTag,
  safeSources,
  waitingMessage,
  type WebSource,
  type RouteTag,
} from './visionRespond'

// The captured still, kept in memory only (never stored or saved). Phase 4 can
// send this same JPEG to a vision-language model instead of re-capturing.
type CapturedFrame = { frameId: number; blob: Blob; width: number; height: number; capturedAt: number }

const VOICE_STORAGE_KEY = 'jarvis-voice-replies'

function readVoicePreference(): boolean {
  try {
    return window.localStorage.getItem(VOICE_STORAGE_KEY) !== 'off'
  } catch {
    return true
  }
}

function browserSynth(): SynthLike | null {
  return typeof window !== 'undefined' && 'speechSynthesis' in window
    ? (window.speechSynthesis as unknown as SynthLike)
    : null
}

function App() {
  const [sessionId, setSessionId] = useState(() => {
    const existingSessionId = window.localStorage.getItem(SESSION_STORAGE_KEY)
    if (existingSessionId) return existingSessionId

    const newSessionId = window.crypto.randomUUID()
    window.localStorage.setItem(SESSION_STORAGE_KEY, newSessionId)
    return newSessionId
  })
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const microphoneStreamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const audioChunksRef = useRef<Blob[]>([])
  const speechFrameRef = useRef<number | null>(null)
  const isRecordingRef = useRef(false)
  // Set when the VAD gave up without hearing speech: skip transcription.
  const discardRecordingRef = useRef(false)
  // The mic button shows the live input level via a CSS variable (no re-render).
  const micButtonRef = useRef<HTMLButtonElement>(null)
  const [cameraStatus, setCameraStatus] = useState<'requesting' | 'active' | 'error'>('requesting')
  const [cameraMessage, setCameraMessage] = useState('Waiting for camera permission')
  const [isVideoReady, setIsVideoReady] = useState(false)
  const [speechState, setSpeechState] = useState<'idle' | 'listening' | 'transcribing' | 'thinking'>('idle')
  const [speechMessage, setSpeechMessage] = useState('')
  const [transcript, setTranscript] = useState('')
  const [response, setResponse] = useState('')
  const [capturedResolution, setCapturedResolution] = useState('')
  const [memoryWarning, setMemoryWarning] = useState('')
  // Where the last answer came from ("Looked at camera", "From memory", ...).
  const [answerTag, setAnswerTag] = useState<RouteTag | null>(null)
  const [visionWarning, setVisionWarning] = useState('')
  // Web lookups: the pages the answer came from, and why a search could not be done.
  const [answerSources, setAnswerSources] = useState<WebSource[]>([])
  const [webWarning, setWebWarning] = useState('')
  const [answerHighlight, setAnswerHighlight] = useState<AnswerHighlight | null>(null)
  // Waiting for /api/respond/vision: start time (for the "Looking closely" timer)
  // and whether a frame was sent. The ticker re-renders once a second.
  const [waiting, setWaiting] = useState<{
    id: number; startedAt: number; hasFrame: boolean; usesVisionModel: boolean | null
  } | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const respondAbortRef = useRef<AbortController | null>(null)
  const answerCountRef = useRef(0)
  const sessionSwitchRef = useRef(0)
  // Object detection for the frame captured when the mic is pressed.
  const [vision, setVision] = useState<VisionState>({ status: 'idle' })
  const frameIdRef = useRef(0)
  const capturedFrameRef = useRef<CapturedFrame | null>(null)
  // Never rejects: resolves to the frame's detections, or null on failure or
  // when a newer frame superseded it. Phase 4: await this before /api/respond.
  const frameDetectionRef = useRef<{ frameId: number; promise: Promise<DetectionResult | null> } | null>(null)
  // The backend runs one detection at a time, so requests are chained.
  const detectChainRef = useRef<Promise<unknown>>(Promise.resolve())
  // Phase 6: spoken replies with a local voice, one sentence at a time.
  const [voiceOn, setVoiceOn] = useState(readVoicePreference)
  const [voiceAvailable, setVoiceAvailable] = useState(false)
  // The sentence being spoken right now (character offsets into `response`).
  const [spokenSegment, setSpokenSegment] = useState<Segment | null>(null)
  const speakerRef = useRef<Speaker | null>(null)
  if (speakerRef.current === null) {
    speakerRef.current = new Speaker(
      browserSynth(),
      (text) => new SpeechSynthesisUtterance(text) as unknown as UtteranceLike,
      { onSegmentStart: setSpokenSegment, onIdle: () => setSpokenSegment(null) },
    )
  }

  useEffect(() => {
    const speaker = speakerRef.current
    const synth = browserSynth()
    if (!speaker || !synth) return
    // Voices load asynchronously in Chrome and Edge.
    const refresh = () => setVoiceAvailable(speaker.available)
    refresh()
    window.speechSynthesis.addEventListener('voiceschanged', refresh)
    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', refresh)
      speaker.stop()
    }
  }, [])

  useEffect(() => {
    if (speakerRef.current) speakerRef.current.enabled = voiceOn
    if (!voiceOn) speakerRef.current?.stop()
    try {
      window.localStorage.setItem(VOICE_STORAGE_KEY, voiceOn ? 'on' : 'off')
    } catch {
      // Storage can be blocked; the toggle still works for this page.
    }
  }, [voiceOn])

  function startFrameDetection(canvas: HTMLCanvasElement) {
    const frameId = ++frameIdRef.current
    const startedAt = performance.now()
    const capturedAt = Date.now()
    const { width, height } = canvas
    setVision({ status: 'detecting', frameId })

    // toBlob copies the canvas now and encodes off the main thread, so the
    // microphone starts without waiting for the JPEG or the upload.
    const outcome = canvasToJpeg(canvas).then((blob) => {
      capturedFrameRef.current = { frameId, blob, width, height, capturedAt }
      const run = detectChainRef.current.then(() => (
        // Skip frames that a newer capture replaced while they were queued.
        frameId === frameIdRef.current ? detectFrame(blob) : null
      ))
      detectChainRef.current = run.catch(() => undefined)
      return run
    })

    const promise = outcome.then((result) => {
      if (result && frameId === frameIdRef.current) {
        setVision({ status: 'ready', frameId, capturedAt, result, elapsedMs: performance.now() - startedAt })
      }
      return result
    }, (error: unknown) => {
      const failure = error instanceof DetectionRequestError
        ? error
        : new DetectionRequestError('Detection failed', error instanceof Error ? error.message : String(error))
      console.warn('Object detection failed:', failure.detail)
      if (frameId === frameIdRef.current) {
        setVision({ status: 'error', frameId, message: failure.message, detail: failure.detail })
      }
      return null
    })
    frameDetectionRef.current = { frameId, promise }
  }

  async function switchSession(nextSessionId: string) {
    const switchId = ++sessionSwitchRef.current
    speakerRef.current?.stop()
    window.localStorage.setItem(SESSION_STORAGE_KEY, nextSessionId)
    setSessionId(nextSessionId)
    setTranscript('')
    setResponse('')
    setMemoryWarning('')
    clearAnswerDetails()
    setSpeechMessage('')
    try {
      const turns = await fetchSessionTurns(nextSessionId)
      if (switchId !== sessionSwitchRef.current) return
      const lastTurn = turns[turns.length - 1]
      if (lastTurn) {
        setTranscript(lastTurn.transcript)
        setResponse(lastTurn.response)
      } else {
        setSpeechMessage('New conversation')
      }
    } catch (error) {
      if (switchId !== sessionSwitchRef.current) return
      setSpeechMessage(error instanceof Error ? error.message : 'Could not load the conversation.')
    }
  }

  function clearAnswerDetails() {
    setAnswerTag(null)
    setVisionWarning('')
    setAnswerSources([])
    setWebWarning('')
    setAnswerHighlight(null)
  }

  function stopWaiting() {
    // Client side only: the backend may still finish (and save the turn).
    respondAbortRef.current?.abort()
  }

  useEffect(() => {
    if (!waiting) return
    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [waiting])

  useEffect(() => () => respondAbortRef.current?.abort(), [])

  const finishUtterance = (discard = false) => {
    if (!isRecordingRef.current) return
    isRecordingRef.current = false
    discardRecordingRef.current = discard
    if (speechFrameRef.current !== null) cancelAnimationFrame(speechFrameRef.current)
    speechFrameRef.current = null
    micButtonRef.current?.style.setProperty('--mic-level', '0')
    if (!discard) {
      setSpeechState('transcribing')
      setSpeechMessage('Transcribing')
    }
    recorderRef.current?.stop()
    microphoneStreamRef.current?.getTracks().forEach((track) => track.stop())
    microphoneStreamRef.current = null
    void audioContextRef.current?.close()
    audioContextRef.current = null
  }

  async function transcribeBatch(audio: Blob) {
    if (!audio.size) {
      setSpeechMessage('No audio captured. Tap to try again.')
      setSpeechState('idle')
      return
    }

    const formData = new FormData()
    formData.append('file', audio, audio.type.includes('mp4') ? 'utterance.mp4' : 'utterance.webm')

    try {
      const response = await fetch('/api/transcribe', { method: 'POST', body: formData })
      const result = await response.json() as { transcript?: string; detail?: string }
      if (!response.ok) throw new Error(result.detail || 'Local transcription failed.')
      const words = result.transcript?.trim()
      if (!words) {
        setTranscript('')
        setSpeechMessage('No speech detected. Tap to try again.')
        return
      }

      setTranscript(words)
      setResponse('')
      clearAnswerDetails()
      setSpeechState('thinking')
      setSpeechMessage('')

      // The frame and detections captured when the mic was pressed. The
      // detection promise never rejects (null on failure) and is almost always
      // done by now, because transcription takes longer than detection.
      const pending = frameDetectionRef.current
      const detection = pending ? await pending.promise : null
      const captured = capturedFrameRef.current
      const frame = pending && captured && captured.frameId === pending.frameId ? captured : null

      const answerId = ++answerCountRef.current
      const controller = new AbortController()
      respondAbortRef.current = controller
      setWaiting({ id: answerId, startedAt: Date.now(), hasFrame: Boolean(frame), usesVisionModel: null })
      // Runs beside the real request (no model, ~1 ms) so the status can say
      // "looking closely" only when the slow vision model is really used.
      void previewUsesVisionModel(words, detection, Boolean(frame)).then((usesVisionModel) => {
        setWaiting((current) => (current && current.id === answerId ? { ...current, usesVisionModel } : current))
      })
      // Phase 6: the answer streams in. Text appears as it is generated, and
      // each finished sentence is spoken while the next one is still coming.
      const speaker = speakerRef.current
      speaker?.stop()
      const chunker = new SentenceChunker()
      let streamed = ''
      const onDelta = (piece: string) => {
        if (answerId !== answerCountRef.current) return
        if (!streamed) setWaiting(null) // the first words replace "Thinking"
        streamed += piece
        setResponse(streamed)
        for (const segment of chunker.push(streamed)) speaker?.say(segment)
      }
      let answer
      try {
        answer = await askVisionStream(
          buildVisionForm(words, sessionId, detection, frame?.blob ?? null),
          { signal: controller.signal, onDelta },
        )
      } finally {
        if (respondAbortRef.current === controller) respondAbortRef.current = null
        setWaiting(null)
      }
      if (answerId !== answerCountRef.current) return
      const rest = chunker.flush(streamed)
      if (rest) speaker?.say(rest)
      // The streamed text is the answer; fall back to the final payload if
      // nothing streamed (keeps spoken-sentence offsets valid).
      if (!streamed.trim()) setResponse(answer.response.trim())
      setMemoryWarning(answer.memory_warning || '')
      setVisionWarning(answer.vision_warning || '')
      setAnswerSources(safeSources(answer.sources))
      setWebWarning(answer.web_warning || '')
      setAnswerTag(routeTag(answer))
      const frameWidth = detection?.image_width ?? frame?.width ?? 0
      const frameHeight = detection?.image_height ?? frame?.height ?? 0
      setAnswerHighlight(answer.used_vision && answer.objects_referenced.length && frameWidth && frameHeight
        ? { id: answerId, frameWidth, frameHeight, objects: answer.objects_referenced }
        : null)
      setSpeechMessage('')
    } catch (error) {
      // A failure partway through: stop speaking a half answer.
      speakerRef.current?.stop()
      if (error instanceof RespondError && error.kind === 'cancelled') {
        setSpeechMessage('Stopped waiting. Jarvis may still finish in the background, so the next camera question can be slow.')
      } else {
        setSpeechMessage(error instanceof Error ? error.message : 'Local speech service unavailable.')
      }
    } finally {
      setSpeechState('idle')
    }
  }

  useEffect(() => {
    let isCurrent = true
    let cameraStream: MediaStream | undefined
    const videoElement = videoRef.current

    async function startCamera() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraStatus('error')
        setCameraMessage('Camera access requires localhost or a secure HTTPS connection.')
        return
      }

      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        if (!isCurrent) {
          cameraStream.getTracks().forEach((track) => track.stop())
          return
        }

        if (videoElement) videoElement.srcObject = cameraStream
        setCameraStatus('active')
        setCameraMessage('Camera active')
      } catch (error) {
        setCameraStatus('error')
        if (error instanceof DOMException && error.name === 'NotFoundError') {
          setCameraMessage('No camera was found. Connect a camera and refresh the page.')
        } else if (error instanceof DOMException && error.name === 'NotAllowedError') {
          setCameraMessage('Camera permission was blocked. Allow access in your browser, then refresh.')
        } else {
          setCameraMessage('Could not start the camera. Check browser permissions and try again.')
        }
      }
    }

    void startCamera()

    return () => {
      isCurrent = false
      if (speechFrameRef.current !== null) cancelAnimationFrame(speechFrameRef.current)
      recorderRef.current?.stream.getTracks().forEach((track) => track.stop())
      cameraStream?.getTracks().forEach((track) => track.stop())
      microphoneStreamRef.current?.getTracks().forEach((track) => track.stop())
      void audioContextRef.current?.close()
      if (videoElement) videoElement.srcObject = null
    }
  }, [])

  async function toggleMicrophone() {
    if (speechState === 'listening') {
      finishUtterance()
      return
    }
    if (speechState === 'transcribing' || speechState === 'thinking') return
    // Barge-in: pressing the mic interrupts Jarvis, so the mic doesn't record
    // Jarvis's own voice.
    speakerRef.current?.stop()

    const video = videoRef.current
    const canvas = canvasRef.current
    const context = canvas?.getContext('2d')
    if (!video || !canvas || !context || !video.videoWidth || !video.videoHeight) {
      setSpeechMessage('Camera is not ready to capture a frame yet')
      return
    }

    const scale = Math.min(1, 1024 / Math.max(video.videoWidth, video.videoHeight))
    canvas.width = Math.round(video.videoWidth * scale)
    canvas.height = Math.round(video.videoHeight * scale)
    context.drawImage(video, 0, 0, canvas.width, canvas.height)
    setCapturedResolution(`${canvas.width} × ${canvas.height}`)
    // Runs in parallel with listening; a detection failure only shows a note.
    startFrameDetection(canvas)

    try {
      // Ask the browser for its speech processing explicitly: noise suppression
      // and echo cancellation clean the signal, and automatic gain control
      // lifts a quiet laptop mic to a usable level.
      microphoneStreamRef.current = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      })
      if (!('MediaRecorder' in window)) throw new Error('Audio recording is not supported in this browser')

      const recorder = new MediaRecorder(microphoneStreamRef.current)
      recorderRef.current = recorder
      audioChunksRef.current = []
      setTranscript('')
      setResponse('')
      setMemoryWarning('')
      clearAnswerDetails()
      setSpeechMessage('Listening')
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data)
      }
      recorder.onstop = () => {
        if (discardRecordingRef.current) {
          audioChunksRef.current = []
          setSpeechState('idle')
          setSpeechMessage("I didn't hear anything. Check that the right microphone is selected, then tap and speak a little closer.")
          return
        }
        const audio = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' })
        void transcribeBatch(audio)
      }
      recorder.start()
      isRecordingRef.current = true

      const audioContext = new AudioContext()
      audioContextRef.current = audioContext
      const source = audioContext.createMediaStreamSource(microphoneStreamRef.current)
      const analyser = audioContext.createAnalyser()
      analyser.fftSize = 1024
      source.connect(analyser)
      // Float samples: the old 8-bit reading rounded quiet speech to silence.
      const samples = new Float32Array(analyser.fftSize)
      const vad = createVad()
      discardRecordingRef.current = false
      setSpeechState('listening')
      setSpeechMessage('Listening')

      const detectVoiceActivity = () => {
        analyser.getFloatTimeDomainData(samples)
        const step = vad.update(frameRms(samples), performance.now())
        micButtonRef.current?.style.setProperty('--mic-level', step.level.toFixed(2))
        if (step.event === 'speech') {
          setSpeechMessage('Listening… (pause when you are done)')
        } else if (step.event === 'end' || step.event === 'max-length') {
          finishUtterance()
          return
        } else if (step.event === 'no-speech') {
          finishUtterance(true)
          return
        }
        if (recorder.state === 'recording') speechFrameRef.current = requestAnimationFrame(detectVoiceActivity)
      }
      speechFrameRef.current = requestAnimationFrame(detectVoiceActivity)
    } catch (error) {
      microphoneStreamRef.current?.getTracks().forEach((track) => track.stop())
      microphoneStreamRef.current = null
      setSpeechState('idle')
      setSpeechMessage(error instanceof DOMException && error.name === 'NotAllowedError'
        ? 'Microphone permission was blocked'
        : error instanceof Error ? error.message : 'Could not start the microphone')
    }
  }

  const waitStatus = waiting ? waitingMessage(now - waiting.startedAt, waiting.hasFrame, waiting.usesVisionModel) : null

  return (
    <main className="app-shell">
      <section className="camera-scene" aria-label="Jarvis camera view">
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          onLoadedMetadata={() => setIsVideoReady(true)}
          aria-label="Live camera preview"
        />
        {cameraStatus === 'active' && <DetectionOverlay vision={vision} highlight={answerHighlight} mirrored />}
        {cameraStatus !== 'active' && (
          <div className="camera-placeholder" role="status">
            <strong>{cameraStatus === 'requesting' ? 'Camera access' : 'Camera unavailable'}</strong>
            <p>{cameraMessage}</p>
          </div>
        )}

        <span className="camera-led" aria-label={cameraStatus === 'active' ? 'Camera active' : 'Camera inactive'}>
          <i className={cameraStatus === 'active' ? 'is-active' : ''} />
        </span>

        <SessionMenu
          activeSessionId={sessionId}
          disabled={speechState !== 'idle'}
          onSelectSession={(nextSessionId) => void switchSession(nextSessionId)}
        />

        {(transcript || response || speechMessage || memoryWarning || waitStatus) && (
          <div className="voice-feedback" aria-live="polite" role="status">
            {transcript && (
              <p className="voice-turn">
                <span>You</span>
                {transcript}
              </p>
            )}
            {response && (
              <p className="voice-turn voice-turn-answer">
                <span>Jarvis</span>
                {spokenSegment && spokenSegment.end <= response.length ? (
                  <>
                    {response.slice(0, spokenSegment.start)}
                    <mark className="spoken-sentence">{response.slice(spokenSegment.start, spokenSegment.end)}</mark>
                    {response.slice(spokenSegment.end)}
                  </>
                ) : response}
              </p>
            )}
            {response && answerTag && (
              <p className="answer-meta">
                <span className={`route-tag is-${answerTag.tone}`} title={answerTag.title}>{answerTag.text}</span>
              </p>
            )}
            {response && answerSources.length > 0 && (
              <p className="answer-sources">
                <span>Sources</span>
                {answerSources.map((source) => (
                  <a key={source.url} href={source.url} target="_blank" rel="noopener noreferrer" title={source.title}>
                    {source.site}
                  </a>
                ))}
              </p>
            )}
            {waitStatus && (
              <div className={`answer-waiting${waitStatus.closeLook ? ' is-slow' : ''}`}>
                <i aria-hidden="true" />
                {/* The timer ticks every second; screen readers get one stable sentence. */}
                <span aria-hidden="true">{waitStatus.text}</span>
                <span className="sr-only">
                  {waitStatus.closeLook ? 'Looking closely at the camera. This can take a few minutes.' : 'Thinking'}
                </span>
                {waitStatus.canStop && (
                  <button type="button" onClick={stopWaiting}>Stop waiting</button>
                )}
              </div>
            )}
            {visionWarning && <p className="voice-status voice-warning voice-warning-small" title={visionWarning}>Camera: {visionWarning}</p>}
            {webWarning && <p className="voice-status voice-warning voice-warning-small" title={webWarning}>Web: {webWarning}</p>}
            {memoryWarning && <p className="voice-status voice-warning voice-warning-small">{memoryWarning}</p>}
            {speechMessage && <p className="voice-status">{speechMessage}</p>}
          </div>
        )}

        <button
          ref={micButtonRef}
          className={`microphone-button${speechState === 'listening' ? ' is-listening' : ''}`}
          type="button"
          onClick={() => void toggleMicrophone()}
          disabled={cameraStatus !== 'active' || !isVideoReady || speechState === 'transcribing'}
          aria-label={speechState === 'listening' ? 'Stop listening' : speechState === 'transcribing' ? 'Transcribing speech' : speechState === 'thinking' ? 'Generating response' : 'Start listening'}
          aria-description={capturedResolution ? 'A still frame was captured and checked for objects locally.' : undefined}
          aria-pressed={speechState === 'listening'}
          title={`${speechState === 'listening' ? 'Stop listening' : 'Start listening'}${capturedResolution ? ` · captured ${capturedResolution} frame` : ''}`}
        >
          {speechState === 'listening' ? (
            <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1.5" /></svg>
          ) : (
            <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="12" rx="3" /><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3m-4 0h8" /></svg>
          )}
          <span className="sr-only">{speechState === 'listening' ? 'Listening' : speechState === 'transcribing' ? 'Transcribing' : speechState === 'thinking' ? 'Thinking' : 'Microphone idle'}</span>
        </button>

        <button
          className={`voice-toggle${voiceOn && voiceAvailable ? ' is-on' : ''}`}
          type="button"
          onClick={() => setVoiceOn((on) => !on)}
          disabled={!voiceAvailable}
          aria-pressed={voiceOn && voiceAvailable}
          aria-label={voiceAvailable ? (voiceOn ? 'Mute spoken replies' : 'Turn on spoken replies') : 'Spoken replies unavailable: no voice installed on this computer'}
          title={voiceAvailable ? (voiceOn ? 'Spoken replies on (local voice)' : 'Spoken replies off') : 'No local voice installed, so replies are text only'}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z" />
            {voiceOn && voiceAvailable
              ? <path d="M15.5 9a4 4 0 0 1 0 6M18 6.5a7.5 7.5 0 0 1 0 11" />
              : <path d="M16 9.5l5 5m0-5l-5 5" />}
          </svg>
        </button>

        <footer className="wordmark">JARVIS <span>2.0</span></footer>
      </section>
      <canvas ref={canvasRef} className="capture-canvas" aria-hidden="true" />
    </main>
  )
}

export default App
