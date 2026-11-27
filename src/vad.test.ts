// Dependency-free tests for the adaptive VAD. Run: npm run test:frontend
import { createVad, DEFAULT_VAD_CONFIG, frameRms, meterLevel, type VadEvent } from './vad.js'

let failures = 0
let passed = 0

function test(name: string, body: () => void) {
  try {
    body()
    passed += 1
    console.log(`ok   ${name}`)
  } catch (error) {
    failures += 1
    console.log(`FAIL ${name}\n     ${error instanceof Error ? error.message : String(error)}`)
  }
}

function ok(condition: unknown, label: string) {
  if (!condition) throw new Error(label)
}

const FRAME_MS = 1000 / 60

/** Feed (rms, durationMs) segments at ~60 fps; return events with times. */
function run(segments: Array<[number, number]>) {
  const vad = createVad()
  const events: Array<{ event: VadEvent; at: number }> = []
  let t = 0
  for (const [rms, duration] of segments) {
    const end = t + duration
    while (t < end) {
      const step = vad.update(rms, t)
      if (step.event !== 'none') events.push({ event: step.event, at: Math.round(t) })
      t += FRAME_MS
    }
  }
  return { events, vad }
}

const ROOM = 0.002 // quiet room noise
const SOFT_VOICE = 0.012 // quiet laptop mic, about a quarter of the old threshold

test('frameRms and meterLevel', () => {
  ok(Math.abs(frameRms([0.5, -0.5, 0.5, -0.5]) - 0.5) < 1e-9, 'rms of square wave')
  ok(frameRms([]) === 0, 'empty frame')
  ok(meterLevel(0) === 0 && meterLevel(1) === 1, 'meter bounds')
  ok(meterLevel(0.01) > 0.3 && meterLevel(0.01) < 0.5, `meter mid ${meterLevel(0.01)}`)
})

test('soft speech that the old fixed threshold missed is detected', () => {
  // Old rule: RMS > 8/128 = 0.0625. SOFT_VOICE is far below that.
  ok(SOFT_VOICE < 8 / 128, 'precondition')
  const { events } = run([[ROOM, 500], [SOFT_VOICE, 1500], [ROOM, 2500]])
  ok(events[0]?.event === 'speech', `events ${JSON.stringify(events)}`)
  ok(events.some((e) => e.event === 'end'), 'utterance ends after silence')
})

test('a soft syllable mid-sentence does not end the utterance', () => {
  // Speech, a 1 s soft stretch (still above the keep-talking threshold), more speech.
  const { events } = run([[ROOM, 400], [0.03, 800], [0.006, 1000], [0.03, 800], [ROOM, 2500]])
  const ends = events.filter((e) => e.event === 'end')
  ok(ends.length === 1, `one end, got ${JSON.stringify(events)}`)
  ok(ends[0].at > 400 + 800 + 1000 + 800, `ended too early at ${ends[0].at}`)
})

test('a short pause shorter than the silence window keeps listening', () => {
  const { events } = run([[ROOM, 400], [0.03, 800], [ROOM, 1200], [0.03, 800], [ROOM, 2500]])
  const ends = events.filter((e) => e.event === 'end')
  ok(ends.length === 1 && ends[0].at > 3200, `events ${JSON.stringify(events)}`)
})

test('ends about silenceMs after the last speech', () => {
  const { events } = run([[ROOM, 400], [0.03, 1000], [ROOM, 3000]])
  const end = events.find((e) => e.event === 'end')
  ok(end, 'has end')
  const after = end!.at - 1400
  ok(after >= DEFAULT_VAD_CONFIG.silenceMs - 20 && after <= DEFAULT_VAD_CONFIG.silenceMs + 100, `silence ${after} ms`)
})

test('a click or bump is not speech', () => {
  const { events } = run([[ROOM, 400], [0.2, 50], [ROOM, 400], [0.2, 50], [ROOM, 9000]])
  ok(!events.some((e) => e.event === 'speech'), `events ${JSON.stringify(events)}`)
  ok(events.some((e) => e.event === 'no-speech'), 'gives up with no-speech')
})

test('gives up when no speech ever starts', () => {
  const { events } = run([[ROOM, 9000]])
  ok(events.length === 1 && events[0].event === 'no-speech', `events ${JSON.stringify(events)}`)
  ok(Math.abs(events[0].at - DEFAULT_VAD_CONFIG.noSpeechTimeoutMs) < 50, `at ${events[0].at}`)
})

test('noisy room: steady noise is not speech, louder voice is', () => {
  const NOISE = 0.02 // fan or street noise, would have counted as speech for a low fixed threshold
  const quiet = run([[NOISE, 9000]])
  ok(quiet.events[0]?.event === 'no-speech', `noise alone: ${JSON.stringify(quiet.events)}`)
  const talk = run([[NOISE, 600], [0.09, 1200], [NOISE, 2500]])
  ok(talk.events[0]?.event === 'speech', `voice over noise: ${JSON.stringify(talk.events)}`)
  ok(talk.events.some((e) => e.event === 'end'), 'ends over noise')
})

test('user starts talking immediately (during calibration)', () => {
  // Words with short gaps from the first frame on.
  const segments: Array<[number, number]> = []
  for (let i = 0; i < 6; i += 1) segments.push([0.03, 200], [0.003, 60])
  segments.push([ROOM, 2500])
  const { events, vad } = run(segments)
  ok(events[0]?.event === 'speech', `events ${JSON.stringify(events)}`)
  ok(vad.floor < 0.01, `floor learned from gaps: ${vad.floor}`)
})

test('max length stops a never-ending utterance', () => {
  const { events } = run([[ROOM, 300], [0.05, 31000]])
  ok(events.some((e) => e.event === 'max-length'), `events ${JSON.stringify(events.slice(-2))}`)
})

test('no events after the utterance finished', () => {
  const { events } = run([[ROOM, 400], [0.03, 800], [ROOM, 3000], [0.05, 2000], [ROOM, 3000]])
  ok(events.filter((e) => e.event !== 'speech').length === 1, `events ${JSON.stringify(events)}`)
})

console.log(`\n${passed} passed, ${failures} failed`)
if (failures) (globalThis as unknown as { process: { exitCode: number } }).process.exitCode = 1
