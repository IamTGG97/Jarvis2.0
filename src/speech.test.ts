// Dependency-free tests for streamed speech. Run: npm run test:frontend
import { pickLocalVoice, SentenceChunker, Speaker, type Segment, type UtteranceLike, type VoiceLike } from './speech.js'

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

function equal(actual: unknown, expected: unknown, label = '') {
  const a = JSON.stringify(actual)
  const e = JSON.stringify(expected)
  if (a !== e) throw new Error(`${label} expected ${e}, got ${a}`)
}

function ok(condition: unknown, label: string) {
  if (!condition) throw new Error(label)
}

/** Feed text in pieces like a token stream; collect segments. */
function chunk(pieces: string[]) {
  const chunker = new SentenceChunker()
  let text = ''
  const segments: Segment[] = []
  for (const piece of pieces) {
    text += piece
    segments.push(...chunker.push(text))
  }
  const last = chunker.flush(text)
  if (last) segments.push(last)
  return { text, segments }
}

test('sentences come out as soon as they complete', () => {
  const chunker = new SentenceChunker()
  equal(chunker.push('Paris is the'), [])
  equal(chunker.push('Paris is the capital. It is'), [{ text: 'Paris is the capital.', start: 0, end: 21 }])
  equal(chunker.push('Paris is the capital. It is big!'), [], 'no trailing space yet')
  equal(chunker.flush('Paris is the capital. It is big!'), { text: 'It is big!', start: 22, end: 32 })
})

test('offsets point at the sentence in the full text', () => {
  const { text, segments } = chunk([' You told', ' me your favorite team is the Bulls.', ' Go', ' Bulls! ', 'Anything else?'])
  equal(segments.map((s) => s.text), ['You told me your favorite team is the Bulls.', 'Go Bulls!', 'Anything else?'])
  for (const segment of segments) equal(text.slice(segment.start, segment.end), segment.text, 'slice')
})

test('decimals and abbreviations without spaces do not split', () => {
  const { segments } = chunk(['It is 3.5 meters away, i.e.', ' close.'])
  equal(segments.map((s) => s.text), ['It is 3.5 meters away, i.e.', 'close.'])
})

test('quotes after punctuation stay with the sentence', () => {
  const { segments } = chunk(['He said "hi." Then left.'])
  equal(segments.map((s) => s.text), ['He said "hi."', 'Then left.'])
})

test('long run-on sentences are split at a comma', () => {
  const long = 'I can see a laptop on the left side of the desk, '.repeat(4) + 'and a cup'
  const chunker = new SentenceChunker()
  const segments = chunker.push(long)
  ok(segments.length === 1 && segments[0].text.endsWith(','), `segments ${JSON.stringify(segments)}`)
})

test('punctuation-only pieces are not spoken', () => {
  const { segments } = chunk(['... ', '!'])
  equal(segments, [])
})

const LOCAL_US: VoiceLike = { name: 'Microsoft David - English (United States)', lang: 'en-US', localService: true }
const LOCAL_ZIRA: VoiceLike = { name: 'Microsoft Zira - English (United States)', lang: 'en-US', localService: true, default: true }
const LOCAL_GB: VoiceLike = { name: 'Microsoft George - English (United Kingdom)', lang: 'en-GB', localService: true }
const CLOUD: VoiceLike = { name: 'Google UK English Male', lang: 'en-GB', localService: false }
const CLOUD_EDGE: VoiceLike = { name: 'Microsoft Ryan Online (Natural) - English (United Kingdom)', lang: 'en-GB', localService: false }
const LOCAL_FR: VoiceLike = { name: 'Microsoft Paul', lang: 'fr-FR', localService: true }

test('picks a local British voice first, never a cloud voice', () => {
  equal(pickLocalVoice([CLOUD, CLOUD_EDGE, LOCAL_ZIRA, LOCAL_GB, LOCAL_US])?.name, LOCAL_GB.name)
  equal(pickLocalVoice([CLOUD, CLOUD_EDGE, LOCAL_ZIRA, LOCAL_US])?.name, LOCAL_US.name)
  equal(pickLocalVoice([CLOUD, LOCAL_ZIRA])?.name, LOCAL_ZIRA.name)
  equal(pickLocalVoice([CLOUD, CLOUD_EDGE, LOCAL_FR]), null, 'no local English voice')
  equal(pickLocalVoice([]), null)
})

class FakeSynth {
  spoken: UtteranceLike[] = []
  cancelled = 0
  constructor(private voices: VoiceLike[] = [LOCAL_US]) {}
  speak(utterance: UtteranceLike) { this.spoken.push(utterance) }
  cancel() { this.cancelled += 1 }
  getVoices() { return this.voices }
  /** Simulate the browser playing utterance i. */
  play(i: number) { this.spoken[i].onstart?.(); this.spoken[i].onend?.() }
}

function makeUtterance(text: string): UtteranceLike {
  return { text, voice: null, rate: 1, pitch: 1, onstart: null, onend: null, onerror: null }
}

const S1: Segment = { text: 'Hello.', start: 0, end: 6 }
const S2: Segment = { text: 'Bye.', start: 7, end: 11 }

test('speaker queues segments with a local voice and reports progress', () => {
  const synth = new FakeSynth()
  const started: string[] = []
  let idle = 0
  const speaker = new Speaker(synth, makeUtterance, { onSegmentStart: (s) => started.push(s.text), onIdle: () => { idle += 1 } })
  speaker.say(S1)
  speaker.say(S2)
  equal(synth.spoken.map((u) => u.text), ['Hello.', 'Bye.'])
  equal(synth.spoken[0].voice?.name, LOCAL_US.name)
  ok(speaker.speaking, 'speaking')
  synth.play(0)
  equal(idle, 0, 'still one left')
  synth.play(1)
  equal(started, ['Hello.', 'Bye.'])
  equal(idle, 1)
  ok(!speaker.speaking, 'done')
})

test('stop cancels everything and ignores late events', () => {
  const synth = new FakeSynth()
  const started: string[] = []
  let idle = 0
  const speaker = new Speaker(synth, makeUtterance, { onSegmentStart: (s) => started.push(s.text), onIdle: () => { idle += 1 } })
  speaker.say(S1)
  speaker.say(S2)
  speaker.stop()
  equal(synth.cancelled, 1)
  equal(idle, 1)
  synth.play(0) // browsers may still fire events for cancelled utterances
  equal(started, [], 'no highlight after stop')
  equal(idle, 1, 'no second idle')
})

test('muted or no local voice: nothing is spoken', () => {
  const muted = new FakeSynth()
  const speaker = new Speaker(muted, makeUtterance)
  speaker.enabled = false
  speaker.say(S1)
  equal(muted.spoken.length, 0)

  const cloudOnly = new FakeSynth([CLOUD])
  const speaker2 = new Speaker(cloudOnly, makeUtterance)
  ok(!speaker2.available, 'not available')
  speaker2.say(S1)
  equal(cloudOnly.spoken.length, 0, 'never uses a cloud voice')

  const none = new Speaker(null, makeUtterance)
  none.say(S1)
  none.stop()
  ok(!none.available, 'no synth')
})

test('speech errors still finish the queue', () => {
  const synth = new FakeSynth()
  let idle = 0
  const speaker = new Speaker(synth, makeUtterance, { onIdle: () => { idle += 1 } })
  speaker.say(S1)
  synth.spoken[0].onerror?.({ error: 'synthesis-failed' })
  equal(idle, 1)
})

console.log(`\n${passed} passed, ${failures} failed`)
if (failures) (globalThis as unknown as { process: { exitCode: number } }).process.exitCode = 1
