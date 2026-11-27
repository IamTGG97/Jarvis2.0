// Phase 6: speaking answers aloud while they stream in.
//
// Uses the browser's speech synthesis with voices installed on this computer
// only (`localService`). Cloud voices (e.g. "Google US English" in Chrome or
// "Online (Natural)" voices in Edge) would send the answer text over the
// internet, which breaks the project's local-first rule, so they are skipped.
//
// The answer is spoken one sentence at a time as sentences complete in the
// stream, so Jarvis starts talking before the whole answer is generated, and
// the UI can highlight the sentence being spoken.

export type Segment = { text: string; start: number; end: number }

/**
 * Splits streamed text into sentences as they complete. `push` takes the full
 * text so far and returns newly completed sentences with their character
 * offsets in that text; `flush` returns whatever is left at the end.
 */
export class SentenceChunker {
  private consumed = 0

  push(fullText: string): Segment[] {
    const segments: Segment[] = []
    // A sentence ends at . ! ? (optionally followed by quotes or brackets)
    // and then whitespace. "3.5" and "e.g." without a following space don't split.
    const boundary = /[.!?]+["')\]]*\s+/g
    boundary.lastIndex = this.consumed
    let match: RegExpExecArray | null
    while ((match = boundary.exec(fullText)) !== null) {
      const end = match.index + match[0].trimEnd().length
      const segment = this.segment(fullText, this.consumed, end)
      this.consumed = match.index + match[0].length
      if (segment) segments.push(segment)
    }
    // Very long run-ons: speak at a comma once 160+ characters are waiting,
    // so speech doesn't lag far behind the text.
    if (fullText.length - this.consumed > 160) {
      const comma = fullText.lastIndexOf(', ', fullText.length - 1)
      if (comma > this.consumed) {
        const segment = this.segment(fullText, this.consumed, comma + 1)
        this.consumed = comma + 2
        if (segment) segments.push(segment)
      }
    }
    return segments
  }

  flush(fullText: string): Segment | null {
    const segment = this.segment(fullText, this.consumed, fullText.length)
    this.consumed = fullText.length
    return segment
  }

  private segment(fullText: string, from: number, to: number): Segment | null {
    const raw = fullText.slice(from, to)
    const text = raw.trim()
    if (!/[a-z0-9]/i.test(text)) return null
    const start = from + raw.indexOf(text)
    return { text, start, end: start + text.length }
  }
}

export type VoiceLike = { name: string; lang: string; localService: boolean; default?: boolean }

/**
 * Best installed (local) English voice, or null if there is none. A British
 * male voice first (it's Jarvis), then US male, then any local English voice.
 */
export function pickLocalVoice<V extends VoiceLike>(voices: readonly V[]): V | null {
  const local = voices.filter((voice) => voice.localService && /^en[-_]/i.test(voice.lang))
  if (!local.length) return null
  const preferred = [
    /george|ryan|thomas/i, // en-GB male voices on Windows
    /^en[-_]gb/i,
    /mark|david|guy/i, // en-US male voices on Windows
  ]
  for (const rule of preferred) {
    const match = local.find((voice) => rule.test(voice.name) || (rule.source.startsWith('^en') && rule.test(voice.lang)))
    if (match) return match
  }
  return local.find((voice) => voice.default) ?? local[0]
}

/** What the speaker needs from the browser (a fake in tests). */
export interface SynthLike {
  speak(utterance: UtteranceLike): void
  cancel(): void
  getVoices(): VoiceLike[]
}

export interface UtteranceLike {
  text: string
  voice: VoiceLike | null
  rate: number
  pitch: number
  onstart: (() => void) | null
  onend: (() => void) | null
  onerror: ((event: { error?: string }) => void) | null
}

export type SpeakerEvents = {
  /** A segment started playing (highlight it). */
  onSegmentStart?: (segment: Segment) => void
  /** Nothing is left to say (or speech was stopped). */
  onIdle?: () => void
}

/**
 * Queues sentences and speaks them in order with one local voice. `stop`
 * cancels everything at once (used when the user presses the mic).
 */
export class Speaker {
  private pending = 0
  private generation = 0
  enabled = true

  constructor(
    private readonly synth: SynthLike | null,
    private readonly makeUtterance: (text: string) => UtteranceLike,
    private readonly events: SpeakerEvents = {},
  ) {}

  /** Whether a local voice exists (no voice means text only). */
  get available(): boolean {
    return Boolean(this.synth && pickLocalVoice(this.synth.getVoices()))
  }

  get speaking(): boolean {
    return this.pending > 0
  }

  say(segment: Segment): void {
    if (!this.enabled || !this.synth) return
    const voice = pickLocalVoice(this.synth.getVoices())
    if (!voice) return // never fall back to a cloud voice
    const generation = this.generation
    const utterance = this.makeUtterance(segment.text)
    utterance.voice = voice
    utterance.rate = 1.05
    utterance.pitch = 1
    utterance.onstart = () => {
      if (generation === this.generation) this.events.onSegmentStart?.(segment)
    }
    const finished = () => {
      if (generation !== this.generation) return
      this.pending = Math.max(0, this.pending - 1)
      if (this.pending === 0) this.events.onIdle?.()
    }
    utterance.onend = finished
    utterance.onerror = finished
    this.pending += 1
    this.synth.speak(utterance)
  }

  stop(): void {
    this.generation += 1
    const wasSpeaking = this.pending > 0
    this.pending = 0
    this.synth?.cancel()
    if (wasSpeaking) this.events.onIdle?.()
  }
}
