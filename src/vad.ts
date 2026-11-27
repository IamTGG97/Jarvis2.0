// Adaptive voice activity detection (VAD) for the microphone.
//
// Why this replaced the old fixed threshold: the old code read 8-bit samples
// and called anything with RMS > 8/128 (about 0.06 of full scale) speech. On
// the eval recordings at half volume only 42% of speech frames counted as
// speech, so the 1.2 s silence timer could fire mid-sentence, and at quarter
// volume 75% of utterances never registered at all. Laptop mics often sit at
// that level.
//
// This detector instead:
// - reads float samples (no rounding of quiet sound to zero),
// - learns the room's noise floor while it listens and calls a frame speech
//   when it is clearly louder than that floor (with an absolute minimum),
// - uses a lower "keep talking" threshold than "start talking" (hysteresis),
//   so soft syllables in the middle of a sentence don't count as silence,
// - waits 1.6 s of silence before ending, and gives up cleanly if no speech
//   ever starts.

export interface VadConfig {
  /** Learn the noise floor over this long before trusting it. */
  calibrationMs: number
  /** A frame starts speech when RMS > floor * startRatio (and > minStartRms). */
  startRatio: number
  /** While speaking, a frame keeps speech going when RMS > floor * continueRatio. */
  continueRatio: number
  /** Absolute minimum RMS that can start speech (float full scale = 1). */
  minStartRms: number
  /** Absolute minimum RMS that keeps speech going. */
  minContinueRms: number
  /** Loud time needed to confirm speech, so clicks and bumps don't count. */
  minSpeechMs: number
  /** End the utterance after this much silence following speech. */
  silenceMs: number
  /** Stop with "no speech" if speech never starts within this time. */
  noSpeechTimeoutMs: number
  /** Hard cap on one utterance. */
  maxUtteranceMs: number
}

export const DEFAULT_VAD_CONFIG: VadConfig = {
  calibrationMs: 300,
  startRatio: 3,
  continueRatio: 1.8,
  minStartRms: 0.006,
  minContinueRms: 0.004,
  minSpeechMs: 120,
  silenceMs: 1600,
  noSpeechTimeoutMs: 8000,
  maxUtteranceMs: 30000,
}

/** Lowest noise floor we assume; noise suppression can output near silence. */
const FLOOR_MIN = 0.0005

export type VadEvent = 'none' | 'speech' | 'end' | 'no-speech' | 'max-length'

export interface VadStep {
  event: VadEvent
  /** True once speech has been confirmed for this utterance. */
  speaking: boolean
  /** 0..1 input level for a meter (log scale, -60 dBFS to -10 dBFS). */
  level: number
}

export function frameRms(samples: ArrayLike<number>): number {
  if (!samples.length) return 0
  let total = 0
  for (let i = 0; i < samples.length; i += 1) total += samples[i] * samples[i]
  return Math.sqrt(total / samples.length)
}

export function meterLevel(rms: number): number {
  if (rms <= 0) return 0
  const db = 20 * Math.log10(rms)
  return Math.min(1, Math.max(0, (db + 60) / 50))
}

export interface Vad {
  /** Feed one frame's RMS at time nowMs (ms, any monotonic clock). */
  update(rms: number, nowMs: number): VadStep
  /** Current noise floor estimate (for debugging and tests). */
  readonly floor: number
}

export function createVad(config: VadConfig = DEFAULT_VAD_CONFIG): Vad {
  let startedAt: number | null = null
  let lastAt: number | null = null
  let floor = Infinity
  let loudMs = 0
  let speaking = false
  let lastVoiceAt = 0
  let finished = false

  return {
    get floor() {
      return Number.isFinite(floor) ? floor : FLOOR_MIN
    },
    update(rms: number, nowMs: number): VadStep {
      const level = meterLevel(rms)
      if (finished) return { event: 'none', speaking, level }
      if (startedAt === null) startedAt = nowMs
      const dt = lastAt === null ? 0 : Math.max(0, nowMs - lastAt)
      lastAt = nowMs
      const elapsed = nowMs - startedAt

      // Noise floor: the quietest level seen so far during calibration (the
      // gaps between words are quieter than words, so this works even if the
      // user starts talking immediately), then a slow drift toward quiet frames.
      const currentFloor = Number.isFinite(floor) ? floor : rms
      const startThreshold = Math.max(currentFloor * config.startRatio, config.minStartRms)
      const continueThreshold = Math.max(currentFloor * config.continueRatio, config.minContinueRms)
      if (elapsed < config.calibrationMs || !Number.isFinite(floor)) {
        floor = Math.max(FLOOR_MIN, Math.min(currentFloor, rms))
      } else if (rms < continueThreshold) {
        floor = Math.max(FLOOR_MIN, floor * 0.97 + rms * 0.03)
      }

      if (elapsed >= config.maxUtteranceMs) {
        finished = true
        return { event: speaking ? 'max-length' : 'no-speech', speaking, level }
      }

      let event: VadEvent = 'none'
      if (!speaking) {
        // Loud time decays when it goes quiet, so separate clicks don't add up.
        loudMs = rms > startThreshold ? loudMs + dt : Math.max(0, loudMs - dt * 0.5)
        if (loudMs >= config.minSpeechMs) {
          speaking = true
          lastVoiceAt = nowMs
          event = 'speech'
        } else if (elapsed >= config.noSpeechTimeoutMs) {
          finished = true
          return { event: 'no-speech', speaking, level }
        }
      } else if (rms > continueThreshold) {
        lastVoiceAt = nowMs
      } else if (nowMs - lastVoiceAt >= config.silenceMs) {
        finished = true
        event = 'end'
      }
      return { event, speaking, level }
    },
  }
}
