import type { Span } from './lineEditView'

// The voice track (backend vocal_track.py): the episode's voices with the music and effects removed. The line editor draws it
// over the original's waveform and marks the voice no line covers, so a line the transcription missed stands out.

export type WaveLayers = 'both' | 'voices' | 'original'
export type VocalsJob = { id: string; status: string; stage: string | null; error: string | null }
export type VocalsStatus = { state: 'ready' | 'stale' | 'missing'; version: string | null; has_audio: boolean; job: VocalsJob | null }

/** A voice peak at least this loud counts as someone speaking (about −34 dBFS; the separator leaves far less of the music). */
export const VOICE_LEVEL = 0.02
/** Shorter bursts are breaths and clicks, not a missed line. */
export const MIN_VOICE_SECONDS = 0.3
/** Voice this close to a line's edge belongs to that line. */
export const EDGE_SLACK = 0.15
/** Voice parts closer than this are one stretch. */
export const JOIN_SECONDS = 0.25

/**
 * The stretches of `view` where the voice track is loud enough and no line covers it: speech the transcription missed.
 * `peaks` are evenly spread over `view` (one per bin, 0..1).
 */
export function uncoveredVoice(peaks: number[] | null | undefined, view: Span, lines: Span[], level = VOICE_LEVEL, minSeconds = MIN_VOICE_SECONDS): Span[] {
  const length = view.end - view.start
  if (!peaks?.length || length <= 0) return []
  const bin = length / peaks.length
  const covered = (time: number) => lines.some(line => time >= line.start - EDGE_SLACK && time <= line.end + EDGE_SLACK)
  const parts: Span[] = []
  peaks.forEach((peak, index) => {
    const start = view.start + index * bin, end = start + bin
    if (peak < level || covered(start + bin / 2)) return
    const previous = parts[parts.length - 1]
    if (previous && start - previous.end <= JOIN_SECONDS) previous.end = end
    else parts.push({ start, end })
  })
  return parts.filter(part => part.end - part.start >= minSeconds).map(part => ({ start: round(part.start), end: round(Math.min(view.end, part.end)) }))
}

const round = (value: number) => Math.round(value * 1000) / 1000

/** The bars a waveform layer draws, scaled so the loudest bar of what is shown nearly fills the height. */
export function layerScale(layers: WaveLayers, original: number[], voices: number[] | null | undefined) {
  const shown = layers === 'voices' ? voices ?? [] : original
  return 1 / Math.max(0.08, ...shown)
}

/** What the separation is doing, in words for the control; null when there is nothing to say. */
export function vocalsNote(status: VocalsStatus | null): { text: string; busy: boolean; failed: boolean } | null {
  if (!status) return null
  const job = status.job
  if (job && (job.status === 'queued' || job.status === 'running')) {
    const stage = job.status === 'running' && job.stage && !/^queued$/i.test(job.stage) ? job.stage : 'Waiting for the audio GPU'
    return { text: stage, busy: true, failed: false }
  }
  if (status.state === 'ready') return null
  if (job?.status === 'failed') return { text: job.error || 'The separation failed', busy: false, failed: true }
  if (status.state === 'stale') return { text: 'Out of date: Prepare ran again', busy: false, failed: false }
  return null
}

/** The audio the player plays: the voices alone when only they are drawn. */
export function playbackSource(layers: WaveLayers, ready: boolean): 'audio' | 'vocals' {
  return layers === 'voices' && ready ? 'vocals' : 'audio'
}
