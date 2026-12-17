import type { ContextItem, TranscriptSegment } from './api'
import type { Span } from './lineEditView'

// Pure helpers of the speaker review (SpeakerReviewDialog.tsx): which lines it walks through, which characters it offers first,
// and which key picks which tile. Tested in frontend/tests/speakerQueueView.test.mjs.

type Line = Pick<TranscriptSegment, 'id' | 'start_time' | 'end_time' | 'character_context_id' | 'speaker_source' | 'confidence' | 'deleted' | 'superseded_by'>

/** Speaker sources that count as decided (backend cut_readiness.DECIDED_SPEAKERS). */
const DECIDED = new Set(['manual', 'agent', 'left_unknown'])

/**
 * Whether a line still needs a speaker decision, exactly like the backend's cut_readiness.speaker_open: no character
 * (unless the person left it so), or a low-confidence character nobody decided.
 */
export function speakerOpen(line: Pick<TranscriptSegment, 'character_context_id' | 'speaker_source' | 'confidence'>): boolean {
  const source = line.speaker_source || ''
  if (!line.character_context_id) return source !== 'left_unknown'
  return line.confidence === 'low' && !DECIDED.has(source)
}

/** Open, or (with `medium`) a medium-confidence guess nobody decided: the Audio tab's "Lines to check". */
export function wantsLook(line: Pick<TranscriptSegment, 'character_context_id' | 'speaker_source' | 'confidence'>, medium: boolean): boolean {
  if (speakerOpen(line)) return true
  return medium && !!line.character_context_id && line.confidence === 'medium' && !DECIDED.has(line.speaker_source || '')
}

const isCurrent = (line: Pick<Line, 'deleted' | 'superseded_by'>) => !line.deleted && !line.superseded_by
const byTime = (a: Line, b: Line) => a.start_time - b.start_time || a.id.localeCompare(b.id)

/** Current lines in time order. */
export function currentLines<T extends Line>(segments: T[]): T[] {
  return segments.filter(isCurrent).sort(byTime)
}

/** The ids the review walks through, in time order: taken once when it opens, so settled lines stay reachable with Previous. */
export function buildQueue(segments: Line[], medium: boolean, include?: string | null, every = false): string[] {
  return currentLines(segments).filter(line => every || line.id === include || wantsLook(line, medium)).map(line => line.id)
}

/** Where the review starts: the requested line, else the first queued line at or after `time`, else the first. */
export function startIndex(queue: string[], lines: ReadonlyMap<string, Pick<Line, 'start_time' | 'end_time'>>, start: string | null, time: number): number {
  if (start) { const at = queue.indexOf(start); if (at >= 0) return at }
  const after = queue.findIndex(id => { const line = lines.get(id); return !!line && line.end_time > time })
  return after >= 0 ? after : 0
}

/**
 * The current line a queued id stands for. Every edit writes a new revision with a new id. A change saved here is followed
 * at once through `swap` (old id → the revision the server returned, null for a deleted line) and `saved` (those revisions,
 * until the reloaded transcript has them); anything else through `children` (a current revision whose parent is the id).
 * Null when the line is gone.
 */
export function resolveLine<T extends Pick<TranscriptSegment, 'id'>>(id: string, current: ReadonlyMap<string, T>, children: ReadonlyMap<string, T>, swap: ReadonlyMap<string, T | null>, saved: ReadonlyMap<string, T>): T | null {
  let key = id
  for (let hop = 0; hop < 16; hop++) {
    if (swap.has(key)) {
      const next = swap.get(key)
      if (!next || next.id === key) return next ?? null
      key = next.id
      continue
    }
    const line = current.get(key)
    if (line) return line
    const child = children.get(key)
    if (!child || child.id === key) return saved.get(key) ?? null
    key = child.id
  }
  return null
}

/** The lines as they stand after the changes saved here: the swapped ones replaced by their revisions, in time order. */
export function withSaved<T extends Line>(current: T[], swap: ReadonlyMap<string, T | null>, saved: ReadonlyMap<string, T>): T[] {
  if (!swap.size && !saved.size) return current
  const have = new Set(current.map(line => line.id))
  const kept = current.filter(line => !swap.has(line.id))
  const added = [...saved.values()].filter(line => !have.has(line.id) && !swap.has(line.id) && isCurrent(line))
  return [...kept, ...added].sort(byTime)
}

/**
 * The queue after a save replaced `old` with `next`: the first queued old id's place takes the new ids and the other old ids
 * leave. A save of lines the queue does not hold changes nothing. Lines that replace nothing (a new line, an undone delete)
 * go where they belong in time (`timeOf` gives a queued line's start), so the queue stays in time order.
 */
export function remapQueue(queue: string[], old: string[], next: string[], timeOf: (id: string) => number | undefined): string[] {
  if (old.length === next.length && old.every((id, index) => id === next[index])) return queue
  const fresh = next.filter(id => !queue.includes(id))
  if (!old.length) {
    const result = [...queue]
    for (const id of fresh) {
      const time = timeOf(id)
      const position = time === undefined ? -1 : result.findIndex(other => (timeOf(other) ?? -Infinity) > time)
      result.splice(position < 0 ? result.length : position, 0, id)
    }
    return result
  }
  const first = queue.findIndex(id => old.includes(id))
  if (first < 0) return queue
  const result: string[] = []
  queue.forEach((id, index) => {
    if (index === first) result.push(...fresh)
    else if (!old.includes(id)) result.push(id)
  })
  return result
}

/** The next position after `from` whose line is still waiting (`open`), else simply the next one; null at the end. */
export function nextWaiting(count: number, from: number, open: (index: number) => boolean): number | null {
  for (let index = from + 1; index < count; index++) if (open(index)) return index
  return from + 1 < count ? from + 1 : null
}

/**
 * Current lines by the id of the revision they replaced (one hop of a revision chain), for `resolveLine`. Both parts of a
 * split name the original as parent: the earlier part stands for it.
 */
export function byParent<T extends Pick<TranscriptSegment, 'parent_id' | 'start_time'>>(lines: T[]): Map<string, T> {
  const result = new Map<string, T>()
  for (const line of lines) {
    if (!line.parent_id) continue
    const known = result.get(line.parent_id)
    if (!known || line.start_time < known.start_time) result.set(line.parent_id, line)
  }
  return result
}

/**
 * The part of the audio shown around a line: from the start of the `around`-th line before it to the end of the `around`-th
 * line after it (so several waves stay visible), at most `reach` seconds each way.
 */
export function windowAround(lines: Pick<Line, 'start_time' | 'end_time'>[], index: number, reach = 12, pad = 0.4, around = 3): Span {
  const line = lines[index]
  const previous = lines[Math.max(0, index - around)], next = lines[Math.min(lines.length - 1, index + around)]
  const before = index > 0 ? previous : null, after = index < lines.length - 1 ? next : null
  const start = Math.max(0, Math.min(line.start_time - pad, before ? Math.max(before.start_time, line.start_time - reach) : line.start_time - pad))
  const end = Math.max(line.end_time + pad, after ? Math.min(after.end_time, line.end_time + reach) : line.end_time + pad)
  return { start: Math.round(start * 100) / 100, end: Math.round(end * 100) / 100 }
}

type Evidence = { evidence?: [string, number][]; qwen?: { speaker?: string | null } }

/**
 * The characters the line's evidence points at, best first: its current guess, the voice matches (best three), and Qwen's
 * choice by name. Only characters of the project; each once.
 */
export function suggestedCharacters(line: Pick<TranscriptSegment, 'character_context_id' | 'evidence_json'>, characters: Pick<ContextItem, 'id' | 'title'>[]): string[] {
  const known = new Set(characters.map(item => item.id))
  const byName = new Map(characters.map(item => [item.title.trim().toLowerCase(), item.id]))
  let evidence: Evidence = {}
  try { evidence = line.evidence_json ? JSON.parse(line.evidence_json) || {} : {} } catch { evidence = {} }
  const result: string[] = []
  const add = (id: string | null | undefined) => { if (id && known.has(id) && !result.includes(id)) result.push(id) }
  add(line.character_context_id)
  for (const entry of Array.isArray(evidence.evidence) ? evidence.evidence.slice(0, 3) : []) if (Array.isArray(entry)) add(entry[0])
  const qwen = evidence.qwen?.speaker
  if (typeof qwen === 'string') add(byName.get(qwen.trim().toLowerCase()))
  return result
}

/** How many current lines of the episode each character speaks. */
export function lineCounts(segments: Pick<Line, 'character_context_id' | 'deleted' | 'superseded_by'>[]): Map<string, number> {
  const counts = new Map<string, number>()
  for (const line of segments) if (isCurrent(line) && line.character_context_id) counts.set(line.character_context_id, (counts.get(line.character_context_id) ?? 0) + 1)
  return counts
}

export type Tile = { id: string; title: string; card: boolean; suggested: boolean; lines: number }

/**
 * The grid's order: suggested characters (evidence order), then the registered characters most heard in this episode, then
 * the others by name; the Unregistered cards after them by number. Keys follow this order, so the likely speakers sit under
 * the first number keys.
 */
export function gridOrder(characters: Pick<ContextItem, 'id' | 'title' | 'unregistered'>[], suggested: string[], counts: ReadonlyMap<string, number>): Tile[] {
  const tile = (item: Pick<ContextItem, 'id' | 'title' | 'unregistered'>): Tile => ({ id: item.id, title: item.title, card: !!item.unregistered, suggested: suggested.includes(item.id), lines: counts.get(item.id) ?? 0 })
  const byId = new Map(characters.map(item => [item.id, item]))
  const first = suggested.flatMap(id => byId.get(id) ? [tile(byId.get(id)!)] : [])
  const rest = characters.filter(item => !suggested.includes(item.id)).map(tile)
  const name = (a: Tile, b: Tile) => a.title.localeCompare(b.title, undefined, { sensitivity: 'base', numeric: true })
  const registered = rest.filter(item => !item.card).sort((a, b) => b.lines - a.lines || name(a, b))
  const numbered = rest.filter(item => item.card).sort(name)
  return [...first, ...registered, ...numbered]
}

/** Letters the review keeps for itself: E edit, L leave as it is, R replay, U new Unregistered card. */
export const RESERVED = new Set(['e', 'l', 'r', 'u'])
/** The tile keys in order: the digits 1–9 and 0, then the letters on a keyboard's rows that the review does not use. */
export const TILE_KEYS = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0', ...'qwtyiopasdfghjkzxcvbnm'.split('').filter(key => !RESERVED.has(key))]

export const keyFor = (index: number): string | null => TILE_KEYS[index] ?? null

/**
 * The tile a key press picks, from `KeyboardEvent.code` so Shift (whole voice) and non-Latin layouts still map
 * (`Digit1`, `KeyQ`). -1 when the key is not a tile key.
 */
export function tileForCode(code: string): number {
  const digit = /^(?:Digit|Numpad)(\d)$/.exec(code)
  if (digit) return TILE_KEYS.indexOf(digit[1])
  const letter = /^Key([A-Z])$/.exec(code)
  return letter ? TILE_KEYS.indexOf(letter[1].toLowerCase()) : -1
}

/** Open lines of one diarization voice in the episode (what assign-voice would change). */
export function openOfVoice(segments: (Line & Pick<TranscriptSegment, 'speaker_label'>)[], label: string): number {
  return segments.filter(line => isCurrent(line) && (line.speaker_label || '') === label && speakerOpen(line)).length
}

/** The id of the active cut a moment falls in (cuts in timeline order), for the frame and the cut link. */
export function cutAt<T extends { start_time: number; end_time: number }>(cuts: T[], time: number): T | null {
  let low = 0, high = cuts.length - 1
  while (low <= high) {
    const middle = (low + high) >> 1
    const cut = cuts[middle]
    if (time < cut.start_time) high = middle - 1
    else if (time >= cut.end_time) low = middle + 1
    else return cut
  }
  return null
}

/** Opens the speaker review from anywhere (the cut dialog's line list, the Audio tab); App.tsx listens. */
export const SPEAKER_REVIEW_EVENT = 'framewise:speaker-review'
export function requestSpeakerReview(lineId: string | null) {
  window.dispatchEvent(new CustomEvent(SPEAKER_REVIEW_EVENT, { detail: { lineId } }))
}
