// Pure helpers of the dialogue editor: no React and no fetch, so the node tests can import them.
// How a line is played (on screen, off screen…) is not part of the dialogue: each shot decides it.
import type { Compilation, CompiledLine, CompiledVoice } from './sequenceApi'

export const NARRATOR = 'Narrator'
const MIN_LINE = 0.2

const round = (value: number) => Math.round(value * 1000) / 1000
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

/** Words of a line as parts, spread over its time in proportion to their characters (the server does the same when the text changed). */
export function spread(text: string, t0: number, t1: number) {
  const units = text.match(/[A-Za-z0-9']+|[^\sA-Za-z0-9']+/g)?.flatMap(token => /[぀-ヿ㐀-鿿]/.test(token) ? token.match(/.{1,3}/gu) || [] : [token]) || []
  const total = units.reduce((sum, unit) => sum + unit.length, 0)
  let cursor = t0
  return units.map((unit, index) => {
    const end = index === units.length - 1 ? t1 : cursor + (t1 - t0) * unit.length / total
    const part = { t0: round(cursor), t1: round(end), text: unit }
    cursor = end
    return part
  })
}

/** Move one edge of a line, keeping it at least 0.2 s long and inside the sequence. */
export function setEdge(line: CompiledLine, edge: 't0' | 't1', value: number, duration: number): CompiledLine {
  if (!Number.isFinite(value)) return line
  const next = edge === 't0' ? clamp(value, 0, line.t1 - MIN_LINE) : clamp(value, line.t0 + MIN_LINE, duration)
  return { ...line, [edge]: round(next) }
}

export function nudge(line: CompiledLine, edge: 't0' | 't1', delta: number, duration: number) {
  return setEdge(line, edge, line[edge] + delta, duration)
}

export function setText(line: CompiledLine, text: string): CompiledLine {
  return { ...line, text, parts: spread(text, line.t0, line.t1) }
}

/** Join a line with the next one into one utterance. */
export function mergeNext(lines: CompiledLine[], index: number): CompiledLine[] {
  const a = lines[index], b = lines[index + 1]
  if (!a || !b) return lines
  const joined = /[぀-ヿ㐀-鿿]$/.test(a.text) || /^[぀-ヿ㐀-鿿]/.test(b.text) ? a.text + b.text : `${a.text} ${b.text}`
  const merged: CompiledLine = { ...a, t1: Math.max(a.t1, b.t1), text: joined, original_text: `${a.original_text} ${b.original_text}`.trim(), parts: [...a.parts, ...b.parts],
    source_ids: [...a.source_ids, ...b.source_ids], subtitle_ids: [...new Set([...a.subtitle_ids, ...b.subtitle_ids])], continues_next: b.continues_next,
    subtitle_text: [a.subtitle_text, b.subtitle_text].filter(Boolean).join(' ') || null, character: a.character || b.character, character_context_id: a.character_context_id || b.character_context_id }
  return [...lines.slice(0, index), merged, ...lines.slice(index + 2)]
}

/** Split a line at a time: the text is cut where the time falls in proportion, and can then be corrected by hand. */
export function splitAt(lines: CompiledLine[], index: number, time: number): CompiledLine[] {
  const line = lines[index]
  if (!line || time < line.t0 + MIN_LINE || time > line.t1 - MIN_LINE) return lines
  const characters = [...line.text]
  const cut = clamp(Math.round(characters.length * (time - line.t0) / (line.t1 - line.t0)), 1, Math.max(1, characters.length - 1))
  const first = characters.slice(0, cut).join(''), second = characters.slice(cut).join('')
  const make = (part: Partial<CompiledLine>): CompiledLine => ({ ...line, continues_next: false, ...part, original_text: line.original_text, subtitle_text: line.subtitle_text })
  return [...lines.slice(0, index),
    make({ id: `${line.id}a`, t1: round(time), text: first, parts: spread(first, line.t0, round(time)), continues_next: true }),
    make({ id: `${line.id}b`, t0: round(time), text: second, parts: spread(second, round(time), line.t1) }),
    ...lines.slice(index + 1)]
}

const joinWords = (a: string, b: string) => {
  const left = a.trimEnd(), right = b.trim()
  if (!left || !right) return left || right
  return /[぀-ヿ㐀-鿿]$/.test(left) || /^[぀-ヿ㐀-鿿]/.test(right) ? left + right : `${left} ${right}`
}

/** Where a selection of a line's words can go: the start of the line moves to the previous line, the end to the next one.
 *  Spaces around the words count as their edge; a selection of the whole line, of nothing or of the middle goes nowhere. */
export function moveSide(text: string, start: number, end: number): 'previous' | 'next' | null {
  if (end <= start || !text.slice(start, end).trim()) return null
  const lead = text.length - text.trimStart().length, trail = text.trimEnd().length
  const atStart = start <= lead, atEnd = end >= trail
  if (atStart === atEnd) return null
  return atStart ? 'previous' : 'next'
}

/** Move the selected words at the start of a line to the end of the previous line, or those at its end to the start of the next one.
 *  The lines keep their times: a split at the right moment with the words cut in the wrong place is fixed by moving words. */
export function moveWords(lines: CompiledLine[], index: number, start: number, end: number): CompiledLine[] {
  const line = lines[index]
  if (!line) return lines
  const text = line.text.replace(/[\r\n]+/g, ' ')
  const side = moveSide(text, start, end)
  const other = side === 'previous' ? lines[index - 1] : side === 'next' ? lines[index + 1] : undefined
  if (!side || !other) return lines
  const moved = text.slice(start, end), rest = (text.slice(0, start) + text.slice(end)).trim()
  const target = side === 'previous' ? setText(other, joinWords(other.text, moved)) : setText(other, joinWords(moved, other.text))
  const source = setText(line, rest)
  return lines.map((item, at) => at === index ? source : item === other ? target : item)
}

/** Give every line of one voice label the same character, and record the decision in the voices table. */
export function applyVoice(content: Compilation, label: string, name: string | null, characters: { id: string; name: string }[]): Compilation {
  const person = name && name !== NARRATOR ? characters.find(item => item.name === name) : undefined
  const lines = content.lines.map(line => line.speaker_label === label ? { ...line, character: name, character_context_id: person?.id ?? null } : line)
  const voice: CompiledVoice = { speaker_label: label, character: name, character_context_id: person?.id ?? null, kind: name === NARRATOR ? 'narrator' : name ? 'character' : 'unknown', confidence: 'high', reason: 'Set by you' }
  const voices = content.voices.some(item => item.speaker_label === label) ? content.voices.map(item => item.speaker_label === label ? voice : item) : [...content.voices, voice]
  return { ...content, lines, voices }
}

export function setSpeaker(line: CompiledLine, name: string | null, characters: { id: string; name: string }[]): CompiledLine {
  const person = name && name !== NARRATOR ? characters.find(item => item.name === name) : undefined
  return { ...line, character: name, character_context_id: person?.id ?? null }
}

/** Problems the server would refuse, found on the client so a row can show them before saving. */
export function lineProblems(line: CompiledLine, duration: number): string[] {
  const problems: string[] = []
  if (!line.text.trim()) problems.push('Write the words, or delete the line')
  if (!(line.t0 >= 0 && line.t0 < line.t1 && line.t1 <= duration + 0.001)) problems.push(`Times must satisfy 0 ≤ start < end ≤ ${duration.toFixed(1)}`)
  return problems
}

export function problemsById(lines: CompiledLine[], duration: number) {
  const out: Record<string, string[]> = {}
  for (const line of lines) {
    const problems = lineProblems(line, duration)
    if (problems.length) out[line.id] = problems
  }
  return out
}

/** A line that a person should still look at. */
export function needsReview(line: CompiledLine) {
  return line.confidence === 'low' || !line.character || line.continues_next
}

export type Filter = 'all' | 'review' | 'changed'

/** The words differ from the recognised text; a line added by hand has none to differ from. */
export function changed(line: CompiledLine) {
  return !!line.original_text.trim() && line.text.trim() !== line.original_text.trim()
}

/** A line of a cut added at the end of the sequence (`newFrom`, seconds on the sequence clock, is where the range ended before);
 *  every word of such a line lies after that point, so its middle does too. */
export function isNew(line: CompiledLine, newFrom?: number | null) {
  return newFrom != null && (line.t0 + line.t1) / 2 >= newFrom
}

const toReview = (line: CompiledLine, newFrom?: number | null) => needsReview(line) || isNew(line, newFrom)

export function visibleLines(lines: CompiledLine[], filter: Filter, newFrom?: number | null) {
  return lines.filter(line => filter === 'all' || (filter === 'review' ? toReview(line, newFrom) : changed(line)))
}

export function counts(lines: CompiledLine[], newFrom?: number | null) {
  return { total: lines.length, review: lines.filter(line => toReview(line, newFrom)).length, changed: lines.filter(changed).length, added: lines.filter(line => isNew(line, newFrom)).length }
}

export type DiffPart = { text: string; kind: 'same' | 'del' | 'add' }

/** A character-level difference between two Japanese or Latin texts, as runs of unchanged, removed and added text. */
export function diff(before: string, after: string): DiffPart[] {
  const a = [...before], b = [...after]
  if (a.length * b.length > 250_000) return before === after ? [{ text: after, kind: 'same' }] : [{ text: before, kind: 'del' }, { text: after, kind: 'add' }]
  const table = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0))
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1])
  const parts: DiffPart[] = []
  const push = (kind: DiffPart['kind'], text: string) => { const last = parts[parts.length - 1]; if (last && last.kind === kind) last.text += text; else parts.push({ text, kind }) }
  let i = 0, j = 0
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { push('same', a[i]); i++; j++ }
    else if (table[i + 1][j] >= table[i][j + 1]) { push('del', a[i]); i++ }
    else { push('add', b[j]); j++ }
  }
  while (i < a.length) push('del', a[i++])
  while (j < b.length) push('add', b[j++])
  return parts
}

/** The speaker choices of a line: no one, the project's characters and the narrator. */
export function speakerOptions(characters: { id: string; name: string }[]) {
  return [{ value: '', label: 'Unknown speaker' }, ...characters.map(person => ({ value: person.name, label: person.name })), { value: NARRATOR, label: NARRATOR }]
}

/** The lines and voices as the server stores them: nothing but the compilation fields. */
export function payload(content: Compilation): Compilation {
  return { lines: content.lines, voices: content.voices, open_questions: content.open_questions }
}

export function sameContent(a: Compilation, b: Compilation) {
  return JSON.stringify(payload(a)) === JSON.stringify(payload(b))
}

/** The line being spoken at a sequence time, if any. */
export function lineAt(lines: CompiledLine[], time: number) {
  return lines.find(line => time >= line.t0 && time < line.t1)
}

/** A line the person added in this draft (the server numbers it C… once saved). */
export function handAdded(line: CompiledLine) {
  return line.id.startsWith('new')
}

/** Where a line added at `index` (before `lines[index]`) goes: the silence between its neighbours, from the playhead
 *  when it lies there, at most 3 s; else one second after the previous line (lines may overlap; the server sorts them by time). */
export function gapAt(lines: CompiledLine[], index: number, duration: number, playhead?: number) {
  const start = lines[index - 1]?.t1 ?? 0, end = lines[index]?.t0 ?? duration
  if (end - start >= MIN_LINE) {
    const from = playhead != null && playhead >= start && playhead <= end - MIN_LINE ? playhead : start
    return { t0: round(from), t1: round(Math.min(end, from + 3)) }
  }
  const t1 = Math.min(duration, start + 1)
  return { t0: round(Math.max(0, Math.min(start, t1 - 1))), t1: round(t1) }
}

let added = 0
/** Insert a new line before `lines[index]`; without `text` it is empty, so the row asks for the words before saving. */
export function insertLine(lines: CompiledLine[], index: number, at: { t0: number; t1: number; text?: string; speaker_label?: string; character?: string | null; character_context_id?: string | null }): CompiledLine[] {
  const taken = new Set(lines.map(line => line.id))
  let id = ''
  do { id = `new${++added}` } while (taken.has(id))
  const text = at.text ?? ''
  const line: CompiledLine = { id, t0: round(at.t0), t1: round(at.t1), text, original_text: text, subtitle_text: null, speaker_label: at.speaker_label ?? '',
    character: at.character ?? null, character_context_id: at.character_context_id ?? null, continues_next: false, confidence: 'high', note: '',
    source_ids: [], subtitle_ids: [], parts: text ? spread(text, at.t0, at.t1) : [] }
  const position = Math.max(0, Math.min(lines.length, index))
  return [...lines.slice(0, position), line, ...lines.slice(position)]
}

type SourceLine = { id: string; t0: number; t1: number; text: string; speaker_label: string }

/** Transcript lines no dialogue line covers any more (a line deleted by mistake), each with the position a restored
 *  copy takes in `lines`: before the first line whose middle comes after the transcript line's middle. */
export function uncovered(lines: CompiledLine[], source: SourceLine[], duration: number) {
  const out: { index: number; line: SourceLine }[] = []
  for (const item of source) {
    const length = item.t1 - item.t0
    if (!item.text.trim() || length <= 0 || item.t1 <= 0 || item.t0 >= duration) continue
    // Covered when dialogue lines hold at least half of its time (a merged or split line still holds it).
    const held = lines.reduce((sum, line) => sum + Math.max(0, Math.min(line.t1, item.t1) - Math.max(line.t0, item.t0)), 0)
    if (held >= 0.5 * length) continue
    const middle = (item.t0 + item.t1) / 2
    const index = lines.findIndex(line => (line.t0 + line.t1) / 2 > middle)
    out.push({ index: index < 0 ? lines.length : index, line: item })
  }
  return out
}

/** Undo history of the dialogue draft: whole snapshots, newest last. Edits of the same field in a row
 *  (typing words, nudging one edge) are one step while they keep coming within `MERGE_MS`. */
export type UndoStep<T> = { value: T; label: string; key?: string; at: number }
export type UndoHistory<T> = { past: UndoStep<T>[]; future: UndoStep<T>[] }
export const MERGE_MS = 1500
const MAX_STEPS = 200

export function emptyHistory<T>(): UndoHistory<T> { return { past: [], future: [] } }

/** Record `before` (the value an edit replaced); a new edit ends the redo branch. */
export function record<T>(history: UndoHistory<T>, before: T, label: string, now: number, key?: string): UndoHistory<T> {
  const last = history.past[history.past.length - 1]
  if (key && last && last.key === key && now - last.at < MERGE_MS) return { past: [...history.past.slice(0, -1), { ...last, at: now }], future: [] }
  return { past: [...history.past, { value: before, label, key, at: now }].slice(-MAX_STEPS), future: [] }
}

export function undoStep<T>(history: UndoHistory<T>, current: T) {
  const step = history.past[history.past.length - 1]
  if (!step) return null
  return { value: step.value, label: step.label, history: { past: history.past.slice(0, -1), future: [...history.future, { value: current, label: step.label, at: 0 }] } }
}

export function redoStep<T>(history: UndoHistory<T>, current: T) {
  const step = history.future[history.future.length - 1]
  if (!step) return null
  return { value: step.value, label: step.label, history: { past: [...history.past, { value: current, label: step.label, at: 0 }], future: history.future.slice(0, -1) } }
}
