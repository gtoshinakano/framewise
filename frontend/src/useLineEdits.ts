import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { api, type Cut, type TranscriptSegment, type Waveform } from './api'
import type { Band, Handles } from './CutWaveform'
import { binsFor, mergeText, newLineSpan, overviewBars, speakerColor, splitTime, widenSpan, type Span } from './lineEditView'
import { useToast } from './Toasts'
import { draftDirty, type Draft } from './TranscriptLines'

// The line editing and playback that the cut dialog's line editor (CutLineEditor.tsx) and the speaker review
// (SpeakerReviewDialog.tsx) share: one place for the requests, the draft and the audio element.

type LineBody = { start_time: number; end_time: number; text: string; speaker_label: string; character_context_id: string | null }
export const bodyOf = (line: TranscriptSegment): LineBody => ({ start_time: line.start_time, end_time: line.end_time, text: line.text, speaker_label: line.speaker_label, character_context_id: line.character_context_id })

// ---- Waveform peaks: one request per window, kept for the session (a few hundred numbers each). ----

const PEAKS_KEPT = 80
const NO_SPANS: Span[] = []
type Peaks = { peaks: number[]; vocals: number[] | null; ranges: Span[] }
const peakCache = new Map<string, Promise<Peaks>>()
// The windows whose peaks already arrived, so a window seen before draws its detail on the first render (no overview flash).
const peakValues = new Map<string, Peaks>()

/**
 * The detailed peaks of exactly `view`, from the 16 kHz audio, and of the voice track over the same bins when `vocals` names
 * its current version (vocal_track.py); cached, so walking back and forth asks once per window.
 */
export function loadPeaks(episodeId: string, view: Span, vocals: string | null = null): Promise<Peaks> {
  const key = `${episodeId}:${view.start}:${view.end}:${vocals ?? ''}`
  const known = peakCache.get(key)
  if (known) { peakCache.delete(key); peakCache.set(key, known); return known }
  const request = api<{ peaks: number[]; vocals?: number[] | null; ranges?: Span[] }>(`/episodes/${encodeURIComponent(episodeId)}/waveform-range?start=${view.start}&end=${view.end}&bins=${binsFor(view)}${vocals ? '&vocals=true' : ''}`)
    .then(result => { const value = { peaks: result.peaks, vocals: result.vocals ?? null, ranges: result.ranges ?? [] }; peakValues.set(key, value); return value })
    .catch(() => { peakCache.delete(key); return { peaks: [] as number[], vocals: null, ranges: [] as Span[] } })
  peakCache.set(key, request)
  while (peakCache.size > PEAKS_KEPT) { const oldest = peakCache.keys().next().value!; peakCache.delete(oldest); peakValues.delete(oldest) }
  return request
}

/** The bars to draw for `view`: the detailed peaks once they are here, the episode overview until then; `voices` once the voice track is. */
export function useWaveformPeaks(episodeId: string, view: Span, available: boolean, waveform: Waveform | null, vocals: string | null = null) {
  const key = `${episodeId}:${view.start}:${view.end}:${vocals ?? ''}`
  const [fine, setFine] = useState<{ key: string; peaks: Peaks } | null>(null)
  useEffect(() => {
    if (!available || view.end <= view.start) return
    let current = true
    void loadPeaks(episodeId, view, vocals).then(peaks => { if (current) setFine({ key, peaks }) })
    return () => { current = false }
  }, [available, episodeId, key])
  const here = fine?.key === key ? fine.peaks : available ? peakValues.get(key) ?? null : null
  const fineHere = here?.peaks ?? null
  const bars = useMemo(() => fineHere?.length ? fineHere : overviewBars(waveform, view, 100), [fineHere, waveform, view])
  // OP, ED and repeated stretches (audio ranges): transcription leaves them out, so their singing is never a missed line.
  return { bars, fine: fineHere, voices: fineHere?.length ? here?.vocals ?? null : null, songs: here?.ranges ?? NO_SPANS }
}

// ---- Playback of the episode audio between two times. ----

/**
 * One `<audio>` element (render it with `ref={player.audio}`) that plays a range of the episode audio and stops at its end.
 * `onStart` runs whenever it starts playing (the cut dialog pauses its video then).
 */
export function useLinePlayer(onStart?: () => void) {
  const audio = useRef<HTMLAudioElement>(null)
  const stopAt = useRef<number | null>(null)
  const started = useRef(onStart); started.current = onStart
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [element, setElement] = useState<HTMLAudioElement | null>(null)
  // The element can mount after the hook (audio not ready yet), so the listeners follow it. Layout effects, so they are on
  // the element before a play() started on arrival fires its event.
  useLayoutEffect(() => { if (audio.current !== element) setElement(audio.current) })
  useLayoutEffect(() => {
    if (!element) return
    let frame = 0
    const tick = () => {
      setTime(element.currentTime)
      if (stopAt.current !== null && element.currentTime >= stopAt.current) { element.pause(); return }
      frame = requestAnimationFrame(tick)
    }
    const onPlay = () => { setPlaying(true); started.current?.(); cancelAnimationFrame(frame); frame = requestAnimationFrame(tick) }
    const onPause = () => { setPlaying(false); cancelAnimationFrame(frame); setTime(element.currentTime); stopAt.current = null }
    element.addEventListener('play', onPlay); element.addEventListener('pause', onPause); element.addEventListener('ended', onPause)
    return () => { cancelAnimationFrame(frame); element.removeEventListener('play', onPlay); element.removeEventListener('pause', onPause); element.removeEventListener('ended', onPause) }
  }, [element])
  const toast = useToast()
  const playFrom = useCallback((start: number, end: number) => {
    const player = audio.current
    if (!player) return
    player.currentTime = start
    stopAt.current = end
    setTime(start)
    void player.play().catch(err => { if ((err as Error).name !== 'AbortError') toast({ message: (err as Error).message || 'The audio could not be played', tone: 'error' }) })
  }, [toast])
  const pause = useCallback(() => { audio.current?.pause() }, [])
  /** Moves the playhead; while playing, it then plays on to `end`. */
  const seek = useCallback((to: number, end: number | null) => {
    const player = audio.current
    if (player) { player.currentTime = to; if (!player.paused) stopAt.current = end }
    setTime(to)
  }, [])
  const stop = useCallback(() => { audio.current?.pause(); stopAt.current = null }, [])
  return { audio, playing, time, playFrom, pause, seek, stop }
}

// ---- Editing: the draft (edit, new, merge), saving, split, delete, retime. ----

type Options = {
  episodeId: string
  /** The current lines shown, in time order. */
  lines: TranscriptSegment[]
  /** The waveform's window (handles of an existing line move inside it). */
  view: Span
  /** Where a new line may lie (the cut, in the cut dialog). */
  bounds: Pick<Cut, 'start_time' | 'end_time'>
  names: ReadonlyMap<string, string>
  onChanged: () => void
  /** Called after a save with the lines it replaced and the lines that replace them (none for a delete). */
  onReplaced?: (old: TranscriptSegment[], replacements: TranscriptSegment[]) => void
}

export function useLineEdits({ episodeId, lines, view, bounds, names, onChanged, onReplaced }: Options) {
  const toast = useToast()
  const [selected, setSelected] = useState<string[]>([])
  const [draft, setDraft] = useState<Draft | null>(null)
  const [working, setWorking] = useState(false)
  // A new line's id reaches the list a moment after it was saved, so ids that are not there (yet) are simply not shown.
  const live = useMemo(() => selected.filter(id => lines.some(line => line.id === id)), [selected, lines])
  const boundSpan = useMemo<Span>(() => ({ start: bounds.start_time, end: bounds.end_time }), [bounds.start_time, bounds.end_time])
  const replaced = (old: TranscriptSegment[], next: TranscriptSegment[]) => { onReplaced?.(old, next); onChanged() }

  async function request<T>(path: string, method: string, body?: unknown): Promise<T | null> {
    setWorking(true)
    try { return await api<T>(path, { method, ...(body === undefined ? {} : { body: JSON.stringify(body) }) }) }
    catch (err) { toast({ message: (err as Error).message, tone: 'error' }); return null }
    finally { setWorking(false) }
  }
  // Timing saves run one after another, and each follows the revisions the earlier ones wrote (`revised`, old id → new line),
  // so a quick second change never writes to a line that was already replaced before the transcript reloads.
  const revised = useRef(new Map<string, TranscriptSegment>())
  const latest = (line: TranscriptSegment) => { let item = line; for (let hop = 0; hop < 32 && revised.current.has(item.id); hop++) item = revised.current.get(item.id)!; return item }
  const latestId = (id: string) => { let key = id; for (let hop = 0; hop < 32 && revised.current.has(key); hop++) key = revised.current.get(key)!.id; return key }
  const chain = useRef<Promise<unknown>>(Promise.resolve())
  // A timing not saved yet (or saving): drawn on the graph at once. Keyed by the line it was made on.
  const [preview, setPreview] = useState<{ id: string; span: Span } | null>(null)
  function commitSpan(line: TranscriptSegment, span: Span) {
    const run = chain.current.then(async () => {
      const target = latest(line)
      if (target.start_time === span.start && target.end_time === span.end) return
      const result = await request<TranscriptSegment>(`/transcript-segments/${encodeURIComponent(target.id)}`, 'PUT', { ...bodyOf(target), start_time: span.start, end_time: span.end })
      if (!result) { setPreview(null); return }
      revised.current.set(target.id, result)
      setSelected(current => current.includes(target.id) || current.includes(line.id) ? [result.id] : current)
      replaced([target], [result])
    })
    chain.current = run.catch(() => {})
    return run
  }
  async function commitTiming(line: TranscriptSegment, edge: 'start' | 'end', value: number) {
    const target = latest(line)
    await commitSpan(line, { start: target.start_time, end: target.end_time, [edge]: value } as Span)
  }

  // Making a line bigger (or smaller) by key or button: every press shows at once, one save after a short pause.
  const growing = useRef<{ line: TranscriptSegment; span: Span; timer: number } | null>(null)
  function flushGrow() {
    const pending = growing.current
    if (!pending) return
    window.clearTimeout(pending.timer)
    growing.current = null
    void commitSpan(pending.line, pending.span)
  }
  const flushLatest = useRef(flushGrow); flushLatest.current = flushGrow
  useEffect(() => () => flushLatest.current(), [])
  function grow(line: TranscriptSegment, by: number) {
    if (draft) {
      if (draft.kind === 'merge') return
      const span = widenSpan({ start: draft.start, end: draft.end }, by)
      setDraft({ ...draft, ...span })
      return
    }
    const target = latest(line)
    if (growing.current && latest(growing.current.line).id !== target.id) flushGrow()
    const base = growing.current?.span ?? (preview && latestId(preview.id) === target.id ? preview.span : { start: target.start_time, end: target.end_time })
    const span = widenSpan(base, by)
    window.clearTimeout(growing.current?.timer)
    growing.current = { line: target, span, timer: window.setTimeout(() => flushLatest.current(), 450) }
    setPreview({ id: target.id, span })
  }
  /** The whole line moved to `span` (dragged on the graph). */
  function move(line: TranscriptSegment, span: Span) {
    setPreview({ id: latest(line).id, span })
    return commitSpan(line, span)
  }
  // The preview leaves once the lines shown carry it (or nothing waits any more).
  useEffect(() => {
    if (!preview || growing.current) return
    const id = latestId(preview.id)
    const shown = lines.find(line => line.id === id)
    if (shown && shown.start_time === preview.span.start && shown.end_time === preview.span.end) setPreview(null)
  }, [lines, preview])
  const spanOf = (line: TranscriptSegment): Span => preview && latestId(preview.id) === latest(line).id ? preview.span : { start: line.start_time, end: line.end_time }

  // What is being timed: the open draft, else the one selected line.
  const single = !draft && live.length === 1 ? lines.find(line => line.id === live[0]) || null : null
  const handles: Handles | null = draft
    ? draft.kind === 'merge' ? null : { id: draft.kind === 'edit' ? draft.id! : '__draft', span: { start: draft.start, end: draft.end }, bounds: draft.kind === 'new' ? boundSpan : view, onCommit: (edge, value) => setDraft({ ...draft, [edge]: value }), onMove: span => setDraft({ ...draft, ...span }) }
    : single ? { id: single.id, span: spanOf(single), bounds: view, onCommit: (edge, value) => commitTiming(single, edge, value), onMove: span => move(single, span) } : null

  const bands = useMemo<Band[]>(() => {
    const result: Band[] = []
    for (const line of lines) {
      if (draft?.kind === 'merge' && draft.ids.includes(line.id)) continue
      const editing = draft?.kind === 'edit' && draft.id === line.id
      const name = (line.character_context_id && names.get(line.character_context_id)) || line.speaker_label || 'Unknown speaker'
      result.push({ id: line.id, span: editing ? { start: draft.start, end: draft.end } : spanOf(line), color: speakerColor(name), selected: editing || live.includes(line.id), label: `${name}: ${line.text}` })
    }
    if (draft && draft.kind !== 'edit') {
      const name = (draft.character_context_id && names.get(draft.character_context_id)) || draft.speaker_label || 'Unknown speaker'
      result.push({ id: '__draft', span: { start: draft.start, end: draft.end }, color: speakerColor(name), selected: true, label: draft.kind === 'new' ? 'New line' : 'Merged line' })
    }
    return result
  }, [lines, live, draft, names, preview])
  const playable = draft ? { start: draft.start, end: draft.end } : live.length ? (() => { const picked = lines.filter(line => live.includes(line.id)); return { start: Math.min(...picked.map(line => line.start_time)), end: Math.max(...picked.map(line => line.end_time)) } })() : null

  function edit(line: TranscriptSegment) {
    if (draft && draftDirty(draft)) { toast({ message: 'Save or cancel the line you are editing first.' }); return }
    const base = { start: line.start_time, end: line.end_time, text: line.text, speaker_label: line.speaker_label, character_context_id: line.character_context_id }
    setDraft({ kind: 'edit', id: line.id, ids: [], ...base, base })
    setSelected([line.id])
  }
  /** A new line at the playhead, or over `over` (voice no line covers) kept inside the bounds. */
  function add(playhead: number, over?: Span) {
    const inside = over && { start: Math.max(bounds.start_time, over.start), end: Math.min(bounds.end_time, over.end) }
    const span = inside && inside.end - inside.start >= 0.1 ? { start: Math.round(inside.start * 1000) / 1000, end: Math.round(inside.end * 1000) / 1000 } : newLineSpan(bounds, playhead)
    const base = { start: span.start, end: span.end, text: '', speaker_label: '', character_context_id: null }
    setDraft({ kind: 'new', id: null, ids: [], ...base, base })
    setSelected([])
  }
  function merge() {
    const picked = lines.filter(line => live.includes(line.id))
    if (picked.length < 2) return
    const base = { start: Math.min(...picked.map(line => line.start_time)), end: Math.max(...picked.map(line => line.end_time)), text: mergeText(picked.map(line => line.text)), speaker_label: picked[0].speaker_label, character_context_id: picked[0].character_context_id }
    setDraft({ kind: 'merge', id: null, ids: picked.map(line => line.id), ...base, base })
  }
  async function save() {
    if (!draft || !draft.text.trim() || draft.end <= draft.start) return
    const body: LineBody = { start_time: draft.start, end_time: draft.end, text: draft.text.trim(), speaker_label: draft.speaker_label, character_context_id: draft.character_context_id }
    const result = draft.kind === 'edit' ? await request<TranscriptSegment>(`/transcript-segments/${encodeURIComponent(draft.id!)}`, 'PUT', body)
      : draft.kind === 'new' ? await request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript`, 'POST', body)
      : await request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript/merge`, 'POST', { segment_ids: draft.ids, text: body.text, speaker_label: body.speaker_label, character_context_id: body.character_context_id })
    if (!result) return
    const old = draft.kind === 'edit' ? lines.filter(line => line.id === draft.id) : draft.kind === 'merge' ? lines.filter(line => draft.ids.includes(line.id)) : []
    setDraft(null); setSelected([result.id]); replaced(old, [result])
  }
  async function split(caret: number) {
    const line = draft?.kind === 'edit' ? lines.find(item => item.id === draft.id) : null
    if (!draft || !line) return
    const at = splitTime(line, draft.text, caret)
    if (at === null) { toast({ message: 'Put the text cursor inside the sentence to split it there.' }); return }
    const result = await request<TranscriptSegment[]>(`/transcript-segments/${encodeURIComponent(line.id)}/split`, 'POST', { at, left: { text: draft.text.slice(0, caret).trim() }, right: { text: draft.text.slice(caret).trim() } })
    if (result) { setDraft(null); setSelected([result[0].id]); replaced([line], result) }
  }
  /** Deletes `target` (any line shown), else the line being edited; an Undo toast posts it back. */
  async function remove(target?: TranscriptSegment) {
    const first = target ? latest(target) : draft?.kind === 'edit' ? lines.find(item => item.id === draft.id) : null
    if (!first) return
    // A longer/shorter step still waiting for this line would write to a deleted line: drop it.
    if (growing.current && latest(growing.current.line).id === first.id) { window.clearTimeout(growing.current.timer); growing.current = null; setPreview(null) }
    await chain.current
    const line = latest(first)
    if (await request(`/transcript-segments/${encodeURIComponent(line.id)}`, 'DELETE') === null) return
    setDraft(current => !current || (current.kind === 'edit' && current.id === line.id) || (current.kind === 'merge' && current.ids.includes(line.id)) ? null : current)
    setSelected(current => current.filter(id => id !== line.id && id !== target?.id)); replaced([line], [])
    const undo = async () => { const back = await request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript`, 'POST', bodyOf(line)); if (back) replaced([], [back]) }
    toast({ message: 'Line deleted.', tone: 'success', action: { label: 'Undo', run: () => void undo() } })
  }

  const editing = draft?.kind === 'edit' ? lines.find(item => item.id === draft.id) : null
  const canSplit = !!editing && draft!.start === editing.start_time && draft!.end === editing.end_time
  const picked = draft?.kind === 'merge' ? lines.filter(item => draft.ids.includes(item.id)) : []
  const mixedSpeakers = picked.some(item => item.character_context_id !== picked[0].character_context_id || item.speaker_label !== picked[0].speaker_label)

  return { selected, setSelected, live, draft, setDraft, working, handles, bands, playable, canSplit, mixedSpeakers, edit, add, merge, save, split, remove, grow, spanOf }
}
