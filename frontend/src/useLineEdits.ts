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
    try { return await send<T>(path, method, body) }
    catch (err) { toast({ message: (err as Error).message, tone: 'error' }); return null }
  }
  /** Like `request`, but a failure is thrown to the caller (which says what was not saved). */
  async function send<T>(path: string, method: string, body?: unknown): Promise<T> {
    setWorking(true)
    try { return await api<T>(path, { method, ...(body === undefined ? {} : { body: JSON.stringify(body) }) }) }
    finally { setWorking(false) }
  }
  // Timing saves run one after another, and each follows the revisions the earlier ones wrote (`revised`, old id → new line),
  // so a quick second change never writes to a line that was already replaced before the transcript reloads.
  const revised = useRef(new Map<string, TranscriptSegment>())
  const flushLatest = useRef<() => void>(() => {})
  const latest = (line: TranscriptSegment) => { let item = line; for (let hop = 0; hop < 32 && revised.current.has(item.id); hop++) item = revised.current.get(item.id)!; return item }
  const latestId = (id: string) => { let key = id; for (let hop = 0; hop < 32 && revised.current.has(key); hop++) key = revised.current.get(key)!.id; return key }
  const chain = useRef<Promise<unknown>>(Promise.resolve())
  /**
   * Every write runs here, one after another, so a quick second change (a speaker right after a retime, a merge right after
   * a speaker) always writes to the revision the first one returned, never to a line the server already replaced (409).
   */
  function queued<T>(task: () => Promise<T>): Promise<T> {
    flushLatest.current()
    const run = chain.current.then(task)
    chain.current = run.catch(() => {})
    return run
  }
  /** Records revisions saved elsewhere (the caller's own request), so later writes follow them. */
  function note(old: TranscriptSegment[], next: TranscriptSegment[]) {
    old.forEach((item, position) => { const to = next[position] ?? next[0]; if (to) revised.current.set(item.id, to) })
  }
  // A timing not saved yet (or saving): drawn on the graph at once. Keyed by the line it was made on.
  const [preview, setPreview] = useState<{ id: string; span: Span } | null>(null)
  function commitSpan(line: TranscriptSegment, span: Span) {
    const run = chain.current.then(async () => {
      const target = latest(line)
      if (target.start_time === span.start && target.end_time === span.end) return
      const result = await request<TranscriptSegment>(`/transcript-segments/${encodeURIComponent(target.id)}`, 'PUT', { ...bodyOf(target), start_time: span.start, end_time: span.end })
      if (!result) { setPreview(null); return }
      note([target], [result])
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
  flushLatest.current = flushGrow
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
  /**
   * Saves the draft; `speaker` also names who speaks it (a face picked while the words were being typed: one save for both).
   * Returns the saved line, null when nothing was saved.
   */
  async function save(speaker?: { character_context_id: string | null }): Promise<TranscriptSegment | null> {
    const current = draft
    if (!current || !current.text.trim() || current.end <= current.start) return null
    const body: LineBody = { start_time: current.start, end_time: current.end, text: current.text.trim(), speaker_label: current.speaker_label, character_context_id: speaker ? speaker.character_context_id : current.character_context_id }
    const sources = current.kind === 'edit' ? lines.filter(line => line.id === current.id) : current.kind === 'merge' ? lines.filter(line => current.ids.includes(line.id)) : []
    const outcome = await queued(async () => {
      const old = sources.map(latest)
      const result = current.kind === 'edit' ? await request<TranscriptSegment>(`/transcript-segments/${encodeURIComponent(old[0]?.id ?? current.id!)}`, 'PUT', body)
        : current.kind === 'new' ? await request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript`, 'POST', body)
        : await request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript/merge`, 'POST', { segment_ids: old.map(line => line.id), text: body.text, speaker_label: body.speaker_label, character_context_id: body.character_context_id })
      if (result) note(old, old.map(() => result))
      return result ? { old, result } : null
    })
    if (!outcome) return null
    setDraft(existing => existing === current ? null : existing); setSelected([outcome.result.id]); replaced(outcome.old, [outcome.result])
    return outcome.result
  }

  /** Saves a line's speaker (and `left_unknown`), in order with the other writes. Throws when it was not saved. */
  function saveSpeaker(line: TranscriptSegment, characterId: string | null, leftUnknown = false): Promise<TranscriptSegment> {
    return queued(async () => {
      const target = latest(line)
      const result = await send<TranscriptSegment>(`/transcript-segments/${encodeURIComponent(target.id)}`, 'PUT', { ...bodyOf(target), character_context_id: characterId, left_unknown: leftUnknown })
      note([target], [result])
      replaced([target], [result])
      return result
    })
  }
  /** The person accepts each line's speaker as it is. Throws when the request failed. */
  function confirm(targets: TranscriptSegment[]): Promise<number> {
    return queued(async () => {
      const current = targets.map(latest)
      const answer = await send<{ confirmed: number; lines?: { replaces: string; line: TranscriptSegment }[] }>(`/episodes/${encodeURIComponent(episodeId)}/transcript/confirm-speakers`, 'POST', { segment_ids: current.map(line => line.id) })
      const byOld = new Map(current.map(line => [line.id, line]))
      const pairs = (answer.lines ?? []).filter(item => byOld.has(item.replaces))
      if (pairs.length) {
        const old = pairs.map(item => byOld.get(item.replaces)!), next = pairs.map(item => item.line)
        note(old, next); onReplaced?.(old, next)
      }
      onChanged()
      return answer.confirmed
    })
  }
  /** Joins a line with the one after it. Same speaker: saved at once; different speakers: a merge draft to pick who speaks. */
  function mergeNext(line: TranscriptSegment) {
    const target = latest(line)
    const position = lines.findIndex(item => item.id === target.id || item.id === line.id)
    const following = position >= 0 ? lines[position + 1] : undefined
    if (!following) return
    const pair = [lines[position], following]
    const same = pair[0].character_context_id === pair[1].character_context_id && pair[0].speaker_label === pair[1].speaker_label
    if (!same) {
      setSelected(pair.map(item => item.id))
      const base = { start: Math.min(...pair.map(item => item.start_time)), end: Math.max(...pair.map(item => item.end_time)), text: mergeText(pair.map(item => item.text)), speaker_label: pair[0].speaker_label, character_context_id: pair[0].character_context_id }
      setDraft({ kind: 'merge', id: null, ids: pair.map(item => item.id), ...base, base })
      toast({ message: 'The two lines have different speakers: pick who speaks the merged line, then save.' })
      return
    }
    void queued(async () => {
      const old = pair.map(latest)
      const result = await request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript/merge`, 'POST', { segment_ids: old.map(item => item.id), text: mergeText(old.map(item => item.text)), speaker_label: old[0].speaker_label, character_context_id: old[0].character_context_id })
      if (!result) return
      note(old, old.map(() => result)); setSelected([result.id]); replaced(old, [result])
    })
  }
  /** Splits a line at every pause inside it (the server finds them: line_pauses.py). */
  function splitPauses(line: TranscriptSegment) {
    if (draft) { toast({ message: 'Save or cancel the line you are editing first.' }); return }
    void queued(async () => {
      const target = latest(line)
      const result = await request<TranscriptSegment[]>(`/transcript-segments/${encodeURIComponent(target.id)}/split-pauses`, 'POST', {})
      if (!result?.length) return
      note([target], result); setSelected([result[0].id]); replaced([target], result)
      toast({ tone: 'success', duration: 2500, message: `Split into ${result.length} lines at the pauses.` })
    })
  }
  async function split(caret: number) {
    const line = draft?.kind === 'edit' ? lines.find(item => item.id === draft.id) : null
    if (!draft || !line) return
    const at = splitTime(line, draft.text, caret)
    if (at === null) { toast({ message: 'Put the text cursor inside the sentence to split it there.' }); return }
    const text = draft.text
    const outcome = await queued(async () => {
      const target = latest(line)
      const result = await request<TranscriptSegment[]>(`/transcript-segments/${encodeURIComponent(target.id)}/split`, 'POST', { at, left: { text: text.slice(0, caret).trim() }, right: { text: text.slice(caret).trim() } })
      if (result) note([target], result)
      return result ? { target, result } : null
    })
    if (outcome) { setDraft(null); setSelected([outcome.result[0].id]); replaced([outcome.target], outcome.result) }
  }
  /** Deletes `target` (any line shown), else the line being edited; an Undo toast posts it back. */
  async function remove(target?: TranscriptSegment) {
    const first = target ? latest(target) : draft?.kind === 'edit' ? lines.find(item => item.id === draft.id) : null
    if (!first) return
    // A longer/shorter step still waiting for this line would write to a deleted line: drop it.
    if (growing.current && latest(growing.current.line).id === first.id) { window.clearTimeout(growing.current.timer); growing.current = null; setPreview(null) }
    const line = await queued(async () => {
      const current = latest(first)
      return await request(`/transcript-segments/${encodeURIComponent(current.id)}`, 'DELETE') === null ? null : current
    })
    if (!line) return
    setDraft(current => !current || (current.kind === 'edit' && current.id === line.id) || (current.kind === 'merge' && current.ids.includes(line.id)) ? null : current)
    setSelected(current => current.filter(id => id !== line.id && id !== target?.id)); replaced([line], [])
    const undo = async () => { const back = await queued(() => request<TranscriptSegment>(`/episodes/${encodeURIComponent(episodeId)}/transcript`, 'POST', bodyOf(line))); if (back) replaced([], [back]) }
    toast({ message: 'Line deleted.', tone: 'success', action: { label: 'Undo', run: () => void undo() } })
  }

  const editing = draft?.kind === 'edit' ? lines.find(item => item.id === draft.id) : null
  const canSplit = !!editing && draft!.start === editing.start_time && draft!.end === editing.end_time
  const picked = draft?.kind === 'merge' ? lines.filter(item => draft.ids.includes(item.id)) : []
  const mixedSpeakers = picked.some(item => item.character_context_id !== picked[0].character_context_id || item.speaker_label !== picked[0].speaker_label)

  return { selected, setSelected, live, draft, setDraft, working, handles, bands, playable, canSplit, mixedSpeakers, edit, add, merge, save, split, remove, grow, spanOf, saveSpeaker, confirm, mergeNext, splitPauses, latest }
}
