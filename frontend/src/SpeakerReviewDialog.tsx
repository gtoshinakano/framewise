import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, AudioLines, Check, FoldHorizontal, Pause, Play, RotateCcw, UnfoldHorizontal, UserX, X } from 'lucide-react'
import { api, mediaUrl, type Cut, type TranscriptSegment, type Waveform } from './api'
import { CharacterGrid } from './CharacterGrid'
import { Avatar, useCharacterPictures } from './CharacterSelect'
import { CutWaveform } from './CutWaveform'
import { IconButton, Switch } from './EditorUi'
import { usePref } from './layoutPrefs'
import { contiguousRange, GROW_STEP, GROW_STEP_FAST, speakerColor, speakerConfidence, stamp, type Span } from './lineEditView'
import { chosenCharacter, useCharacters } from './runCache'
import {
  buildQueue, byParent, currentLines, cutAt, gridOrder, lineCounts, nextWaiting, openOfVoice, remapQueue, resolveLine,
  startIndex, suggestedCharacters, tileForCode, wantsLook, windowAround, withSaved,
} from './speakerQueueView'
import { useToast } from './Toasts'
import { TranscriptLines } from './TranscriptLines'
import { NEW_CARD, nextCardTitle } from './unregisteredView'
import { loadPeaks, useLineEdits, useLinePlayer, useWaveformPeaks } from './useLineEdits'
import { useEvent } from './useEvent'
import { useVocals, useWaveLayers, VocalsControl } from './VocalsControl'
import { playbackSource, uncoveredVoice } from './vocalsView'

type Props = {
  episodeId: string
  projectId: string
  transcript: TranscriptSegment[]
  /** Active cuts in timeline order. */
  cuts: Cut[]
  waveform: Waveform | null
  hasAudio: boolean
  preparing: boolean
  /** The line to start at; else the first waiting line after `time`. */
  start: string | null
  time: number
  onClose: () => void
  /** The line on screen, for the address. */
  onLine: (lineId: string | null) => void
  onChanged: () => void
  onOpenCut: (cut: Cut) => void
}

const PAD = 0.25
const frameUrl = (cut: Cut, time: number) => `/api/cuts/${cut.id}/boundary-preview-frame?time=${time.toFixed(3)}`
const prefetched = new Set<string>()
function prefetchFrame(url: string) {
  if (prefetched.has(url)) return
  prefetched.add(url)
  if (prefetched.size > 200) prefetched.delete(prefetched.values().next().value!)
  new Image().src = url
}

/**
 * The picture at the line. Moving fast between lines keeps the last picture on screen until the next one has loaded, instead
 * of a black box for every step.
 */
function FramePreview({ src, alt }: { src: string | null; alt: string }) {
  const [shown, setShown] = useState(src)
  useEffect(() => {
    if (!src || src === shown) return
    let current = true
    const image = new Image()
    const done = () => { if (current) setShown(src) }
    image.onload = done; image.onerror = done
    image.src = src
    if (image.complete) done()
    return () => { current = false }
  }, [src])
  return <div className="relative aspect-video overflow-hidden rounded-xl border border-[#303540] bg-black">
    {shown ? <img src={shown} alt={alt} className="h-full w-full object-contain" /> : <div className="muted grid h-full place-items-center text-xs">No cut here</div>}
    {src && src !== shown && <span className="absolute right-1.5 top-1.5 rounded bg-black/70 px-1.5 text-[10px] text-[#aeb5c1]">Loading…</span>}
  </div>
}

/** Who speaks at the playhead: face, name and words, drawn over the waveform where the playhead is. */
function SpeakerTag({ line, names, pictures }: { line: TranscriptSegment; names: ReadonlyMap<string, string>; pictures: Record<string, string> }) {
  const name = (line.character_context_id && names.get(line.character_context_id)) || line.speaker_label || 'Unknown speaker'
  const color = speakerColor(name)
  return <div className="flex max-w-[18rem] items-start gap-1.5 rounded-md border bg-[#0d1118]/90 p-1 shadow-lg" style={{ borderColor: color }}>
    <Avatar src={line.character_context_id ? pictures[line.character_context_id] : undefined} name={name} className="h-9 w-9" />
    <span className="min-w-0 flex-1">
      <span className="block truncate text-[10px] font-bold uppercase tracking-wide" style={{ color }}>{name}</span>
      <span className="line-clamp-2 block break-words text-[11px] leading-[1.3] text-[#e6e9ef]">{line.text}</span>
    </span>
  </div>
}

const typing = (target: EventTarget | null) => { const element = target as HTMLElement | null; return !!element && (element.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(element.tagName)) }

/**
 * Speaker review: one transcript line at a time. Arriving plays the line; a key (or a click on a face) names the speaker and
 * moves on to the next line that still waits. The lines around it can be retimed, split, merged and edited like in the cut
 * dialog (useLineEdits.ts). Saves show at once: the dialog follows each new revision itself and does not wait for the
 * transcript to reload.
 */
export function SpeakerReviewDialog({ episodeId, projectId, transcript, cuts, waveform, hasAudio, preparing, start, time, onClose, onLine, onChanged, onOpenCut }: Props) {
  const toast = useToast()
  const characters = useCharacters(projectId)
  const pictures = useCharacterPictures(projectId)
  const names = useMemo(() => new Map(characters.map(item => [item.id, item.title])), [characters])
  const [medium, setMedium] = usePref('speakerReview.medium', false)
  const [every, setEvery] = usePref('speakerReview.every', true)
  const [autoplay, setAutoplay] = usePref('speakerReview.autoplay', true)

  // Saves made here, until the reloaded transcript has them (speakerQueueView.resolveLine).
  // `sources`: the ids each saved revision replaced, to tell when the transcript has moved past it.
  type Local = { swap: Map<string, TranscriptSegment | null>; saved: Map<string, TranscriptSegment>; sources: Map<string, string[]> }
  const [local, setLocal] = useState<Local>(() => ({ swap: new Map(), saved: new Map(), sources: new Map() }))
  const current = useMemo(() => currentLines(transcript), [transcript])
  const lines = useMemo(() => withSaved(current, local.swap, local.saved), [current, local])
  const byId = useMemo(() => new Map(current.map(line => [line.id, line])), [current])
  const children = useMemo(() => byParent(current), [current])
  const resolve = useCallback((id: string) => resolveLine(id, byId, children, local.swap, local.saved), [byId, children, local])

  // The queue is taken once (and again when "check" lines are switched on or off), so settled lines stay reachable.
  // Queue and position are one state, changed with updaters: two saves answering before a render must not undo each other.
  const [nav, setNav] = useState<{ queue: string[]; index: number }>({ queue: [], index: 0 })
  const { queue, index } = nav
  const setIndex = useCallback((position: number) => setNav(state => state.index === position ? state : { ...state, index: position }), [])
  const built = useRef<string | null>(null)
  useEffect(() => {
    if (!transcript.length || built.current === `${medium}:${every}`) return
    const here = built.current === null ? start : queue[index] ? resolve(queue[index])?.id ?? null : null
    built.current = `${medium}:${every}`
    const next = buildQueue(lines, medium, here, every)
    setNav({ queue: next, index: startIndex(next, new Map(lines.map(item => [item.id, item])), here, time) })
  }, [transcript.length > 0, medium, every])

  const line = queue[index] ? resolve(queue[index]) : null
  // Safety net: a queued line that can no longer be found (deleted elsewhere) never leaves the review on an empty page; it
  // moves to the nearest line that still exists.
  const lost = !!transcript.length && queue.length > 0 && !line
  useEffect(() => {
    if (!lost) return
    for (let step = 1; step < queue.length; step++) {
      for (const position of [index + step, index - step]) if (position >= 0 && position < queue.length && resolve(queue[position])) { setIndex(position); return }
    }
  }, [lost, index, queue, resolve])
  // The address follows after a short pause: it re-renders the editor behind the dialog, too much for every quick step.
  useEffect(() => { const timer = window.setTimeout(() => onLine(line?.id ?? null), 400); return () => window.clearTimeout(timer) }, [line?.id])
  const at = line ? lines.findIndex(item => item.id === line.id) : -1
  const view = useMemo<Span>(() => at >= 0 ? windowAround(lines, at) : { start: 0, end: 1 }, [lines, at])
  const shown = useMemo(() => lines.filter(item => item.start_time < view.end && item.end_time > view.start), [lines, view])
  const bounds = useMemo(() => ({ start_time: view.start, end_time: view.end }), [view])
  const cut = line ? cutAt(cuts, (line.start_time + line.end_time) / 2) : null
  const waiting = useMemo(() => queue.reduce((count, id) => { const item = resolve(id); return count + (item && wantsLook(item, medium) ? 1 : 0) }, 0), [queue, resolve, medium])

  const latest = useRef({ resolve }); latest.current = { resolve }
  const replace = useCallback((old: TranscriptSegment[], next: TranscriptSegment[]) => {
    setLocal(state => {
      const swap = new Map(state.swap), saved = new Map(state.saved), sources = new Map(state.sources)
      old.forEach((item, position) => swap.set(item.id, next[position] ?? next[0] ?? null))
      for (const item of next) { saved.set(item.id, item); sources.set(item.id, old.map(source => source.id)) }
      return { swap, saved, sources }
    })
    // The queue keeps time order, and the line on screen stays on screen (or its first replacement does).
    setNav(state => {
      const list = state.queue, at = state.index, here = list[at]
      const timeOf = (id: string) => next.find(item => item.id === id)?.start_time ?? latest.current.resolve(id)?.start_time
      const updated = remapQueue(list, old.map(item => item.id), next.map(item => item.id), timeOf)
      if (updated === list) return state
      const replacedHere = old.some(item => item.id === here)
      const position = replacedHere ? updated.findIndex(id => next.some(item => item.id === id)) : updated.indexOf(here)
      return { queue: updated, index: position >= 0 ? position : Math.max(0, Math.min(at, updated.length - 1)) }
    })
  }, [])
  // A saved revision is dropped once the reloaded transcript has caught up with it: once it is current, or once the lines it
  // replaced are gone without it (changed again elsewhere). Swaps are kept for the whole session (a few ids each): they are
  // what the server answered, so they always lead from an old id to its newer revision, however many edits came after it,
  // while the transcript only links a current line to its direct parent.
  useEffect(() => {
    setLocal(state => {
      if (!state.saved.size) return state
      const keep = ([id]: [string, unknown]) => !byId.has(id) && (state.sources.get(id) ?? []).some(source => byId.has(source))
      const saved = new Map([...state.saved].filter(entry => keep(entry) || (!byId.has(entry[0]) && !(state.sources.get(entry[0]) ?? []).length)))
      if (saved.size === state.saved.size) return state
      return { swap: state.swap, saved, sources: new Map([...state.sources].filter(([id]) => saved.has(id))) }
    })
  }, [byId])

  const edits = useLineEdits({ episodeId, lines: shown, view, bounds, names, onChanged, onReplaced: replace })
  const { draft, setDraft, setSelected, live } = edits
  const grow = (by: number) => { if (line) edits.grow(line, by) }
  const lineSpan = line ? edits.spanOf(line) : null

  // Playback.
  const audioAvailable = hasAudio && !preparing
  const player = useLinePlayer()
  const vocals = useVocals(episodeId, audioAvailable)
  const [layers, setLayers] = useWaveLayers()
  const { bars, fine, voices, songs } = useWaveformPeaks(episodeId, view, audioAvailable, waveform, vocals.version)
  const gaps = useMemo(() => uncoveredVoice(voices, view, [...shown.map(item => ({ start: item.start_time, end: item.end_time })), ...songs]), [voices, view, shown, songs])
  const track = playbackSource(layers, vocals.ready)
  useEffect(() => { player.stop() }, [track])
  const playLine = useCallback(() => { if (line) player.playFrom(Math.max(0, line.start_time - PAD), line.end_time + PAD) }, [line, player.playFrom])
  // The playhead: where playback stopped or the waveform was clicked; before any of that, the line's start.
  const playhead = player.time > 0 ? player.time : line?.start_time ?? view.start
  const playFromPlayhead = useCallback(() => {
    const from = playhead >= view.start && playhead < view.end - 0.05 ? playhead : line?.start_time ?? view.start
    player.playFrom(from, view.end)
  }, [playhead, view, line, player.playFrom])
  const arrived = useRef<string | null>(null)
  useEffect(() => {
    // Keyed by the line, not its position: a line added before it shifts the position without arriving anywhere.
    const key = queue[index] ?? ''
    if (!line || arrived.current === key) return
    arrived.current = key
    // A click on another line's words moves here and opens it for editing in the same step: that draft stays.
    setDraft(current => current?.kind === 'edit' && current.id === line.id ? current : null); setSelected([line.id])
    if (autoplay && audioAvailable) playLine(); else { player.stop(); player.seek(line.start_time, null) }
  }, [index, queue[index], !!line])
  // The lines around this one (and the next waiting one) have their waveform and frame fetched ahead, so stepping either way
  // shows them at once. A short pause first, so holding an arrow key does not fire a request for every line it passes.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      const following = every ? null : nextWaiting(queue.length, index, position => { const item = resolve(queue[position]); return !!item && wantsLook(item, medium) })
      const positions = [...new Set([index + 1, index - 1, index + 2, following].filter((position): position is number => position !== null && position >= 0 && position < queue.length && position !== index))]
      for (const queued of positions) {
        const item = resolve(queue[queued])
        if (!item) continue
        const position = lines.findIndex(entry => entry.id === item.id)
        if (position >= 0 && audioAvailable) void loadPeaks(episodeId, windowAround(lines, position), vocals.version)
        const target = cutAt(cuts, (item.start_time + item.end_time) / 2)
        if (target) prefetchFrame(frameUrl(target, (item.start_time + item.end_time) / 2))
      }
    }, 120)
    return () => window.clearTimeout(timer)
  }, [index, queue, every, medium, audioAvailable, vocals.version])

  // A click on another line (graph or list) moves the review there, so any line can be checked or retimed.
  const focusLine = (id: string) => {
    const position = queue.findIndex(entry => resolve(entry)?.id === id)
    if (position >= 0 && position !== index) setIndex(position)
  }
  const pending = useRef(new Set<string>())
  const go = (position: number | null) => { if (position !== null && position >= 0 && position < queue.length) setIndex(position) }
  // The line under the playhead, shown over the waveform with its speaker's face and words, following the playhead.
  const speaking = useMemo(() => {
    let found: TranscriptSegment | null = null
    for (const item of shown) {
      const span = edits.spanOf(item)
      if (playhead >= span.start && playhead < span.end && (!found || item.id === line?.id || (found.id !== line?.id && item.start_time > found.start_time))) found = item
    }
    return found
  }, [shown, playhead, line?.id, edits.bands])
  const next = () => go(every ? index + 1 : nextWaiting(queue.length, index, position => { const item = resolve(queue[position]); return !!item && wantsLook(item, medium) && !pending.current.has(item.id) }))

  // Saving a speaker moves on at once; the request finishes in the background.
  const [busy, setBusy] = useState(false)
  async function putSpeaker(target: TranscriptSegment, characterId: string | null, leftUnknown = false) {
    pending.current.add(target.id)
    try {
      await edits.saveSpeaker(target, characterId, leftUnknown)
      return true
    } catch (err) {
      const position = queue.findIndex(id => resolve(id)?.id === target.id)
      toast({ tone: 'error', message: `Line at ${stamp(target.start_time)} was not saved: ${(err as Error).message}`, action: position >= 0 ? { label: 'Go back', run: () => setIndex(position) } : undefined })
      return false
    } finally { pending.current.delete(target.id) }
  }
  function assign(characterId: string, wholeVoice: boolean) {
    if (!line) return
    if (draft) { void saveDraftAs(characterId); return }
    if (wholeVoice) { void assignVoice(characterId); return }
    const target = line
    // The line already names this character but nobody confirmed it: saving the same speaker changes nothing on the server, so confirm it.
    if (target.character_context_id === characterId && target.speaker_source !== 'manual') { void confirmGuess(); return }
    next()
    void putSpeaker(target, characterId).then(ok => {
      if (!ok) return
      const position = queue.findIndex(id => resolve(id)?.id === target.id)
      toast({ tone: 'success', duration: 2500, message: `${names.get(characterId) ?? 'Speaker'} · ${target.text.slice(0, 60)}`, action: position >= 0 ? { label: 'Go back', run: () => setIndex(position) } : undefined })
    })
  }
  async function assignVoice(characterId: string) {
    if (!line) return
    const label = line.speaker_label || ''
    const count = openOfVoice(lines, label)
    const name = names.get(characterId) ?? 'this character'
    if (!count) { assign(characterId, false); return }
    if (!window.confirm(`Give all ${count} open line${count === 1 ? '' : 's'} of ${label || 'the unlabelled voice'} in this episode to ${name}?`)) return
    setBusy(true)
    try {
      const { updated } = await api<{ updated: number }>(`/episodes/${encodeURIComponent(episodeId)}/transcript/assign-voice`, { method: 'POST', body: JSON.stringify({ speaker_label: label, character_context_id: characterId }) })
      toast({ tone: 'success', message: `${updated} line${updated === 1 ? '' : 's'} of ${label || 'the unlabelled voice'} given to ${name}.` })
      onChanged()
      // Those lines no longer wait: move on past them (their new revisions arrive with the reload).
      const voice = new Set(queue.filter(id => { const item = resolve(id); return item && (item.speaker_label || '') === label }))
      go(every ? index + 1 : nextWaiting(queue.length, index, position => !voice.has(queue[position]) && !!resolve(queue[position]) && wantsLook(resolve(queue[position])!, medium)))
    } catch (err) { toast({ tone: 'error', message: (err as Error).message }) }
    finally { setBusy(false) }
  }
  // A face picked while the words are open: the words and the speaker are saved in one go, and the review moves on when the
  // draft was this line (or a merge that takes it in).
  async function saveDraftAs(characterId: string) {
    if (!draft || !line) return
    if (!draft.text.trim()) { toast({ message: 'Type the words of the line first.' }); return }
    const here = (draft.kind === 'edit' && draft.id === line.id) || (draft.kind === 'merge' && draft.ids.includes(line.id))
    const before = draft.kind === 'edit' ? shown.find(item => item.id === draft.id) : null
    if (here) next()
    const result = await edits.save({ character_context_id: characterId })
    // Same speaker as the unconfirmed guess and nothing else changed: the save kept the guess's source, so confirm it.
    if (result && before && result.character_context_id === characterId && before.character_context_id === characterId && result.speaker_source !== 'manual') {
      try { await edits.confirm([result]) } catch (err) { toast({ tone: 'error', message: (err as Error).message }) }
    }
  }
  async function confirmGuess() {
    if (!line?.character_context_id || draft) return
    const target = line
    next()
    try { await edits.confirm([target]) }
    catch (err) { toast({ tone: 'error', message: (err as Error).message }) }
  }
  function leave() {
    if (!line || draft) return
    const target = line
    next()
    void putSpeaker(target, target.character_context_id, true)
  }
  async function newCard() {
    if (!line) return
    setBusy(true)
    try { const id = await chosenCharacter(projectId, NEW_CARD); if (id) assign(id, false) }
    catch (err) { toast({ tone: 'error', message: (err as Error).message }) }
    finally { setBusy(false) }
  }

  // Stable handlers, so the grid does not render again with every frame of playback.
  const pick = useEvent((id: string, wholeVoice: boolean) => assign(id, wholeVoice))
  const makeCard = useEvent(() => { void newCard() })
  const suggested = useMemo(() => line ? suggestedCharacters(line, characters) : [], [line, characters])
  const counts = useMemo(() => lineCounts(lines), [lines])
  const tiles = useMemo(() => gridOrder(characters, suggested, counts), [characters, suggested, counts])

  // Keyboard. Ignored while typing, with Ctrl/Alt/Cmd held, on repeat, and while another dialog sits on top.
  const keys = useRef({ tiles, assign, confirmGuess, leave, newCard, playLine, playFromPlayhead, next, go, index, edit: edits.edit, splitPauses: edits.splitPauses, line, draft, onClose, player, setDraft, grow })
  keys.current = { tiles, assign, confirmGuess, leave, newCard, playLine, playFromPlayhead, next, go, index, edit: edits.edit, splitPauses: edits.splitPauses, line, draft, onClose, player, setDraft, grow }
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const k = keys.current
      if (event.defaultPrevented || event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.isComposing || typing(event.target)) return
      if (document.querySelectorAll('[aria-modal="true"]').length > 1) return
      const key = event.key
      const act = (run: () => void) => { event.preventDefault(); run() }
      if (key === 'Escape') return act(() => k.draft ? k.setDraft(null) : k.onClose())
      if (k.draft) return
      // + / − make the line longer or shorter at both ends (Shift: bigger steps). By code, so Shift and the keypad map too.
      if (event.code === 'Equal' || event.code === 'NumpadAdd') return act(() => k.grow(event.shiftKey ? GROW_STEP_FAST : GROW_STEP))
      if (event.code === 'Minus' || event.code === 'NumpadSubtract') return act(() => k.grow(-(event.shiftKey ? GROW_STEP_FAST : GROW_STEP)))
      if (key === ' ') return act(() => k.player.playing ? k.player.pause() : event.shiftKey ? k.playFromPlayhead() : k.playLine())
      if (key === 'ArrowLeft' || key === '[') return act(() => k.go(k.index - 1))
      if (key === 'ArrowRight' || key === ']') return act(() => k.go(k.index + 1))
      if (key === 'Enter') return act(() => void k.confirmGuess())
      const lower = key.toLowerCase()
      if (!event.shiftKey && lower === 'r') return act(k.playLine)
      if (!event.shiftKey && lower === 'l') return act(k.leave)
      if (!event.shiftKey && lower === 'u') return act(() => void k.newCard())
      if (!event.shiftKey && lower === 'e') return act(() => { if (k.line) k.edit(k.line) })
      if (!event.shiftKey && lower === 'p') return act(() => { if (k.line) k.splitPauses(k.line) })
      const tile = tileForCode(event.code)
      if (tile >= 0 && k.tiles[tile]) act(() => k.assign(k.tiles[tile].id, event.shiftKey))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const order = useMemo(() => shown.map(item => item.id), [shown])
  const sure = line ? speakerConfidence(line, names) : null
  const speaker = line ? (line.character_context_id && names.get(line.character_context_id)) || line.speaker_label || 'Unknown speaker' : ''
  const middle = line ? (line.start_time + line.end_time) / 2 : 0
  const message = preparing ? 'Preparing audio and waveform…' : !hasAudio ? 'This episode has no audio track.' : fine && !fine.length && !bars.length ? 'Waveform unavailable. Run Prepare to rebuild it.' : undefined
  const disabled = busy || !!draft || !line
  const done = !every && queue.length > 0 && waiting === 0

  return <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}>
    <div role="dialog" aria-modal="true" aria-label="Identify speakers" data-shortcut-view="speakers" className="flex h-[94vh] w-[96vw] max-w-[1500px] flex-col overflow-hidden rounded-2xl border hairline bg-[#131720] shadow-2xl">
      <header className="flex flex-wrap items-center gap-3 border-b hairline px-5 py-3">
        <div className="min-w-0 flex-1"><p className="text-[11px] font-semibold uppercase tracking-[.14em] text-[#a58ae8]">Identify speakers</p>
          <h2 className="truncate text-base font-semibold tabular-nums">{queue.length ? `Line ${index + 1} of ${queue.length}` : 'No lines wait for a speaker'} <span className="muted text-xs font-normal">· {waiting} still waiting{done ? ' · all done' : ''}</span></h2></div>
        <Switch checked={every} onChange={setEvery} label="Every line" hint="Walk through every line one by one, also those that already have a speaker. Off: only lines waiting for a speaker" />
        {!every && <Switch checked={medium} onChange={setMedium} label="Include “check” lines" hint="Also walk through medium-confidence guesses nobody confirmed" />}
        <Switch checked={autoplay} onChange={setAutoplay} label="Autoplay" hint="Play each line on arrival" />
        <button type="button" className="btn btn-quiet px-2.5 py-2" disabled={index <= 0} onClick={() => go(index - 1)} aria-keyshortcuts="ArrowLeft" title="Previous line (← or [ )"><ArrowLeft size={14} /> Previous</button>
        <button type="button" className="btn btn-quiet px-2.5 py-2" disabled={index >= queue.length - 1} onClick={() => go(index + 1)} aria-keyshortcuts="ArrowRight" title="Next line (→ or ] )">Next <ArrowRight size={14} /></button>
        <button onClick={onClose} className="rounded-md p-1.5 text-[#aeb5c1] hover:bg-[#272e3a] hover:text-white" aria-label="Close" title="Close (Esc)"><X size={18} /></button>
      </header>
      {audioAvailable && <audio ref={player.audio} preload="auto" src={mediaUrl(episodeId, track)} className="hidden" />}
      {!line ? <div className="muted grid flex-1 place-items-center p-10 text-center text-sm">{!transcript.length ? 'Loading the transcript…' : queue.length ? 'This line was deleted or replaced. Use Previous or Next.' : 'Every line has a speaker. Switch on “Include check lines” to go through the unsure guesses too.'}</div>
        : <div className="scrollbar grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-y-auto p-4 lg:grid-cols-[minmax(18rem,26rem)_1fr]">
          <section className="flex min-w-0 flex-col gap-2">
            <FramePreview src={cut ? frameUrl(cut, middle) : null} alt={`The picture at ${stamp(middle)}`} />
            <div className="rounded-xl border hairline bg-[#1b202a] p-3" style={{ borderLeft: `3px solid ${speakerColor(speaker)}` }}>
              <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                <span className="font-bold uppercase tracking-wide" style={{ color: speakerColor(speaker) }}>{speaker}</span>
                {line.character_context_id && line.speaker_label && <span className="muted">voice {line.speaker_label}</span>}
                {sure && <span className={`rounded border px-1 ${sure.blocking ? 'border-[#8a6a2a] bg-[#3a2c12] text-[#f5c678]' : 'border-[#4a4a3a] text-[#c9bd8a]'}`} title={sure.detail}>{sure.label}</span>}
                {line.speaker_source === 'left_unknown' && <span className="muted">left as it is</span>}
                <span className="flex-1" />
                {cut && <button type="button" className="text-[#bca7ff] underline-offset-2 hover:underline" onClick={() => onOpenCut(cut)} title="Open this cut's analysis">Cut {cut.cut_index + 1}</button>}
                <span className="muted tabular-nums">{stamp(lineSpan!.start)}–{stamp(lineSpan!.end)}</span>
              </div>
              <p className="mt-1.5 cursor-text break-words text-[15px] leading-6" title="Click to edit the words" onClick={() => { if (!draft) edits.edit(line) }}>{line.text}</p>
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <IconButton icon={player.playing ? Pause : Play} label={player.playing ? 'Pause' : 'Play the line'} shortcut="Space" size="sm" tone="primary" disabled={!audioAvailable} onClick={() => player.playing ? player.pause() : playLine()} />
                <IconButton icon={RotateCcw} label="Replay the line" shortcut="R" size="sm" disabled={!audioAvailable} onClick={playLine} />
                <IconButton icon={UnfoldHorizontal} label="Make the line longer at both ends" shortcut="+" title={`Make the line longer: ${GROW_STEP} s earlier and later (+, Shift for ${GROW_STEP_FAST} s)`} size="sm" disabled={busy || !!draft} onClick={() => grow(GROW_STEP)} />
                <IconButton icon={FoldHorizontal} label="Make the line shorter at both ends" shortcut="−" title={`Make the line shorter: ${GROW_STEP} s at each end (−, Shift for ${GROW_STEP_FAST} s)`} size="sm" disabled={busy || !!draft} onClick={() => grow(-GROW_STEP)} />
                <IconButton icon={AudioLines} text="Split on pauses" label="Split this line at every pause inside it" shortcut="P" size="sm" disabled={busy || !!draft || edits.working} onClick={() => edits.splitPauses(line)} />
                <span className="flex-1" />
                {line.character_context_id && <IconButton icon={Check} text="Confirm" label={`Confirm ${speaker} as the speaker`} shortcut="Enter" size="sm" disabled={disabled} onClick={() => void confirmGuess()} />}
                <IconButton icon={UserX} text="Leave" label="Keep the speaker as it is and never ask about this line again" shortcut="L" size="sm" disabled={disabled} onClick={leave} />
              </div>
            </div>
            <p className="muted text-[10px] leading-4">Keys: <b>1–9, 0</b> and the letters on the faces pick the speaker (Shift: the whole voice; a click on a face while the words are open saves both) · <b>Space</b> play/pause the line · <b>Shift+Space</b> play from the playhead · <b>R</b> replay · <b>Enter</b> confirm the guess · <b>L</b> leave · <b>U</b> new Unregistered card · <b>E</b> or a click on the words: edit them (<b>Enter</b> saves) · <b>+ / −</b> make the line longer/shorter · <b>P</b> split on pauses · <b>← →</b> previous/next line (click any line to jump to it) · <b>Esc</b> close</p>
          </section>
          <section className="flex min-h-[18rem] min-w-0 flex-col gap-2">
            <div className="flex items-center gap-2">
              <VocalsControl vocals={vocals} layers={layers} onLayers={setLayers} />
              <span className="flex-1" />
              {gaps.length > 0 && <span className="text-[10px] text-[#f0a64a]" title="Amber marks under the waveform: the voice track has speech there and no line covers it. Click one to play it, double-click to add a line.">{gaps.length} voice{gaps.length > 1 ? 's' : ''} with no line</span>}
            </div>
            <CutWaveform view={view} cut={cut ? { start: cut.start_time, end: cut.end_time } : view} bars={bars} voices={voices} layers={layers} gaps={gaps} bands={edits.bands} playhead={playhead} handles={edits.handles} message={message} tall
              follow={speaking ? <SpeakerTag line={speaking} names={names} pictures={pictures} /> : null}
              onGap={(gap, add) => add ? edits.add(playhead, gap) : player.playFrom(gap.start, gap.end)}
              onSeek={to => player.seek(to, view.end)} onSelectBand={(id, additive) => { if (id === '__draft') return; if (additive && live.length) setSelected(contiguousRange(order, live[0], id)); else if (queue.some(entry => resolve(entry)?.id === id) && id !== line?.id) focusLine(id); else setSelected([id]) }} />
            <TranscriptLines cut={cut ?? bounds} lines={shown} characters={characters} names={names} selected={live} onSelect={setSelected} onOpen={target => { if (target.id !== line?.id) focusLine(target.id) }} draft={draft} onDraft={setDraft} busy={busy || edits.working} time={player.time}
              onMergeNext={edits.mergeNext} onSplitPauses={edits.splitPauses}
              actions={<>
                <IconButton icon={player.playing ? Pause : Play} text="Playhead" label="Play from the playhead to the end of the waveform (click the waveform to move it)" shortcut="Shift+Space" size="sm" tone="primary" disabled={!audioAvailable} onClick={() => player.playing ? player.pause() : playFromPlayhead()} />
                <span className="muted text-[10px] tabular-nums" title="Playhead (episode time)">{stamp(playhead)}</span>
              </>}
              onEdit={edits.edit} onSave={() => void edits.save()} onCancel={() => setDraft(null)} onDelete={() => void edits.remove()} onRemove={target => void edits.remove(target)} onSplit={caret => void edits.split(caret)} canSplit={edits.canSplit} onMerge={edits.merge} onAdd={() => edits.add(playhead)}
              onAssign={(target, id, leftUnknown) => void putSpeaker(target, id, leftUnknown)} onConfirm={targets => void edits.confirm(targets).catch(err => toast({ tone: 'error', message: (err as Error).message }))}
              hint={edits.mixedSpeakers ? 'These lines have different speakers: pick who speaks the merged line.' : 'The line and its neighbours. On the waveform drag the selected line, or its edges, to retime it; click a line\'s words to edit them (Enter saves); drag across lines to merge.'} />
          </section>
          <section className="lg:col-span-2" aria-label="Characters">
            <CharacterGrid tiles={tiles} pictures={pictures} current={line.character_context_id} disabled={busy} onPick={pick} newCardTitle={nextCardTitle(characters)} onNewCard={makeCard} />
          </section>
        </div>}
    </div>
  </div>
}
