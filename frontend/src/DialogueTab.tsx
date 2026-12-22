import { CharacterSelect } from './CharacterSelect'
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'
import { AlertTriangle, Check, Crosshair, LoaderCircle, Merge, Minus, Pause, Play, Plus, Redo2, RefreshCw, Save, Scissors, Trash2, Undo2, WandSparkles, X } from 'lucide-react'
import { applyVoice, changed, counts, diff, emptyHistory, gapAt, handAdded, insertLine, isNew, lineAt, mergeNext, moveSide, moveWords, nudge, payload, problemsById, record, redoStep, sameContent, setEdge, setSpeaker, setText, speakerOptions, splitAt, uncovered, undoStep, visibleLines, type Filter, type UndoHistory } from './compilationView'
import DialogueTimeline from './DialogueTimeline'
import { boundaryMarkers, limits, lineColour, openingFrame, placePoint, pointWarnings, samePoints, type Marker } from './dialogueTimeline'
import { PlayerSlot, usePlayer, usePlayerValue } from './SourcePlayer'
import { sequenceApi, type Compilation, type CompiledLine, type SequenceCut, type SequenceDetail, type ShotPoint } from './sequenceApi'
type DialogueSource = SequenceDetail['compilation']['source'][number]
import { clock } from './sequenceView'
import { TimecodeInput } from './TimecodeInput'

type Act = (label: string, action: () => Promise<SequenceDetail | unknown>) => Promise<boolean>
type Run = (step: 'compile' | 'direct') => Promise<boolean>
type Tone = 'good' | 'busy' | 'warn' | 'bad' | 'idle'
const CHIP: Record<Tone, string> = { good: 'bg-[#173a2b] text-[#9ff0c8]', busy: 'bg-[#2b2442] text-[#d6c8ff]', warn: 'bg-[#4a3a17] text-[#ffd59a]', bad: 'bg-[#3d2025] text-[#ffaaa7]', idle: 'bg-[#262b35] text-[#aeb5c1]' }
const Chip = ({ tone, title, children }: { tone: Tone; title?: string; children: ReactNode }) => <span title={title} className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${CHIP[tone]}`}>{children}</span>

/** A number edited as text, committed on blur or Enter, so typing "1." does not jump. */
function NumberField({ value, label, onCommit }: { value: number; label: string; onCommit: (value: number) => void }) {
  const [text, setTextValue] = useState(value.toFixed(2))
  const editing = useRef(false)
  useEffect(() => { if (!editing.current) setTextValue(value.toFixed(2)) }, [value])
  const commit = () => { editing.current = false; const parsed = Number(text); if (Number.isFinite(parsed) && text.trim() !== '') onCommit(parsed); else setTextValue(value.toFixed(2)) }
  return <input aria-label={label} inputMode="decimal" className="field !w-[4.6rem] !px-1.5 !py-1 text-center font-mono !text-xs" value={text}
    onFocus={() => { editing.current = true }} onChange={event => setTextValue(event.target.value)} onBlur={commit} onKeyDown={event => { if (event.key === 'Enter') { event.currentTarget.blur() } }} />
}

function TimeEdit({ label, value, onChange, onNudge, onPlayhead }: { label: string; value: number; onChange: (value: number) => void; onNudge: (delta: number) => void; onPlayhead: () => void }) {
  const small = 'rounded p-1 text-[#aeb5c1] hover:bg-[#272e3a] hover:text-white'
  return <span className="inline-flex items-center gap-0.5" role="group" aria-label={label}>
    <button type="button" className={small} onClick={() => onNudge(-0.1)} aria-label={`${label} earlier by 0.1 s`} title="0.1 s earlier"><Minus size={12} /></button>
    <NumberField value={value} label={label} onCommit={onChange} />
    <button type="button" className={small} onClick={() => onNudge(0.1)} aria-label={`${label} later by 0.1 s`} title="0.1 s later"><Plus size={12} /></button>
    <button type="button" className={small} onClick={onPlayhead} aria-label={`Set ${label} to the playhead`} title="Set to the video's playhead"><Crosshair size={12} /></button>
  </span>
}

/** What a row edit changes: names the undo step, and edits of the same field in a row are one step. */
type Edited = 'start' | 'end' | 'speaker' | 'words' | 'subtitle'
type SourceLine = DialogueSource

type RowProps = {
  projectId: string; line: CompiledLine; selected: boolean; active: boolean; playing: boolean; colour: string; shotsInside: string; problems: string[]; duration: number; added: boolean
  options: { value: string; label: string }[]; characters: { id: string; name: string }[]
  onSelect: (id: string) => void; onPlay: (line: CompiledLine) => void; onEdit: (id: string, edit: (line: CompiledLine) => CompiledLine, what: Edited) => void
  onMerge: (id: string) => void; onSplit: (id: string) => void; onDelete: (id: string) => void; playhead: () => number
  onMoveWords: (id: string, start: number, end: number) => void
}

const Row = memo(function Row({ projectId, line, selected, active, playing, colour, shotsInside, problems, duration, added, options, characters, onSelect, onPlay, onEdit, onMerge, onSplit, onDelete, playhead, onMoveWords }: RowProps) {
  const composing = useRef(false)
  const [composition, setComposition] = useState<string | null>(null)
  const inputText = line.text.replace(/[\r\n]+/g, ' ')
  const editWords = (words: string) => {
    if (words !== inputText) onEdit(line.id, item => setText(item, words), 'words')
  }
  const edited = changed(line)
  const marks = edited ? diff(line.original_text, line.text) : []
  const border = active ? 'border-[#e0a96d] bg-[#2a2319]' : selected ? 'border-[#7d6542] bg-[#1d222c]' : 'border-[#2f3643] bg-[#161b24]'
  const icon = 'rounded p-1.5 text-[#aeb5c1] hover:bg-[#272e3a] hover:text-white disabled:opacity-40'
  return <li id={`line-${line.id}`} data-line={line.id} className={`rounded-lg border border-l-4 p-3 ${border}`} style={{ borderLeftColor: colour }} onClick={() => onSelect(line.id)}>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <button type="button" className="btn btn-quiet !px-2 !py-1 !text-[11px]" onClick={() => onPlay(line)} aria-pressed={playing}
        title={playing ? 'Pause (Space)' : 'Play this line of the source video (Space)'}>{playing ? <><Pause size={12} /> Pause</> : <><Play size={12} /> Play</>}</button>
      <TimeEdit label={`${line.id} start`} value={line.t0} onChange={value => onEdit(line.id, item => setEdge(item, 't0', value, duration), 'start')} onNudge={delta => onEdit(line.id, item => nudge(item, 't0', delta, duration), 'start')} onPlayhead={() => onEdit(line.id, item => setEdge(item, 't0', playhead(), duration), 'start')} />
      <span className="muted text-[11px]">to</span>
      <TimeEdit label={`${line.id} end`} value={line.t1} onChange={value => onEdit(line.id, item => setEdge(item, 't1', value, duration), 'end')} onNudge={delta => onEdit(line.id, item => nudge(item, 't1', delta, duration), 'end')} onPlayhead={() => onEdit(line.id, item => setEdge(item, 't1', playhead(), duration), 'end')} />
      <span className="muted font-mono text-[10px]">{(line.t1 - line.t0).toFixed(1)} s · {line.id}{line.speaker_label ? ` · ${line.speaker_label}` : ''}</span>
      {added && <Chip tone="good" title="A line of the cut you added; review it before saving">new</Chip>}
      {handAdded(line) && <Chip tone="good" title="A line you added; it is kept once you save">added by you</Chip>}
      {edited && <Chip tone="busy" title="The words differ from the recognised text">corrected</Chip>}
      {line.confidence === 'low' && <Chip tone="warn" title={line.note || 'Qwen was not sure'}>unsure</Chip>}
      {line.continues_next && <Chip tone="warn" title="This utterance continues in the next line">continues</Chip>}
      {shotsInside && <Chip tone="busy" title="A shot boundary falls inside this line: its words are divided between two shots">{shotsInside} starts inside</Chip>}
      <span className="ml-auto flex items-center">
        <button type="button" className={icon} onClick={event => { event.stopPropagation(); onMerge(line.id) }} aria-label={`Merge ${line.id} with the next line`} title="Merge with the next line"><Merge size={13} /></button>
        <button type="button" className={icon} onClick={event => { event.stopPropagation(); onSplit(line.id) }} aria-label={`Split ${line.id} at the playhead`} title="Split at the video's playhead"><Scissors size={13} /></button>
        <button type="button" className={`${icon} hover:!text-[#ffaaa7]`} onClick={event => { event.stopPropagation(); onDelete(line.id) }} aria-label={`Delete ${line.id}`} title="Delete this line"><Trash2 size={13} /></button>
      </span>
    </div>
    <div className="mt-2 grid gap-3 md:grid-cols-[13rem_minmax(0,1fr)]">
      <div className="space-y-2">
        <CharacterSelect openOnHover={false} imageIds={Object.fromEntries(characters.map(person => [person.name, person.id]))} projectId={projectId} className="field !py-1.5 !text-xs" aria-label={`Speaker of ${line.id}`} value={line.character || ''} onChange={event => onEdit(line.id, item => setSpeaker(item, event.target.value || null, characters), 'speaker')}>
          {options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
        </CharacterSelect>
      </div>
      <div className="min-w-0 space-y-1.5">
        <input type="text" lang="ja" data-dialogue-words className="field !py-1.5 text-[13px] leading-6" aria-label={`Words of ${line.id}`}
          value={composition ?? inputText} placeholder="Write the words of this line"
          onKeyDown={event => { if (event.key === 'Escape') event.stopPropagation() }}
          title="Select words at the start and right-click to move them to the previous line; select words at the end to move them to the next line"
          onContextMenu={event => {
            const field = event.currentTarget, start = field.selectionStart ?? 0, end = field.selectionEnd ?? 0
            if (composing.current || !moveSide(field.value, start, end)) return
            event.preventDefault()
            onMoveWords(line.id, start, end)
          }}
          onCompositionStart={event => { composing.current = true; setComposition(event.currentTarget.value) }}
          onCompositionEnd={event => { composing.current = false; setComposition(null); editWords(event.currentTarget.value) }}
          onChange={event => {
            if (composing.current) setComposition(event.currentTarget.value)
            else editWords(event.currentTarget.value)
          }} />
        {edited && <p className="text-[11px] leading-5 text-[#8b93a3]"><span className="mr-1">Recognised:</span>{marks.map((part, index) => part.kind === 'same' ? <span key={index}>{part.text}</span>
          : part.kind === 'del' ? <del key={index} className="rounded bg-[#3d2025] px-0.5 text-[#ffaaa7]">{part.text}</del> : <ins key={index} className="rounded bg-[#173a2b] px-0.5 text-[#9ff0c8] no-underline">{part.text}</ins>)}</p>}
        {line.subtitle_text && line.subtitle_text !== line.text && <p className="text-[11px] leading-5 text-[#8b93a3]"><span className="mr-1">Subtitle:</span><span className="text-[#c9cfda]">{line.subtitle_text}</span>
          <button type="button" className="ml-2 text-[#e0a96d] underline" onClick={() => onEdit(line.id, item => setText(item, item.subtitle_text || item.text), 'subtitle')}>Use subtitle</button></p>}
        {line.note && <p className="text-[11px] leading-5 text-[#8b93a3]">Qwen: {line.note}</p>}
        {problems.map(problem => <p key={problem} role="alert" className="text-[11px] text-[#ffaaa7]">{problem}</p>)}
      </div>
    </div>
  </li>
})

/** The space between two lines: add a line there, or restore a transcript line the dialogue no longer has (one deleted by mistake). */
const Gap = memo(function Gap({ index, restore, disabled, onAdd }: { index: number; restore: SourceLine[]; disabled: boolean; onAdd: (index: number, from?: SourceLine) => void }) {
  const button = 'inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold disabled:opacity-40'
  return <li className="group flex min-h-6 flex-wrap items-center gap-1.5 py-0.5">
    <button type="button" disabled={disabled} className={`${button} text-[#8b93a3] opacity-40 hover:bg-[#272e3a] hover:text-white hover:opacity-100 focus-visible:opacity-100 group-hover:opacity-100`}
      onClick={() => onAdd(index)} title="Add a line here (it starts at the playhead when the playhead is in this gap)"><Plus size={11} /> Add line</button>
    {restore.map(item => <button key={item.id} type="button" disabled={disabled} className={`${button} max-w-full bg-[#173a2b] text-[#9ff0c8] hover:bg-[#1f4a37]`} onClick={() => onAdd(index, item)}
      title={`The transcript has this line (${item.t0.toFixed(1)}–${item.t1.toFixed(1)} s) but the dialogue does not: add it back`}>
      <Undo2 size={11} className="shrink-0" /><span className="truncate">Restore “{item.text}”</span></button>)}
  </li>
})

/** The selected shot boundary: where it sits, the frame its shot opens on, and what to look at before keeping it. */
function BoundaryCard({ marker, markers, cuts, lines, origin, duration, disabled, onPlace, onRelease, onClose, onSave }: {
  marker: Marker; markers: Marker[]; cuts: SequenceCut[]; lines: CompiledLine[]; origin: number; duration: number; disabled: boolean
  onPlace: (marker: Marker, t: number) => void; onRelease: (marker: Marker) => void; onClose: () => void; onSave?: () => void
}) {
  const player = usePlayer()
  const playhead = usePlayerValue(time => Math.round((time - origin) * 25) / 25)
  const cut = cuts[marker.index + 1]
  const frame = cut ? openingFrame(marker, cut, origin) : null
  const range = limits(marker.index, markers, cuts)
  const warnings = pointWarnings(marker, cuts, lines)
  const shift = marker.t - marker.hard
  const where = Math.abs(shift) <= 0.002 ? 'on the hard cut' : `${Math.abs(shift).toFixed(2)} s ${shift < 0 ? 'before' : 'after'} the hard cut (${clock(marker.hard)})`
  const who = marker.source === 'you' ? 'Placed by you: the director keeps it.' : marker.source === 'dialogue' ? marker.reason || 'Aligned to the compiled dialogue.' : marker.source === 'plan'
    ? `Where the plan has it${marker.by === 'director' ? ', chosen by the director' : marker.by === 'app' ? ', chosen by the app' : ''}. Drag it, or place it here, to make it yours.`
    : marker.speech ? 'Speech crosses this hard cut: the director decides where the boundary sits unless you place it.' : 'No speech crosses this hard cut, so the boundary stays on it unless you place it.'
  const small = 'btn btn-quiet !px-2.5 !py-1.5 !text-[11px]'
  return <section aria-label={`Start of shot ${marker.shot}`} className="rounded-xl border border-[#7d6542] bg-[#1b202a] p-4">
    <header className="mb-3 flex items-start gap-2">
      <div className="min-w-0 flex-1">
        <h3 className="text-sm font-semibold">Shot {marker.shot} starts at {clock(marker.t)}</h3>
        <p className="muted text-[11px] leading-5">{where} · {who}</p>
      </div>
      <button type="button" className="rounded p-1 text-[#aeb5c1] hover:bg-[#272e3a] hover:text-white" onClick={onClose} aria-label="Close the boundary"><X size={14} /></button>
    </header>
    {frame && <figure className="mb-3">
      <img src={frame.url} alt={`The frame shot ${marker.shot} opens on`} className="aspect-video w-full rounded-lg bg-black object-contain" />
      <figcaption className={`mt-1 text-[11px] leading-5 ${frame.derived ? 'text-[#ffd59a]' : 'text-[#aeb5c1]'}`}>Opens on: {frame.caption}</figcaption>
    </figure>}
    <TimecodeInput compact label="Starts at (sequence time)" value={marker.t} min={range.min} max={range.max} playhead={Math.min(range.max, Math.max(range.min, playhead))} disabled={disabled}
      onChange={value => onPlace(marker, value)} />
    <div className="mt-3 flex flex-wrap gap-1.5">
      <button type="button" className={small} onClick={() => player.playRange(origin + Math.max(0, marker.t - 2), origin + Math.min(duration, marker.t + 2))} title="Play two seconds on either side of the boundary"><Play size={12} /> Play across</button>
      {marker.source !== 'you' && <button type="button" className={small} disabled={disabled} onClick={() => onPlace(marker, marker.t)} title="Keep the boundary here as yours; the director will not move it">Place here</button>}
      {marker.source === 'you' && <button type="button" className={small} disabled={disabled} onClick={() => onRelease(marker)} title="Let the director decide this boundary again"><Undo2 size={12} /> Hand back to the director</button>}
      {onSave && <button type="button" className="btn btn-primary !px-2.5 !py-1.5 !text-[11px]" disabled={disabled} onClick={onSave}><Save size={12} /> Save boundaries</button>}
    </div>
    {warnings.length > 0 && <ul className="mt-3 space-y-1 text-[11px] leading-5 text-[#ffd59a]">{warnings.map(warning => <li key={warning} className="flex gap-1.5"><AlertTriangle size={12} className="mt-1 shrink-0" />{warning}</li>)}</ul>}
  </section>
}

/** The playhead in sequence time; it re-renders on its own while the video plays. */
function PlayheadClock({ origin }: { origin: number }) {
  const tenths = usePlayerValue(time => Math.round(Math.max(0, time - origin) * 10))
  return <>{clock(tenths / 10)}</>
}

/** Review and correct the dialogue Qwen compiled from the transcript, the subtitles and the pictures; Direction starts from the saved result. */
export default function DialogueTab({ projectId, detail, working, autosaving, act, run, onContinue, proxyReady, beforeLeave }: {
  projectId: string; detail: SequenceDetail; working: boolean; autosaving: boolean; act: Act; run: Run; onContinue: () => void; proxyReady: boolean
  beforeLeave: RefObject<(() => Promise<boolean>) | null>
}) {
  const view = detail.compilation
  const info = detail.sequence
  const result = view.result
  const duration = detail.timeline?.duration ?? info.duration
  const player = usePlayer()
  const [draft, setDraftState] = useState<Compilation | null>(result ? result.content : null)
  // Undo and redo of the draft: every change goes through `change` (or `replace` when it comes from the server).
  const draftRef = useRef(draft)
  const history = useRef<UndoHistory<Compilation>>(emptyHistory())
  const [, setHistoryVersion] = useState(0)
  const setDraft = useCallback((next: Compilation | null) => { draftRef.current = next; setDraftState(next) }, [])
  const change = useCallback((label: string, update: (current: Compilation) => Compilation, key?: string) => {
    const current = draftRef.current
    if (!current) return
    const next = update(current)
    if (next === current || sameContent(next, current)) return
    history.current = record(history.current, current, label, Date.now(), key)
    setDraft(next)
    setHistoryVersion(version => version + 1)
  }, [setDraft])
  /** The draft replaced as a whole (the original transcript, a new compilation); undo brings the previous one back. */
  const replace = useCallback((next: Compilation | null, label: string) => {
    const current = draftRef.current
    if (current && next && !sameContent(current, next)) { history.current = record(history.current, current, label, Date.now()); setHistoryVersion(version => version + 1) }
    setDraft(next)
  }, [setDraft])
  const [base, setBaseState] = useState({ id: result?.id, content: result?.content ?? null })
  const baseRef = useRef(base)
  const setBase = useCallback((id: string | undefined, content: Compilation | null) => {
    baseRef.current = { id, content }
    setBaseState(baseRef.current)
  }, [])
  const [selected, setSelected] = useState<string | null>(null)
  const [filter, setFilter] = useState<Filter>('all')
  const dialogueDirty = !!draft && !!base.content && !sameContent(draft, base.content)
  const sourceChanged = !!result && base.id !== undefined && result.id !== base.id && dialogueDirty
  useEffect(() => {
    if (result && result.id !== base.id && !dialogueDirty && !working) {
      replace(result.content, 'load the new dialogue')
      setBase(result.id, result.content)
    }
  }, [result, base.id, dialogueDirty, replace, setBase, working])
  useEffect(() => { player.setRange({ start: info.start_time, end: info.end_time }) }, [player, info.start_time, info.end_time])
  // The shot boundaries placed on the timeline: a draft until saved, reset when the saved ones change.
  const savedKey = JSON.stringify(info.shot_points ?? [])
  const [points, setPoints] = useState<ShotPoint[]>(() => info.shot_points ?? [])
  const [pointsBase, setPointsBase] = useState(savedKey)
  useEffect(() => { if (savedKey !== pointsBase) { setPoints(JSON.parse(savedKey) as ShotPoint[]); setPointsBase(savedKey) } }, [savedKey, pointsBase])
  const [selectedMarker, setSelectedMarker] = useState<string | null>(null)
  // The line whose Play button was pressed last; its button shows Pause while the video plays.
  const [playingId, setPlayingId] = useState<string | null>(null)
  const paused = usePlayerValue((_, isPaused) => isPaused)

  const characters = useMemo(() => view.characters || [], [view.characters])
  const options = useMemo(() => speakerOptions(characters), [characters])
  const lines = useMemo(() => draft?.lines ?? [], [draft])
  const problems = useMemo(() => problemsById(lines, duration), [lines, duration])
  const pointsDirty = !samePoints(points, JSON.parse(savedKey) as ShotPoint[])
  const dirty = dialogueDirty || pointsDirty
  // Lines of a cut added at the end are new until the direction is redone; they count as lines to review.
  const newFrom = info.extension ? info.extension.from_time - info.start_time : null
  const stats = counts(lines, newFrom)
  const shown = useMemo(() => visibleLines(lines, filter, newFrom), [lines, filter, newFrom])
  const activeId = usePlayerValue(time => lineAt(lines, time - info.start_time)?.id ?? null)
  const cuts = detail.cuts
  const markers = useMemo(() => boundaryMarkers(detail.timeline?.boundaries ?? [], detail.shots, points, info.start_time, view.shot_starts), [detail.timeline, detail.shots, points, info.start_time, view.shot_starts])
  const marker = markers.find(item => item.id === selectedMarker) ?? null
  const colours = useMemo(() => new Map(lines.map((line, index) => [line.id, lineColour(index)])), [lines])
  // Shot boundaries that fall inside a line divide its words between two shots.
  const inside = useMemo(() => new Map(lines.map(line => [line.id, markers.filter(item => line.t0 + 0.05 < item.t && item.t < line.t1 - 0.05).map(item => `shot ${item.shot}`).join(', ')])), [lines, markers])
  const state = view.state
  const compileJob = detail.jobs.find(job => job.step === 'compile' && (job.status === 'queued' || job.status === 'running'))
  const failedJob = !compileJob && view.state === 'none' ? detail.jobs.find(job => job.step === 'compile' && job.status === 'failed') : undefined
  const busy = working
  const playhead = useCallback(() => player.time() - info.start_time, [player, info.start_time])

  const edit = useCallback((id: string, update: (line: CompiledLine) => CompiledLine, what: Edited) =>
    change(what === 'subtitle' ? `use the subtitle for ${id}` : `change the ${what} of ${id}`, current => ({ ...current, lines: current.lines.map(line => line.id === id ? update(line) : line) }),
      what === 'words' || what === 'start' || what === 'end' ? `${what}:${id}` : undefined), [change])
  const merge = useCallback((id: string) => change(`merge ${id} with the next line`, current => ({ ...current, lines: mergeNext(current.lines, current.lines.findIndex(line => line.id === id)) })), [change])
  const split = useCallback((id: string) => { const time = playhead(); change(`split ${id}`, current => ({ ...current, lines: splitAt(current.lines, current.lines.findIndex(line => line.id === id), time) })) }, [change, playhead])
  const moveText = useCallback((id: string, start: number, end: number) => change(`move words of ${id}`, current => ({ ...current, lines: moveWords(current.lines, current.lines.findIndex(line => line.id === id), start, end) })), [change])
  const remove = useCallback((id: string) => change(`delete ${id}`, current => ({ ...current, lines: current.lines.filter(line => line.id !== id) })), [change])
  // Add a line before `lines[index]`: empty in the gap (from the playhead when it is there), or a copy of a transcript line.
  const add = useCallback((index: number, from?: SourceLine) => {
    let id = ''
    change(from ? `restore “${from.text.slice(0, 24)}”` : 'add a line', current => {
      const voice = from && current.voices.find(item => item.speaker_label === from.speaker_label)
      const at = from ? { t0: Math.max(0, from.t0), t1: Math.min(duration, from.t1), text: from.text.trim(), speaker_label: from.speaker_label, character: voice?.character ?? null, character_context_id: voice?.character_context_id ?? null }
        : gapAt(current.lines, index, duration, playhead())
      const lines = insertLine(current.lines, index, at)
      id = lines[Math.min(index, current.lines.length)].id
      return { ...current, lines }
    })
    if (!id) return
    setSelected(id)
    requestAnimationFrame(() => {
      const row = document.getElementById(`line-${id}`)
      row?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
      if (!from) row?.querySelector<HTMLInputElement>('[data-dialogue-words]')?.focus()
    })
  }, [change, duration, playhead])
  const undo = useCallback(() => {
    const current = draftRef.current
    const step = current && undoStep(history.current, current)
    if (!step) return
    history.current = step.history
    setDraft(step.value)
    setHistoryVersion(version => version + 1)
  }, [setDraft])
  const redo = useCallback(() => {
    const current = draftRef.current
    const step = current && redoStep(history.current, current)
    if (!step) return
    history.current = step.history
    setDraft(step.value)
    setHistoryVersion(version => version + 1)
  }, [setDraft])
  const undoLabel = history.current.past.at(-1)?.label
  const redoLabel = history.current.future.at(-1)?.label
  // Ctrl+Z / Ctrl+Shift+Z (or Ctrl+Y) anywhere in the tab; a text field keeps its own undo of what is typed in it.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey || event.defaultPrevented) return
      const key = event.key.toLowerCase()
      const again = (key === 'z' && event.shiftKey) || (key === 'y' && !event.shiftKey)
      if (key !== 'z' && !again) return
      const target = event.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return
      if (document.querySelectorAll('[aria-modal="true"]').length > 1 || working) return
      event.preventDefault()
      if (again) redo(); else undo()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [undo, redo, working])
  // Transcript lines no dialogue line covers, offered between the lines where they belong.
  const restorable = useMemo(() => {
    const out = new Map<number, SourceLine[]>()
    for (const { index, line } of uncovered(lines, view.source, duration)) out.set(index, [...(out.get(index) ?? []), line])
    return out
  }, [lines, view.source, duration])
  // Play a line, or pause it while it plays; pressed again inside the line, it goes on from the playhead.
  const playingRef = useRef<string | null>(null)
  const play = useCallback((line: CompiledLine) => {
    setSelected(line.id)
    if (!player.paused && playingRef.current === line.id) { player.pause(); return }
    const at = player.time() - info.start_time
    const from = playingRef.current === line.id && at > line.t0 + 0.05 && at < line.t1 - 0.05 ? at : line.t0
    playingRef.current = line.id
    setPlayingId(line.id)
    player.playRange(info.start_time + from, info.start_time + line.t1)
  }, [player, info.start_time])
  const forget = () => { playingRef.current = null; setPlayingId(null) }
  const place = useCallback((item: Marker, t: number) => { setSelectedMarker(item.id); setPoints(current => placePoint(current, item.after_cut_id, info.start_time + t)) }, [info.start_time])
  const release = useCallback((item: Marker) => setPoints(current => placePoint(current, item.after_cut_id, null)), [])
  const pickLine = useCallback((line: CompiledLine) => {
    setSelected(line.id)
    if (!visibleLines([line], filter, newFrom).length) setFilter('all')
    player.seek(info.start_time + line.t0)
    requestAnimationFrame(() => document.getElementById(`line-${line.id}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }))
  }, [player, info.start_time, filter, newFrom])

  // Keyboard: j/k (or the arrows) move between lines, Space plays the selected one; typing in a field is left alone.
  function onKeyDown(event: React.KeyboardEvent) {
    const target = event.target as HTMLElement
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || event.metaKey || event.ctrlKey || event.altKey) return
    const index = shown.findIndex(line => line.id === selected)
    const go = (next: number) => {
      const line = shown[Math.max(0, Math.min(shown.length - 1, next))]
      if (!line) return
      setSelected(line.id); player.seek(info.start_time + line.t0)
      document.getElementById(`line-${line.id}`)?.scrollIntoView({ block: 'nearest' })
    }
    if (event.key === 'j' || event.key === 'ArrowDown') { event.preventDefault(); go(index + 1) }
    else if (event.key === 'k' || event.key === 'ArrowUp') { event.preventDefault(); go(index < 0 ? 0 : index - 1) }
    else if (event.key === ' ' && index >= 0) { event.preventDefault(); play(shown[index]) }
    else if (event.key === 'Escape' && selectedMarker) { event.stopPropagation(); setSelectedMarker(null) }
  }

  const pendingSave = useRef<Promise<boolean> | null>(null)
  const failedDraft = useRef<Compilation | null>(null)
  const save = useCallback((finalize = false, automatic = false) => {
    if (pendingSave.current || sourceChanged) return Promise.resolve(false)
    const snapshot = draftRef.current
    const baseline = baseRef.current
    const edited = snapshot && baseline.content && !sameContent(snapshot, baseline.content)
    if (automatic && !edited) return Promise.resolve(true)
    if (snapshot && Object.keys(problemsById(snapshot.lines, duration)).length) return Promise.resolve(false)
    const request = act(finalize ? 'confirm-dialogue' : automatic ? 'autosave-dialogue' : 'save-dialogue', async () => {
      const saved = baseline.id ? await sequenceApi.saveDialogue(info.id, {
        result_id: baseline.id,
        content: edited ? payload(snapshot) : undefined,
        points: !automatic && pointsDirty ? points : undefined,
        confirm: finalize,
      }) : await sequenceApi.setShotPoints(info.id, points)
      const stored = saved.compilation?.result
      // Keep the editor's line IDs, whitespace and caret during background writes.
      setBase(stored?.id, automatic ? snapshot : stored?.content ?? null)
      if (!automatic && draftRef.current === snapshot) setDraft(stored?.content ?? null)
      return saved
    }).then(ok => {
      failedDraft.current = ok ? null : snapshot
      pendingSave.current = null
      return ok
    })
    pendingSave.current = request
    return request
  }, [act, duration, info.id, points, pointsDirty, setBase, setDraft, sourceChanged])
  useEffect(() => {
    if (!dialogueDirty || working || compileJob || sourceChanged || Object.keys(problems).length || draft === failedDraft.current) return
    const timer = window.setTimeout(() => { void save(false, true) }, 750)
    return () => window.clearTimeout(timer)
  }, [compileJob, dialogueDirty, draft, problems, save, sourceChanged, working])
  useLayoutEffect(() => {
    beforeLeave.current = async () => {
      if (pendingSave.current && !await pendingSave.current) return false
      while (draftRef.current && baseRef.current.content && !sameContent(draftRef.current, baseRef.current.content)) {
        if ((working && !autosaving) || compileJob || !await save(false, true)) return false
      }
      return true
    }
    return () => { beforeLeave.current = null }
  }, [autosaving, beforeLeave, compileJob, save, working])
  async function confirm() {
    if (!result || !draft) return
    if (state === 'confirmed' && !dirty) { onContinue(); return }
    const ok = await save(true)
    if (!ok) return
    onContinue()
    // After a cut was added the server directs the sequence again by itself once the dialogue is confirmed.
    if (!detail.bible && !info.extension) void run('direct')
  }
  function rerun() {
    const warning = 'Compile dialogue again from the transcript and subtitles? The current version stays in history.'
    if (window.confirm(warning)) void run('compile')
  }
  function useOriginal() {
    if (window.confirm('Use the original transcript as the dialogue? Your previous compilation stays in history.')) void act('use-source', async () => {
      const saved = await sequenceApi.useSourceDialogue(info.id)
      setBase(saved.compilation?.result?.id, saved.compilation?.result?.content ?? null)
      replace(saved.compilation?.result?.content ?? null, 'use the original transcript')
      return saved
    })
  }

  const voices = useMemo(() => {
    const labels = [...new Set([...(draft?.voices || []).map(voice => voice.speaker_label), ...lines.map(line => line.speaker_label).filter(Boolean)])]
    return labels.map(label => ({ label, voice: draft?.voices.find(voice => voice.speaker_label === label), count: lines.filter(line => line.speaker_label === label).length }))
  }, [draft, lines])

  const nextCut = detail.next_cut
  const rewrite = !!info.extension?.rewrite_shots || detail.shots.some(shot => shot.result)
  const directed = !!(detail.bible || detail.plan)
  const addBlocked = !nextCut ? '' : !nextCut.fits ? `With cut ${nextCut.number} the sequence would last more than ${clock(detail.limits.sequence_seconds)}`
    : dirty ? 'Save your changes first' : busy ? 'Saving changes…' : ''
  function addCut() {
    if (!nextCut || addBlocked) return
    const then = directed ? ` Once the new lines are saved (at once if nobody speaks in it), the bible and the shot plan are written again${rewrite ? ', then every shot prompt is rewritten' : ''}.` : ''
    if (window.confirm(`Add cut ${nextCut.number} (${nextCut.seconds.toFixed(1)} s) to the end of this sequence? Qwen compiles its lines and adds them to your dialogue; your edits stay.${then}`))
      void act('extend', () => sequenceApi.extend(info.id))
  }
  const addButton = nextCut && <span title={addBlocked || `Add cut ${nextCut.number} (${nextCut.seconds.toFixed(1)} s) to the end of the sequence`}>
    <button type="button" className="btn btn-quiet !px-2.5 !py-1 !text-[11px]" disabled={!!addBlocked} onClick={addCut}><Plus size={12} /> Add cut {nextCut.number}</button></span>
  const speechHint = !info.extension && nextCut?.speech ? nextCut.speech : null
  const added = info.extension ? (info.extension.cuts.length > 1 ? `Cuts ${info.extension.cuts[0]}–${info.extension.cuts[info.extension.cuts.length - 1]}` : `Cut ${info.extension.cuts[0]}`) : ''
  const banner = view.stale ? 'The transcript or the subtitles changed after this dialogue was compiled. Re-run Qwen to pick the changes up (your edits would be replaced).' : detail.sequence.cuts_changed ? 'The cuts of this sequence changed. Direct the sequence again after reviewing the dialogue.' : ''

  return <div className="grid min-h-0 flex-1 gap-4 overflow-y-auto p-5 lg:grid-cols-[minmax(0,24rem)_15rem_minmax(0,1fr)] lg:overflow-hidden" onKeyDown={onKeyDown}>
    <aside className="scrollbar min-h-0 space-y-4 lg:overflow-y-auto lg:pr-1">
      <PlayerSlot className="aspect-video">{!proxyReady && <div className="absolute inset-0 grid place-items-center bg-black/80 p-4 text-center text-xs text-[#aeb5c1]">The preview video is not ready yet.</div>}</PlayerSlot>
      <p className="muted text-[11px] leading-5">Playhead <PlayheadClock origin={info.start_time} /> in the sequence. <kbd className="rounded bg-[#262b35] px-1">J</kbd>/<kbd className="rounded bg-[#262b35] px-1">K</kbd> move between lines, <kbd className="rounded bg-[#262b35] px-1">Space</kbd> plays or pauses the selected line, <kbd className="rounded bg-[#262b35] px-1">Ctrl+Z</kbd>/<kbd className="rounded bg-[#262b35] px-1">Ctrl+Shift+Z</kbd> undo and redo (outside a text field). <strong className="font-semibold">Add line</strong> between two lines adds one; a transcript line the dialogue lost shows there as <strong className="font-semibold">Restore</strong>. The crosshair next to a time sets it to the playhead. On the timeline, drag a shot to place where it starts.</p>
      {marker && <BoundaryCard marker={marker} markers={markers} cuts={cuts} lines={lines} origin={info.start_time} duration={duration} disabled={busy}
        onPlace={place} onRelease={release} onClose={() => setSelectedMarker(null)} onSave={!draft && pointsDirty ? () => void save() : undefined} />}
      {draft && <section aria-label="Voices" className="rounded-xl border hairline bg-[#1b202a] p-4" inert={working && !autosaving}>
        <h3 className="text-sm font-semibold">Voices</h3>
        <p className="muted mb-3 text-[11px] leading-5">Decide who owns each voice once; it is applied to every line of that voice, and the bible keeps your decision.</p>
        {voices.length ? <ul className="space-y-2">{voices.map(({ label, voice, count }) => <li key={label} className="flex items-center gap-2">
          <span className="min-w-0 flex-1"><span className="block truncate font-mono text-[11px]">{label}</span><span className="muted text-[10px]">{count} line{count === 1 ? '' : 's'}{voice?.reason ? ` · ${voice.reason}` : ''}</span></span>
          <CharacterSelect imageIds={Object.fromEntries(characters.map(person => [person.name, person.id]))} projectId={projectId} className="field !w-36 !py-1 !text-xs" aria-label={`Character for ${label}`} value={voice?.character || ''} onChange={event => change(`set the voice ${label}`, current => applyVoice(current, label, event.target.value || null, characters))}>
            {options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
          </CharacterSelect></li>)}</ul> : <p className="muted text-xs">No voice labels in this range.</p>}
      </section>}
      {view.subtitles.length > 0 && <details className="rounded-xl border hairline bg-[#1b202a] text-xs"><summary className="cursor-pointer px-4 py-3 font-semibold text-[#aeb5c1] hover:text-white">Subtitles read from the picture ({view.subtitles.length})</summary>
        <ul className="scrollbar max-h-64 space-y-1 overflow-y-auto border-t hairline p-3">{view.subtitles.map(sub => <li key={sub.id}>
          <button type="button" className="w-full text-left hover:text-[#e0a96d]" onClick={() => { forget(); player.playRange(info.start_time + sub.t0, info.start_time + sub.t1) }}><span className="font-mono text-[10px] text-[#8b93a3]">{sub.t0.toFixed(1)}–{sub.t1.toFixed(1)}</span> {sub.text}</button></li>)}</ul></details>}
    </aside>

    {detail.timeline ? <DialogueTimeline duration={duration} origin={info.start_time} cuts={cuts} lines={lines} markers={markers} selectedLine={selected} selectedMarker={selectedMarker} disabled={busy}
      onSelectLine={pickLine} onSelectMarker={item => setSelectedMarker(item.id)} onPlace={place} onRelease={release} />
      : <section className="muted rounded-xl border hairline bg-[#161b24] p-4 text-xs">The cuts of this sequence are missing, so there is no timeline.</section>}

    <section aria-label="Dialogue" className="flex min-h-0 flex-col rounded-xl border hairline bg-[#1b202a]">
      <header className="flex shrink-0 flex-wrap items-center gap-2 border-b hairline px-4 py-3">
        <div className="mr-auto min-w-0">
          <h3 className="text-sm font-semibold">Dialogue</h3>
          <p className="muted text-[11px]">{state === 'confirmed' ? 'Saved: Direction uses this dialogue' : state === 'review' ? 'Dialogue and shot starts are ready to review' : state === 'running' ? 'Compiling dialogue and aligning shot starts' : 'Not compiled yet'}
            {result ? ` · ${result.origin === 'model' ? 'compiled with AI' : result.origin === 'source' ? 'original transcript' : 'edited by you'}${result.generation_seconds ? ` · ${Math.round(result.generation_seconds)} s` : ''}` : ''}</p>
        </div>
        {draft && <>
          <Chip tone={stats.review ? 'warn' : 'good'} title="Lines that are unsure, have no speaker, or continue in the next line">{stats.review} to review</Chip>
          <Chip tone="busy">{stats.changed} corrected</Chip>
          <div className="flex gap-1 rounded-lg border hairline p-0.5" role="tablist" aria-label="Filter lines">{([['all', `All ${stats.total}`], ['review', 'To review'], ['changed', 'Corrected']] as const).map(([value, text]) =>
            <button key={value} role="tab" aria-selected={filter === value} onClick={() => setFilter(value)} className={`rounded-md px-2.5 py-1 !text-[11px] font-semibold ${filter === value ? 'bg-[#3a2f1f] text-white' : 'text-[#aeb5c1] hover:text-white'}`}>{text}</button>)}</div>
          <span className="flex">
            <button type="button" className="rounded p-1.5 text-[#aeb5c1] hover:bg-[#272e3a] hover:text-white disabled:opacity-40" disabled={busy || !undoLabel} onClick={undo}
              aria-label={undoLabel ? `Undo: ${undoLabel}` : 'Undo'} title={undoLabel ? `Undo: ${undoLabel} (Ctrl+Z)` : 'Nothing to undo'}><Undo2 size={14} /></button>
            <button type="button" className="rounded p-1.5 text-[#aeb5c1] hover:bg-[#272e3a] hover:text-white disabled:opacity-40" disabled={busy || !redoLabel} onClick={redo}
              aria-label={redoLabel ? `Redo: ${redoLabel}` : 'Redo'} title={redoLabel ? `Redo: ${redoLabel} (Ctrl+Shift+Z)` : 'Nothing to redo'}><Redo2 size={14} /></button>
          </span>
        </>}
        {!speechHint && addButton}
      </header>
      {banner && <p role="status" className="flex shrink-0 items-start gap-2 bg-[#4a3a17] px-4 py-2 text-xs leading-5 text-[#ffd59a]"><AlertTriangle size={14} className="mt-0.5 shrink-0" /> {banner}</p>}
      {info.extension && state !== 'running' && <p role="status" className="flex shrink-0 items-start gap-2 bg-[#173a2b] px-4 py-2 text-xs leading-5 text-[#9ff0c8]"><Plus size={14} className="mt-0.5 shrink-0" />
        <span>{added} added. {stats.added ? `Its ${stats.added} line${stats.added > 1 ? 's are' : ' is'} marked new; review ${stats.added > 1 ? 'them' : 'it'}, then Save & continue: ` : 'Save & continue: '}
          {directed ? `the bible and the shot plan are written again${rewrite ? ', then every shot prompt is rewritten' : ''}.` : 'the director starts from this dialogue.'}</span></p>}
      {speechHint && nextCut && <p role="status" className="flex shrink-0 flex-wrap items-center gap-2 bg-[#2b2442] px-4 py-2 text-xs leading-5 text-[#d6c8ff]"><AlertTriangle size={14} className="shrink-0" />
        <span className="min-w-0 flex-1">Speech runs on past the end of the sequence into cut {nextCut.number}: “{speechHint.text_before}” <strong className="text-white">“{speechHint.words_after}”</strong></span>{addButton}</p>}

      {compileJob && <p role="status" className="flex items-center gap-2 px-4 py-2 text-xs text-[#d6c8ff]"><LoaderCircle size={14} className="animate-spin" aria-hidden />{compileJob.stage === 'Inputs changed, restarting' ? 'Restarting with your changes' : compileJob.status === 'queued' ? 'Dialogue compilation queued' : compileJob.stage}</p>}
      {sourceChanged && !working && <p role="alert" className="bg-[#4a3a17] px-4 py-2 text-xs text-[#ffd59a]">The saved dialogue changed. Copy any edits you want to keep, then <button type="button" className="underline" onClick={() => { if (result) { replace(result.content, 'load the current dialogue'); setBase(result.id, result.content) } }}>load the current dialogue</button>.</p>}
      {!draft ? <div className="flex flex-1 flex-col items-center justify-center gap-3 p-10 text-center">
          <WandSparkles size={22} className="text-[#e0a96d]" /><p className="text-sm font-semibold">The dialogue has not been compiled yet</p>
          {failedJob?.error && <p role="alert" className="max-w-md text-xs leading-5 text-[#ffaaa7]">The last attempt failed: {failedJob.error}</p>}
          <p className="muted max-w-md text-xs leading-5">Qwen reconciles the recognised speech with the burned-in subtitles so that wording, speakers and timing are right before the sequence is directed.</p>
          <div className="flex gap-2"><button type="button" className="btn btn-primary !text-xs" disabled={busy} onClick={() => void run('compile')}><WandSparkles size={13} /> Compile dialogue</button><button type="button" className="btn btn-quiet !text-xs" disabled={busy} onClick={useOriginal}>Use the original transcript</button></div>
        </div>
          : <>
            <ol className={`scrollbar min-h-0 flex-1 overflow-y-auto p-3 ${filter === 'all' ? '' : 'space-y-2'}`} aria-label="Dialogue lines" inert={working && !autosaving}>
              {shown.map((line, index) => {
                const row = <Row projectId={projectId} key={line.id} line={line} selected={selected === line.id} active={activeId === line.id} playing={!paused && playingId === line.id}
                  colour={colours.get(line.id) ?? lineColour(0)} shotsInside={inside.get(line.id) ?? ''} problems={problems[line.id] || []} duration={duration} added={isNew(line, newFrom)} options={options} characters={characters}
                  onSelect={setSelected} onPlay={play} onEdit={edit} onMerge={merge} onSplit={split} onDelete={remove} playhead={playhead} onMoveWords={moveText} />
                // With every line shown, the list index is the draft index, so a gap knows where a new line goes.
                return filter === 'all' ? [<Gap key={`gap-${line.id}`} index={index} restore={restorable.get(index) ?? []} disabled={busy} onAdd={add} />, row] : row
              })}
              {filter === 'all' && <Gap key="gap-end" index={lines.length} restore={restorable.get(lines.length) ?? []} disabled={busy} onAdd={add} />}
              {!shown.length && <li className="muted p-6 text-center text-sm">{lines.length ? 'No line matches this filter.' : 'Nobody speaks in this range.'}</li>}
            </ol>
            {draft.open_questions.length > 0 && <div className="shrink-0 border-t hairline px-4 py-2"><p className="label !mb-1">Dialogue questions</p><ul className="list-disc space-y-0.5 pl-5 text-xs leading-5 text-[#ffd59a]">{draft.open_questions.map((question, index) => <li key={index}>{question}</li>)}</ul></div>}
            <footer className="flex shrink-0 flex-wrap items-center gap-2 border-t hairline p-3">
              <span role="status" className="mr-auto text-[11px] text-[#aeb5c1]">{autosaving ? 'Saving dialogue…' : dirty ? 'Unsaved changes' : <span className="inline-flex items-center gap-1 text-[#9ff0c8]"><Check size={12} /> Dialogue saved</span>}{Object.keys(problems).length ? ` · ${Object.keys(problems).length} line${Object.keys(problems).length > 1 ? 's' : ''} need fixing` : ''}
                {points.length > 0 && ` · ${points.length} shot boundar${points.length > 1 ? 'ies' : 'y'} placed by you`}{pointsDirty && detail.plan ? ' · saving moves the planned shots, which must then be written again' : ''}</span>
              <button type="button" className="btn btn-quiet !py-2 !text-xs" disabled={busy} onClick={useOriginal} title="Replace everything with the original transcript, uncorrected">Use original transcript</button>
              <button type="button" className="btn btn-quiet !py-2 !text-xs" disabled={busy} onClick={rerun} title="Qwen compiles the dialogue again"><RefreshCw size={13} /> Re-run Qwen</button>
              <button type="button" className="btn btn-quiet !py-2 !text-xs" disabled={busy || sourceChanged || !dirty || Object.keys(problems).length > 0} onClick={() => void save()}><Save size={13} /> Save</button>
              <button type="button" className="btn btn-primary !py-2 !text-xs" disabled={busy || sourceChanged || Object.keys(problems).length > 0} onClick={() => void confirm()}
                title="Save this dialogue as final; the director starts from it">{state === 'confirmed' && !dirty ? 'Continue to Direction' : 'Save & continue to Direction'}</button>
            </footer>
          </>}
    </section>
  </div>
}
