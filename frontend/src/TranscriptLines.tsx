import { CharacterSelect } from './CharacterSelect'
import { useEffect, useMemo, useRef, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import { Check, Merge, Plus, Scissors, Trash2, UserRoundSearch, X } from 'lucide-react'
import type { ContextItem, Cut, TranscriptSegment } from './api'
import { IconButton } from './EditorUi'
import { contiguousRange, crossing, speakerColor, speakerConfidence, stamp } from './lineEditView'
import { CharacterOptions } from './CharacterOptions'
import { NEW_CARD } from './unregisteredView'

/** Select value: keep the speaker as it is and never ask about the line again (speaker_source left_unknown). */
const LEAVE = '__left_unknown'

/** The line being worked on: an existing one opened for editing, a new one, or the result of a merge that is not saved yet. */
export type Draft = {
  kind: 'edit' | 'new' | 'merge'
  /** The edited line; null for a new one. */
  id: string | null
  /** The lines a merge replaces. */
  ids: string[]
  start: number
  end: number
  text: string
  speaker_label: string
  character_context_id: string | null
  /** What the draft started as, to tell whether it holds changes. */
  base: { start: number; end: number; text: string; speaker_label: string; character_context_id: string | null }
}

export function draftDirty(draft: Draft) {
  const { base } = draft
  return draft.kind === 'merge' || draft.text !== base.text || draft.start !== base.start || draft.end !== base.end || draft.character_context_id !== base.character_context_id
}

type Props = {
  cut: Pick<Cut, 'start_time' | 'end_time'>
  lines: TranscriptSegment[]
  characters: ContextItem[]
  names: Map<string, string>
  selected: string[]
  onSelect: (ids: string[]) => void
  /** A plain click (no drag, no Shift) on a row: the speaker review uses it to move to that line. */
  onOpen?: (line: TranscriptSegment) => void
  draft: Draft | null
  onDraft: (draft: Draft) => void
  busy: boolean
  /** The playhead, in episode seconds. */
  time: number
  onEdit: (line: TranscriptSegment) => void
  onSave: () => void
  onCancel: () => void
  onDelete: () => void
  /** `caret` is the textarea's cursor offset. */
  onSplit: (caret: number) => void
  canSplit: boolean
  onMerge: () => void
  onAdd: () => void
  /** ``leftUnknown``: keep the speaker as it is and never ask again. */
  onAssign: (line: TranscriptSegment, characterId: string | null, leftUnknown?: boolean) => void
  /** Makes the card a "+ Unregistered N" choice stands for; without it the choice is not offered. */
  newCard?: () => Promise<string | null>
  /** The person accepts the speakers as they are. */
  onConfirm: (lines: TranscriptSegment[]) => void
  /** Opens the speaker review (one line at a time, keys pick the speaker); not offered inside the review itself. */
  onIdentify?: () => void
  hint?: ReactNode
}

type Item = { type: 'line'; line: TranscriptSegment } | { type: 'draft' }

const INTERACTIVE = 'select,button,textarea,input,a'

export function TranscriptLines({ cut, lines, characters, names, selected, onSelect, onOpen, draft, onDraft, busy, time, onEdit, onSave, onCancel, onDelete, onSplit, canSplit, onMerge, onAdd, onAssign, newCard, onConfirm, onIdentify, hint }: Props) {
  const area = useRef<HTMLTextAreaElement>(null)
  const anchor = useRef<string | null>(null)
  const dragging = useRef(false)
  const moved = useRef(false)
  useEffect(() => {
    const stop = () => { dragging.current = false }
    window.addEventListener('pointerup', stop); window.addEventListener('pointercancel', stop)
    return () => { window.removeEventListener('pointerup', stop); window.removeEventListener('pointercancel', stop) }
  }, [])

  const items = useMemo<Item[]>(() => {
    const result: Item[] = []
    let placed = false
    for (const line of lines) {
      const replaced = draft && ((draft.kind === 'edit' && draft.id === line.id) || (draft.kind === 'merge' && draft.ids.includes(line.id)))
      if (replaced) { if (!placed) { result.push({ type: 'draft' }); placed = true } continue }
      if (draft?.kind === 'new' && !placed && line.start_time > draft.start) { result.push({ type: 'draft' }); placed = true }
      result.push({ type: 'line', line })
    }
    if (draft && !placed) result.push({ type: 'draft' })
    return result
  }, [lines, draft])
  const unsure = useMemo(() => lines.filter(line => line.character_context_id && speakerConfidence(line)), [lines])
  const order = useMemo(() => lines.filter(line => !(draft?.kind === 'merge' && draft.ids.includes(line.id))).map(line => line.id), [lines, draft])

  // The selected line scrolls into view when it was picked on the graph.
  const list = useRef<HTMLUListElement>(null)
  useEffect(() => {
    if (selected.length !== 1) return
    list.current?.querySelector(`[data-line="${CSS.escape(selected[0])}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [selected])

  function press(event: PointerEvent, id: string) {
    if (event.button !== 0 || (event.target as HTMLElement).closest(INTERACTIVE)) return
    if (event.shiftKey && anchor.current) onSelect(contiguousRange(order, anchor.current, id))
    else { anchor.current = id; onSelect([id]) }
    dragging.current = true
    moved.current = false
  }
  function enter(id: string) {
    if (dragging.current && anchor.current) { moved.current = true; onSelect(contiguousRange(order, anchor.current, id)) }
  }
  function release(event: PointerEvent, line: TranscriptSegment) {
    if (!onOpen || event.button !== 0 || event.shiftKey || moved.current || !dragging.current || (event.target as HTMLElement).closest(INTERACTIVE)) return
    onOpen(line)
  }
  function rowKey(event: KeyboardEvent, line: TranscriptSegment) {
    if (event.target !== event.currentTarget) return
    if (event.key === 'Enter') { event.preventDefault(); onEdit(line) }
    else if (event.key === ' ') { event.preventDefault(); anchor.current = line.id; onSelect([line.id]) }
    else if (event.key === 'Escape') onSelect([])
  }
  const speakerSelect = (value: string | null, label: string, onChange: (id: string | null) => void, unassignedStyle: boolean, onLeave?: () => void) =>
    <CharacterSelect projectId={characters[0]?.project_id} aria-label={label} disabled={busy} value={value || ''} onChange={event => {
      const chosen = event.target.value
      if (chosen === LEAVE) onLeave?.()
      else if (chosen === NEW_CARD) void newCard?.().then(id => { if (id) onChange(id) })
      else onChange(chosen || null)
    }}
      className={`field shrink-0 !w-[6.2rem] !rounded-md !py-0.5 !text-[10px] ${unassignedStyle ? '!border-[#6d5526] !text-[#f0c979]' : ''}`}>
      <option value="">Unassigned</option><CharacterOptions characters={characters} allowNew={!!newCard} />
      {onLeave && <option value={LEAVE}>Don't ask again (keep as it is)</option>}
    </CharacterSelect>

  function draftRow() {
    if (!draft) return null
    const color = speakerColor(draft.character_context_id ? names.get(draft.character_context_id) || draft.speaker_label : draft.speaker_label || 'Unknown speaker')
    const valid = !!draft.text.trim() && draft.end > draft.start
    const title = draft.kind === 'new' ? 'New line' : draft.kind === 'merge' ? `Merged line from ${draft.ids.length} lines` : 'Editing'
    const onKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
      if (event.key === 'Escape') { event.preventDefault(); onCancel() }
      else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); if (valid && !busy) onSave() }
    }
    return <li key="draft" className="rounded-md border border-[#7a4a57] bg-[#1d171c] p-2" style={{ borderLeftColor: color, borderLeftWidth: 3 }}>
      <div className="mb-1 flex items-center gap-1.5">
        <span className="min-w-0 flex-1 truncate text-[10px] font-bold uppercase tracking-wide" style={{ color }}>{title}</span>
        <span className="muted shrink-0 text-[10px] tabular-nums">{stamp(draft.start)}–{stamp(draft.end)}</span>
        {speakerSelect(draft.character_context_id, 'Who speaks this line?', id => onDraft({ ...draft, character_context_id: id }), !draft.character_context_id)}
      </div>
      <textarea ref={area} autoFocus aria-label="Line text" className="field min-h-[3.25rem] w-full resize-y !py-1.5 text-[12px] leading-[1.45]" maxLength={20000} value={draft.text} disabled={busy}
        placeholder={draft.kind === 'new' ? 'What is said here? Drag the handles on the waveform to time it.' : undefined}
        onChange={event => onDraft({ ...draft, text: event.target.value })} onKeyDown={onKey} />
      <div className="mt-1.5 flex items-center gap-1">
        {draft.kind === 'edit' && <IconButton icon={Scissors} label="Split at the cursor" size="sm" disabled={busy || !canSplit} onClick={() => onSplit(area.current?.selectionStart ?? 0)}
          title={canSplit ? 'Split the line at the text cursor' : 'Save the new timing before splitting'} />}
        <IconButton icon={Check} label="Save" shortcut="Ctrl+Enter" size="sm" tone="primary" disabled={busy || !valid || !draftDirty(draft)} onClick={onSave} />
        {draft.kind === 'edit' && <IconButton icon={Trash2} label="Delete this line" size="sm" tone="danger" disabled={busy} onClick={onDelete} />}
        <IconButton icon={X} label="Cancel" shortcut="Esc" size="sm" disabled={busy} onClick={onCancel} />
        <span className="flex-1" />
        {draft.kind === 'merge' && <span className="muted text-[10px]">Not saved yet</span>}
      </div>
    </li>
  }

  return <div className="flex min-h-0 flex-1 flex-col">
    <div className="mb-1.5 flex shrink-0 items-center gap-2">
      <p className="label !mb-0 flex-1">Spoken words</p>
      {selected.length >= 2 && !draft && <>
        <span className="muted text-[10px]">{selected.length} selected</span>
        <IconButton icon={Merge} label="Merge the selected lines" size="sm" text="Merge" disabled={busy} onClick={onMerge} />
        <IconButton icon={X} label="Clear the selection" size="sm" onClick={() => onSelect([])} />
      </>}
      {unsure.length > 0 && !draft && <IconButton icon={Check} label="Confirm the speaker of every line marked unsure or check, as it is" size="sm" text={`Confirm ${unsure.length}`} disabled={busy} onClick={() => onConfirm(unsure)} />}
      {onIdentify && !draft && <IconButton icon={UserRoundSearch} label="Identify speakers one line at a time, picking each with a key" size="sm" text="Identify" onClick={onIdentify} />}
      <IconButton icon={Plus} label="Add a line at the playhead" size="sm" text="Add" disabled={busy || !!draft} onClick={onAdd} />
    </div>
    {items.length ? <ul ref={list} role="listbox" aria-multiselectable aria-label="Spoken lines" className="scrollbar min-h-0 max-h-80 flex-1 space-y-1 overflow-y-auto pr-0.5 lg:max-h-none">
      {items.map(item => {
        if (item.type === 'draft') return draftRow()
        const line = item.line
        const active = time >= line.start_time && time < line.end_time
        const isSelected = selected.includes(line.id)
        const assigned = line.character_context_id ? names.get(line.character_context_id) : null
        const speaker = assigned || line.speaker_label || 'Unknown speaker'
        const color = speakerColor(speaker)
        const side = crossing(line, cut)
        const sure = speakerConfidence(line, names)
        return <li key={line.id} data-line={line.id} role="option" aria-selected={isSelected} tabIndex={0} className="flex select-none items-start gap-1.5 outline-none focus-visible:[&>div]:ring-1 focus-visible:[&>div]:ring-[#c3aeff]"
          onPointerDown={event => press(event, line.id)} onPointerEnter={() => enter(line.id)} onPointerUp={event => release(event, line)} onKeyDown={event => rowKey(event, line)} onDoubleClick={event => { if (!(event.target as HTMLElement).closest(INTERACTIVE)) onEdit(line) }}
          title="Double-click to edit">
          <div style={{ borderLeftColor: color }} className={`min-w-0 flex-1 cursor-pointer rounded-md border-l-[3px] px-2 py-1 text-left ${isSelected ? 'bg-[#3a3058] ring-1 ring-[#8f78d8]' : active ? 'bg-[#322a48]' : 'bg-[#232a35] hover:bg-[#2a3140]'}`}>
            <span className="flex items-center gap-1.5"><span style={{ color }} className="block min-w-0 truncate text-[10px] font-bold uppercase tracking-wide">{speaker}</span>
              {side && <span className="shrink-0 rounded border border-[#6d5526] px-1 text-[9px] text-[#f0c979]" title={`${stamp(line.start_time)}–${stamp(line.end_time)}`}>{side === 'before' ? 'starts before cut' : side === 'after' ? 'continues after cut' : 'spans the cut'}</span>}
              {sure && <button type="button" disabled={busy || !line.character_context_id} onClick={() => onConfirm([line])} className={`shrink-0 rounded border px-1 text-[9px] ${sure.blocking ? 'border-[#8a6a2a] bg-[#3a2c12] text-[#f5c678]' : 'border-[#4a4a3a] text-[#c9bd8a]'}`} title={`${sure.detail}. Click to confirm the speaker as it is.`}>{sure.label} · confirm</button>}
              <span className="muted ml-auto shrink-0 text-[9px] tabular-nums">{stamp(line.start_time)}–{stamp(line.end_time)}</span></span>
            <span className="block break-words text-[12px] leading-[1.45]">{line.text}</span>
          </div>
          {speakerSelect(line.character_context_id, assigned ? `Character speaking "${line.text.slice(0, 48)}"` : 'Who speaks this line?', id => onAssign(line, id), !line.character_context_id,
            line.speaker_source !== 'left_unknown' && (!line.character_context_id || sure?.blocking) ? () => onAssign(line, line.character_context_id, true) : undefined)}
        </li>
      })}
    </ul> : draft ? <ul className="space-y-1">{draftRow()}</ul> : <p className="muted text-[11px]">No transcript segments overlap this cut.</p>}
    <p className="muted mt-1.5 shrink-0 text-[10px] leading-4">{hint}</p>
  </div>
}
