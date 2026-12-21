import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import { clampEdge, moveSpan, percentIn, stamp, timeAt, type Span } from './lineEditView'
import { layerScale, type WaveLayers } from './vocalsView'

/** One line drawn over the waveform. */
export type Band = { id: string; span: Span; color: string; selected: boolean; label: string }
/**
 * The two draggable edges of the line being timed, and where they may go. `id` is its band, which can be dragged as a whole
 * when `onMove` is given (the length stays).
 */
export type Handles = { id?: string; span: Span; bounds: Span; onCommit: (edge: 'start' | 'end', value: number) => void | Promise<void>; onMove?: (span: Span) => void | Promise<void> }

type Props = {
  /** The stretch of audio shown, and the cut inside it. */
  view: Span
  cut: Span
  /** Peaks from 0 to 1, evenly spread over the view. */
  bars: number[]
  /** The voice track's peaks over the same bins (music and effects removed), when it exists. */
  voices?: number[] | null
  /** Which of the two to draw; without `voices` only the original is drawn. */
  layers?: WaveLayers
  /** Voice no line covers (vocalsView.uncoveredVoice): marked under the graph. */
  gaps?: Span[]
  /** Click on a gap mark plays it; double-click starts a new line over it. */
  onGap?: (gap: Span, add: boolean) => void
  bands: Band[]
  playhead: number
  handles: Handles | null
  /** Shown instead of the graph (no audio, still preparing). */
  message?: string
  onSeek: (time: number) => void
  onSelectBand: (id: string, additive: boolean) => void
  /** Drawn beside the playhead and moving with it (the speaker review: who speaks there). */
  follow?: ReactNode
  /** A taller graph, for room under `follow`. */
  tall?: boolean
}

const NUDGE = 0.01
const NUDGE_FAST = 0.1

/** The waveform of the cut and of the lines that cross its edges, with the cut's boundaries and the timing handles. */
export function CutWaveform({ view, cut, bars, voices, layers = 'both', gaps = [], onGap, bands, playhead, handles, message, onSeek, onSelectBand, follow, tall }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const [drag, setDrag] = useState<{ edge: 'start' | 'end'; value: number } | null>(null)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])
  const fraction = (event: { clientX: number }) => {
    const rect = box.current?.getBoundingClientRect()
    return rect && rect.width > 0 ? (event.clientX - rect.left) / rect.width : 0
  }
  // Dragging the whole band: where the pointer went down, the span then, and the span now (moved once past a few pixels).
  const [moving, setMoving] = useState<{ x: number; base: Span; span: Span; moved: boolean } | null>(null)
  const span = handles && moving?.moved ? moving.span : handles && drag ? { ...handles.span, [drag.edge]: drag.value } as Span : handles?.span
  const hasVoices = !!voices?.length
  const shown: WaveLayers = hasVoices ? layers : 'original'
  const scale = layerScale(shown, bars, voices)
  const height = (peak: number) => Math.max(2, Math.min(94, peak * scale * 94))
  const startPercent = percentIn(view, cut.start), endPercent = percentIn(view, cut.end)

  async function finish(edge: 'start' | 'end', value: number) {
    window.clearTimeout(timer.current)
    try { if (handles && value !== handles.span[edge]) await handles.onCommit(edge, value) }
    finally { setDrag(null) }
  }
  function nudge(edge: 'start' | 'end', delta: number) {
    if (!handles) return
    const base = drag?.edge === edge ? drag.value : handles.span[edge]
    const value = clampEdge(edge, base + delta, handles.span, handles.bounds)
    setDrag({ edge, value })
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => void finish(edge, value), 500)
  }
  const handleProps = (edge: 'start' | 'end') => ({
    onPointerDown: (event: PointerEvent<HTMLDivElement>) => {
      if (!handles) return
      event.preventDefault(); event.stopPropagation()
      event.currentTarget.setPointerCapture(event.pointerId)
      setDrag({ edge, value: handles.span[edge] })
    },
    onPointerMove: (event: PointerEvent<HTMLDivElement>) => {
      if (!handles || drag?.edge !== edge) return
      setDrag({ edge, value: clampEdge(edge, timeAt(view, fraction(event)), handles.span, handles.bounds) })
    },
    onPointerUp: () => { if (drag?.edge === edge) void finish(edge, drag.value) },
    onPointerCancel: () => setDrag(null),
    onBlur: () => { if (drag?.edge === edge && timer.current !== undefined) void finish(edge, drag.value) },
    onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
      event.preventDefault()
      nudge(edge, (event.key === 'ArrowLeft' ? -1 : 1) * (event.shiftKey ? NUDGE_FAST : NUDGE))
    },
  })

  const height_ = tall ? 'h-36' : 'h-24'
  const playheadPercent = percentIn(view, playhead)
  if (message) return <div className="muted flex h-24 items-center justify-center rounded-md bg-[#11151d] text-xs">{message}</div>
  return <div ref={box} className={`relative ${height_} touch-none select-none overflow-hidden rounded-md bg-[#11151d]`} role="group" aria-label="Waveform of this cut and the lines that cross it" onPointerDown={event => { if (event.button === 0) onSeek(timeAt(view, fraction(event))) }}>
    {bars.length ? <svg viewBox={`0 0 ${bars.length} 100`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
      {shown !== 'voices' && bars.map((peak, index) => <rect key={index} x={index + 0.1} y={(100 - height(peak)) / 2} width="0.8" height={height(peak)} rx="0.3" fill={shown === 'both' ? '#4a5263' : '#a58ad9'} />)}
      {shown !== 'original' && voices!.map((peak, index) => <rect key={`v${index}`} x={index + 0.1} y={(100 - height(peak)) / 2} width="0.8" height={height(peak)} rx="0.3" fill="#a58ad9" />)}
    </svg> : <p className="muted pointer-events-none absolute inset-0 flex items-center justify-center text-xs">Loading waveform…</p>}
    {hasVoices && <span className="pointer-events-none absolute bottom-1 right-1 z-[3] rounded bg-[#11151d]/80 px-1 text-[9px] font-semibold uppercase tracking-wide text-[#a58ad9]">{shown === 'both' ? <>voices <span className="text-[#7d879a]">· original</span></> : shown === 'voices' ? 'voices only' : 'original'}</span>}
    {gaps.map(gap => {
      const left = percentIn(view, gap.start), right = percentIn(view, gap.end)
      return <button key={`${gap.start}`} type="button" title={`Voice with no line, ${stamp(gap.start)}–${stamp(gap.end)}. Click to play it; double-click to add a line here.`} aria-label={`Voice with no line at ${stamp(gap.start)}`}
        onPointerDown={event => { if (event.button !== 0) return; event.stopPropagation(); onSeek(gap.start); onGap?.(gap, false) }} onDoubleClick={event => { event.stopPropagation(); onGap?.(gap, true) }}
        className="absolute bottom-0 z-[4] h-2 cursor-pointer rounded-t-sm bg-[#f0a64a] hover:h-3 focus:outline-none focus-visible:ring-1 focus-visible:ring-white" style={{ left: `${left}%`, width: `${Math.max(0.4, right - left)}%` }} />
    })}
    {/* Outside the cut the sound is dimmed: it belongs to the neighbouring cut, but a line may run into it. */}
    {startPercent > 0 && <div className="pointer-events-none absolute inset-y-0 left-0 bg-[#0b0e14]/60" style={{ width: `${startPercent}%` }} />}
    {endPercent < 100 && <div className="pointer-events-none absolute inset-y-0 right-0 bg-[#0b0e14]/60" style={{ width: `${100 - endPercent}%` }} />}
    {bands.map(band => {
      const movable = !!handles?.onMove && handles.id === band.id
      const place = movable && moving?.moved ? moving.span : band.span
      const left = percentIn(view, place.start), right = percentIn(view, place.end)
      return <div key={band.id} title={movable ? `${band.label}\nDrag to move the whole line.` : band.label}
        onPointerDown={event => {
          if (event.button !== 0) return
          event.stopPropagation(); onSelectBand(band.id, event.shiftKey); onSeek(timeAt(view, fraction(event)))
          if (!movable || event.shiftKey || !handles) return
          event.currentTarget.setPointerCapture(event.pointerId)
          setMoving({ x: event.clientX, base: handles.span, span: handles.span, moved: false })
        }}
        onPointerMove={event => {
          if (!moving || !handles) return
          const moved = moving.moved || Math.abs(event.clientX - moving.x) > 3
          if (!moved) return
          const rect = box.current?.getBoundingClientRect()
          const delta = rect && rect.width > 0 ? (event.clientX - moving.x) / rect.width * (view.end - view.start) : 0
          setMoving({ ...moving, moved, span: moveSpan(moving.base, delta, handles.bounds) })
        }}
        onPointerUp={() => {
          const done = moving
          if (!done) return
          if (!done.moved || !handles?.onMove || (done.span.start === done.base.start && done.span.end === done.base.end)) { setMoving(null); return }
          void Promise.resolve(handles.onMove(done.span)).finally(() => setMoving(null))
        }}
        onPointerCancel={() => setMoving(null)}
        className={`absolute inset-y-0 ${movable ? moving?.moved ? 'cursor-grabbing' : 'cursor-grab' : 'cursor-pointer'} ${band.selected ? 'z-[2]' : 'z-[1]'}`}
        style={{ left: `${left}%`, width: `${Math.max(0.3, right - left)}%`, background: `${band.color}${band.selected ? '55' : '26'}`, borderBottom: `3px solid ${band.color}`, boxShadow: band.selected ? `inset 0 0 0 1px ${band.color}` : undefined }} />
    })}
    {[{ at: startPercent, text: 'Cut start' }, { at: endPercent, text: 'Cut end' }].map(mark => <div key={mark.text} className="pointer-events-none absolute inset-y-0 z-[3] border-l border-dashed border-[#f2c879]" style={{ left: `${mark.at}%` }}>
      <span className={`absolute top-0 whitespace-nowrap bg-[#11151d]/80 px-1 text-[9px] font-semibold uppercase tracking-wide text-[#f2c879] ${mark.at > 85 ? 'right-0' : 'left-0'}`}>{mark.text}</span></div>)}
    <span className="pointer-events-none absolute inset-y-0 z-[4] w-px bg-white" style={{ left: `${playheadPercent}%` }} />
    {follow && playheadPercent >= 0 && playheadPercent <= 100 && <div className="pointer-events-none absolute top-4 z-[6]"
      style={playheadPercent > 55 ? { right: `calc(${100 - playheadPercent}% + 4px)` } : { left: `calc(${playheadPercent}% + 4px)` }}>{follow}</div>}
    {handles && span && (['start', 'end'] as const).map(edge => {
      const value = span[edge]
      const active = drag?.edge === edge
      return <div key={edge} role="slider" tabIndex={0} aria-label={edge === 'start' ? 'Line start' : 'Line end'} aria-valuemin={handles.bounds.start} aria-valuemax={handles.bounds.end} aria-valuenow={value} aria-valuetext={stamp(value)}
        title={`${edge === 'start' ? 'Start' : 'End'} ${stamp(value)}. Drag, or use the arrow keys (Shift for bigger steps).`}
        className="absolute inset-y-0 z-[5] flex w-3 -translate-x-1/2 cursor-ew-resize items-center justify-center focus:outline-none" style={{ left: `${percentIn(view, value)}%` }} {...handleProps(edge)}>
        <span className={`h-full w-1 rounded-full ${active ? 'bg-white' : 'bg-[#e9deff]'} shadow-[0_0_0_1px_#11151d]`} />
        <span className="absolute top-1/2 h-6 w-2.5 -translate-y-1/2 rounded bg-[#e9deff] shadow-[0_0_0_1px_#11151d]" />
        {active && <span className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-black px-1 text-[10px] tabular-nums text-white">{stamp(value)}</span>}
      </div>
    })}
  </div>
}
