import { useEffect, useMemo, useState, type RefObject } from 'react'
import { Pause, Play } from 'lucide-react'
import { mediaUrl, type ContextItem, type Cut, type TranscriptSegment, type Waveform } from './api'
import { CutWaveform } from './CutWaveform'
import { IconButton } from './EditorUi'
import { contiguousRange, stamp, windowFor, type Span } from './lineEditView'
import { TranscriptLines } from './TranscriptLines'
import { useLineEdits, useLinePlayer, useWaveformPeaks } from './useLineEdits'
import { requestSpeakerReview, speakerOpen } from './speakerQueueView'
import { useVocals, useWaveLayers, VocalsControl } from './VocalsControl'
import { playbackSource, uncoveredVoice } from './vocalsView'

/** Seconds from the start of the cut. It lives here, not in the dialog, so a playing video does not re-render the whole Results tab. */
function useCutTime(video: RefObject<HTMLVideoElement | null>, start: number, end: number, enabled: boolean) {
  const [time, setTime] = useState(0)
  useEffect(() => {
    const player = video.current
    if (!player || !enabled) return
    const sync = () => setTime(Math.max(0, Math.min(end - start, player.currentTime - start)))
    const events = ['timeupdate', 'seeked', 'loadedmetadata'] as const
    for (const name of events) player.addEventListener(name, sync)
    sync()
    return () => { for (const name of events) player.removeEventListener(name, sync) }
  }, [video, start, end, enabled])
  return time
}

type Props = {
  cut: Cut
  waveform: Waveform | null
  transcript: TranscriptSegment[]
  hasAudio: boolean
  preparing: boolean
  video: RefObject<HTMLVideoElement | null>
  canPlay: boolean
  episodeId: string
  characters: ContextItem[]
  names: Map<string, string>
  busy: boolean
  onAssign: (line: TranscriptSegment, characterId: string | null, leftUnknown?: boolean) => void
  newCard?: () => Promise<string | null>
  onConfirm: (lines: TranscriptSegment[]) => void
  onChanged: () => void
}

/**
 * The waveform of a cut with its lines, and the list to correct them: rewrite, split, merge, delete, add and retime.
 * Lines are whole sentences, so one may start before the cut or end after it: the graph then starts and ends where the lines do,
 * shows the cut's boundaries, and a line added here cannot be dragged out of the cut.
 * The editing and playback live in useLineEdits.ts, shared with the speaker review.
 */
export function CutLineEditor({ cut, waveform, transcript, hasAudio, preparing, video, canPlay, episodeId, characters, names, busy, onAssign, newCard, onConfirm, onChanged }: Props) {
  const lines = useMemo(() => transcript.filter(line => !line.deleted && !line.superseded_by && line.start_time < cut.end_time && line.end_time > cut.start_time).sort((a, b) => a.start_time - b.start_time || a.id.localeCompare(b.id)), [transcript, cut.start_time, cut.end_time])
  const view = useMemo(() => windowFor(cut, lines), [cut.start_time, cut.end_time, lines])
  const cutSpan = useMemo<Span>(() => ({ start: cut.start_time, end: cut.end_time }), [cut.start_time, cut.end_time])
  const edits = useLineEdits({ episodeId, lines, view, bounds: cut, names, onChanged })
  const { live, draft, setDraft, setSelected } = edits

  // The detailed waveform of exactly the window; the episode overview is drawn until it arrives.
  const audioAvailable = hasAudio && !preparing
  const vocals = useVocals(episodeId, audioAvailable)
  const [layers, setLayers] = useWaveLayers()
  const { bars, fine, voices, songs } = useWaveformPeaks(episodeId, view, audioAvailable, waveform, vocals.version)
  const gaps = useMemo(() => uncoveredVoice(voices, view, [...lines.map(line => ({ start: line.start_time, end: line.end_time })), ...songs]), [voices, view, lines, songs])
  const track = playbackSource(layers, vocals.ready)

  // Playback: the episode audio over the whole window. The video stays inside the cut, so only one of them plays.
  const [source, setSource] = useState<'audio' | 'video'>('video')
  const player = useLinePlayer(() => { setSource('audio'); video.current?.pause() })
  const videoTime = useCutTime(video, cut.start_time, cut.end_time, canPlay)
  const playhead = source === 'audio' ? player.time : cut.start_time + videoTime
  useEffect(() => {
    const element = video.current
    if (!element || !canPlay) return
    const onPlay = () => { player.pause(); setSource('video') }
    element.addEventListener('play', onPlay)
    return () => element.removeEventListener('play', onPlay)
  }, [video, canPlay, player.pause])
  // Moving to another cut leaves nothing half-done behind.
  useEffect(() => {
    player.stop(); setSource('video'); setDraft(null); setSelected([])
  }, [cut.id])
  // Switching between the voices and the original stops playback: the element loads the other file.
  useEffect(() => { player.stop() }, [track])

  function playFrom(start: number, end: number) { setSource('audio'); player.playFrom(start, end) }
  function togglePlay() {
    if (player.playing) { player.pause(); return }
    playFrom(playhead >= view.start && playhead < view.end - 0.05 ? playhead : view.start, view.end)
  }
  function seek(time: number) {
    player.seek(time, view.end); setSource('audio')
    if (video.current && time >= cut.start_time && time <= cut.end_time) video.current.currentTime = time
  }
  const order = useMemo(() => lines.map(line => line.id), [lines])
  const message = preparing ? 'Preparing audio and waveform…' : !hasAudio ? 'This episode has no audio track.' : fine && !fine.length && !bars.length ? 'Waveform unavailable. Run Prepare to rebuild it.' : undefined
  const { playable } = edits

  return <div className="flex min-h-0 flex-1 flex-col gap-2">
    <div className="flex shrink-0 items-center gap-2">
      <VocalsControl vocals={vocals} layers={layers} onLayers={setLayers} />
      <span className="flex-1" />
      {gaps.length > 0 && <span className="text-[10px] text-[#f0a64a]" title="Amber marks under the waveform: the voice track has speech there and no line covers it. Click one to play it, double-click to add a line.">{gaps.length} voice{gaps.length > 1 ? 's' : ''} with no line</span>}
    </div>
    <CutWaveform view={view} cut={cutSpan} bars={bars} voices={voices} layers={layers} gaps={gaps} bands={edits.bands} playhead={playhead} handles={edits.handles} message={message}
      onGap={(gap, add) => add ? edits.add(playhead, gap) : playFrom(gap.start, gap.end)}
      onSeek={seek} onSelectBand={(id, additive) => { if (id !== '__draft') setSelected(additive && live.length ? contiguousRange(order, live[0], id) : [id]) }} />
    {audioAvailable && <audio ref={player.audio} preload="none" src={mediaUrl(episodeId, track)} className="hidden" />}
    <div className="flex shrink-0 items-center gap-1.5">
      <IconButton icon={player.playing ? Pause : Play} label={player.playing ? 'Pause' : 'Play'} size="sm" tone="primary" disabled={!audioAvailable} onClick={togglePlay} />
      <IconButton icon={Play} text="Line" label={playable && live.length > 1 ? 'Play the selected lines' : 'Play the selected line'} size="sm" disabled={!audioAvailable || !playable} onClick={() => playable && playFrom(playable.start, playable.end)} />
      <span className="muted ml-1 text-[10px] tabular-nums" title="Playhead (episode time)">{stamp(playhead)}</span>
      <span className="flex-1" />
      <span className="muted truncate text-[10px] tabular-nums" title="The part of the audio shown above">{stamp(view.start)} → {stamp(view.end)}</span>
    </div>
    <TranscriptLines cut={cut} lines={lines} characters={characters} names={names} selected={live} onSelect={setSelected} draft={draft} onDraft={setDraft} busy={busy || edits.working} time={playhead}
      onEdit={edits.edit} onSave={() => void edits.save()} onCancel={() => setDraft(null)} onDelete={() => void edits.remove()} onRemove={line => void edits.remove(line)} onSplit={caret => void edits.split(caret)} canSplit={edits.canSplit} onMerge={edits.merge} onAdd={() => edits.add(playhead)} onMergeNext={edits.mergeNext} onSplitPauses={edits.splitPauses} onAssign={onAssign} newCard={newCard} onConfirm={onConfirm}
      onIdentify={() => requestSpeakerReview(live[0] ?? lines.find(speakerOpen)?.id ?? null)}
      hint={edits.mixedSpeakers ? 'These lines have different speakers: pick who speaks the merged line.' : 'Click a line to see its range above (drag it there to move it); click its words to edit them, Enter saves; drag across lines to select several. Lines may extend beyond the cut.'} />
  </div>
}
