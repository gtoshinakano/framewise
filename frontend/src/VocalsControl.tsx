import { useCallback, useEffect, useState } from 'react'
import { AudioLines, Loader2, Mic, Waves } from 'lucide-react'
import { api } from './api'
import { SegmentedControl } from './EditorUi'
import { useEpisodeEvents } from './episodeEvents'
import { usePref } from './layoutPrefs'
import { useToast } from './Toasts'
import { vocalsNote, type VocalsStatus, type WaveLayers } from './vocalsView'

/** The episode's voice track (music and effects removed): its state, refreshed by the episode's events, and a way to make it. */
export function useVocals(episodeId: string, enabled = true) {
  const [status, setStatus] = useState<VocalsStatus | null>(null)
  const toast = useToast()
  const reload = useCallback(() => {
    if (!enabled) return
    void api<VocalsStatus>(`/episodes/${encodeURIComponent(episodeId)}/vocals`).then(setStatus, () => setStatus(null))
  }, [episodeId, enabled])
  useEffect(reload, [reload])
  useEpisodeEvents(change => { if (change.jobs || change.queue) reload() }, episodeId)
  const separate = useCallback(async () => {
    try {
      await api(`/episodes/${encodeURIComponent(episodeId)}/vocals`, { method: 'POST' })
      reload()
    } catch (err) { toast({ tone: 'error', message: (err as Error).message }) }
  }, [episodeId, reload, toast])
  const ready = status?.state === 'ready'
  return { status, ready, version: ready ? status?.version ?? null : null, separate }
}

/** Which waveform layers the line editors draw; remembered for the viewer. */
export function useWaveLayers() {
  return usePref<WaveLayers>('lineEditor.waveLayers', 'both')
}

const LAYERS = [
  { value: 'both' as const, label: 'Both', icon: AudioLines },
  { value: 'voices' as const, label: 'Voices', icon: Mic },
  { value: 'original' as const, label: 'Original', icon: Waves },
]

/**
 * Above a line waveform: pick the layers once the voice track exists (Voices also plays the voices alone), otherwise a button
 * that separates the episode's voices on the audio GPU, with its progress.
 */
export function VocalsControl({ vocals, layers, onLayers }: { vocals: ReturnType<typeof useVocals>; layers: WaveLayers; onLayers: (value: WaveLayers) => void }) {
  const { status, ready, separate } = vocals
  if (!status?.has_audio) return null
  const note = vocalsNote(status)
  if (ready && !note?.busy) return <SegmentedControl label="Waveform layers" value={layers} onChange={onLayers} className="!text-[10px]" options={LAYERS} />
  return <span className="flex min-w-0 items-center gap-1.5 text-[10px]">
    {note?.busy
      ? <span className="muted flex items-center gap-1 truncate" title="The voices are separated from the music and effects on the audio GPU"><Loader2 size={11} className="animate-spin" aria-hidden />{note.text}</span>
      : <button type="button" className="btn btn-quiet !px-2 !py-1 !text-[10px]" onClick={() => void separate()}
          title="Separate the voices of the whole episode from the music and effects (Mel-Band RoFormer on the audio GPU, about a minute), then draw both waveforms and mark voice no line covers">
          <Mic size={11} aria-hidden /> {status.state === 'stale' ? 'Separate voices again' : 'Separate voices'}</button>}
    {note && !note.busy && <span className={`truncate ${note.failed ? 'text-[#f08a8a]' : 'muted'}`} title={note.text}>{note.text}</span>}
  </span>
}
