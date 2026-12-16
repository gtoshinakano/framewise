import { CharacterRegistrationDialog } from './CharacterRegistrationDialog'
import { captureFrame, type CapturedFrame } from './CharacterRegistrationFrame'
import { WebSearchSources } from './WebSearchSources'
import ShortcutsPanel from './ShortcutsPanel'
import { EpisodeEventsContext, useEpisodeEvents, type Revisions } from './episodeEvents'
import { LocalModelControl } from './LocalModelControl'
import { VisualEngineControl } from './VisualEngineControl'
import Storage from './Storage'
import AnalysisDialog from './AnalysisDialog'
import { adjacentCut, isNeedKey, nextNeedingAction, useCutFilters } from './cutFilters'
import { useCutNeeds } from './cutNeeds'
import { firstNeed, NEED_ORDER, placeForNeed, staysAt, type NeedKey } from './cutNeedsView'
import { RangeInspector } from './RangeInspector'
import { analysisQueueStates } from './analysisQueueStates'
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { limitPlayback } from './playbackLimit'
import { ArrowLeft, ArrowRight, ChevronRight, Clapperboard, Film, FolderOpen, Layers3, Merge, PanelLeftOpen, Pause, Play, Plus, Redo2, Save, Scissors, Trash2, Undo2, UploadCloud, UserPlus, Video, X } from 'lucide-react'
import { api, jsonBody, mediaUrl, upload, type AudioSelection, type Chunk, type ContextItem, type Cut, type Episode, type EpisodeAudioRange, type EpisodeStatus, type EpisodeSummary, type Job, type Project, type TranscriptSegment, type Waveform } from './api'
import { ArchivedCuts } from './ArchivedCuts'
import { Timeline } from './Timeline'
import { AudioRangeDialog } from './AudioRangeDialog'
import { NameGlossaryDialog } from './NameGlossaryDialog'
import { CharacterMatcherDialog } from './CharacterMatcherDialog'
import { OutfitsDialog } from './OutfitsDialog'
import { AutopilotProfileDialog } from './AutopilotProfileDialog'
import { CutGallery } from './CutGallery'
import TranscriptEditor, { type AudioView } from './TranscriptEditor'
import { SequencePanel } from './SequencePanel'
import SequenceDialog from './SequenceDialog'
import { sequenceApi, type SequenceSummary } from './sequenceApi'
import { ToastProvider, useToast } from './Toasts'
import { usePref } from './layoutPrefs'
import { EditorHeader, type CharacterStep } from './EditorHeader'
import { InspectorRail, type InspectorTab } from './InspectorRail'
import { CutInspector } from './CutInspector'
import { ChunkInspector } from './ChunkInspector'
import { QueueDrawer } from './QueueDrawer'
import { InboxDrawer } from './InboxDrawer'
import { elsewhereText, mineCount, type InboxCounts } from './inboxView'
import type { QueueSummary } from './queueView'
import { EpisodeSettingsDialog } from './EpisodeSettingsDialog'
import { RunMultipleDialog } from './RunMultipleDialog'
import { WaitingForYou } from './WaitingForYou'
import type { CutRange } from './runMultipleView'
import { IconButton } from './EditorUi'
import { useCutEdits } from './useCutEdits'
import { useEditorShortcuts } from './useEditorShortcuts'
import { PlayheadStore, usePlayheadValue } from './playhead'
import { useEvent } from './useEvent'
import { shareEpisode } from './episodeShare'
import { formatTimecode } from './timecode'
import { defaultTab, editorPath, parseEditorRoute, routeFromLocation, type DialogTab, type EditorRoute, type RunSection } from './cutRoute'
import { SpeakerReviewDialog } from './SpeakerReviewDialog'
import { SPEAKER_REVIEW_EVENT } from './speakerQueueView'

function formatTime(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds)) return '—'
  const min = Math.floor(seconds / 60)
  return `${String(Math.floor(min / 60)).padStart(2, '0')}:${String(min % 60).padStart(2, '0')}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
}

const ROUTE_EVENT = 'framewise:route'

function useRoute() {
  const current = () => routeFromLocation(window.location.hash, window.location.pathname)
  const [route, setRoute] = useState(() => {
    const first = current()
    // A pasted path address (/episode/<id>/cut/<id>) becomes the hash address the app keeps in step with the editor.
    if (!window.location.hash && first !== '/') window.history.replaceState(null, '', `/#${first}`)
    return first
  })
  useEffect(() => {
    const sync = () => setRoute(current())
    window.addEventListener('hashchange', sync); window.addEventListener(ROUTE_EVENT, sync)
    return () => { window.removeEventListener('hashchange', sync); window.removeEventListener(ROUTE_EVENT, sync) }
  }, [])
  return route
}

/** Change the address without adding a history entry (the editor keeps it in step with the selected cut). */
function replaceRoute(path: string) { window.history.replaceState(null, '', `#${path}`); window.dispatchEvent(new Event(ROUTE_EVENT)) }

function go(path: string) { window.location.hash = path }

function Brand() {
  return <button onClick={() => go('/')} className="flex items-center gap-3 text-left" aria-label="Go to projects">
    <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#bca7ff] text-[#171224]"><Clapperboard size={20} strokeWidth={2.4} /></span>
    <span className="text-[17px] font-bold tracking-tight text-white">framewise<span className="text-[#bca7ff]">.</span></span>
  </button>
}

function Status({ status, stage }: { status: string; stage?: string }) {
  return <span className="inline-flex items-center gap-2 text-xs text-[#b8bfcb]"><i className={`status-dot status-${status}`} />{stage || status}</span>
}

function ErrorBanner({ message, clear }: { message: string; clear: () => void }) {
  return <div className="mb-5 flex items-start justify-between gap-4 rounded-xl border border-[#63363e] bg-[#2b191f] px-4 py-3 text-sm text-[#ffb6bc]">{message}<button onClick={clear} aria-label="Dismiss"><X size={16} /></button></div>
}

function UploadDialog({ projectId, onClose, onDone }: { projectId?: string; onClose: () => void; onDone: (projectId: string, episodeId: string) => void }) {
  const [file, setFile] = useState<File | null>(null)
  const [projectTitle, setProjectTitle] = useState('')
  const [episodeTitle, setEpisodeTitle] = useState(projectId ? '' : 'Episode 1')
  const [progress, setProgress] = useState<number | null>(null)
  const [creating, setCreating] = useState(false)
  const [error, setError] = useState('')
  async function createBlank() {
    if (!projectTitle.trim()) return
    setCreating(true); setError('')
    try { const project = await api<Project>('/projects', jsonBody({ title: projectTitle })); onClose(); go(`/project/${project.id}`) }
    catch (err) { setError((err as Error).message) } finally { setCreating(false) }
  }
  async function submit(event: React.FormEvent) {
    event.preventDefault()
    if (!file) return
    const body = new FormData()
    body.append('file', file)
    if (projectId) body.append('title', episodeTitle)
    else { body.append('project_title', projectTitle); body.append('episode_title', episodeTitle) }
    setError(''); setProgress(0)
    try {
      if (projectId) {
        const result = await upload<Episode>(`/projects/${projectId}/episodes`, body, setProgress)
        onDone(projectId, result.id)
      } else {
        const result = await upload<{ project: Project; episode: Episode }>('/import', body, setProgress)
        onDone(result.project.id, result.episode.id)
      }
    } catch (err) { setError((err as Error).message); setProgress(null) }
  }
  return <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4" onMouseDown={event => { if (event.target === event.currentTarget && progress === null) onClose() }}>
    <form onSubmit={submit} className="panel w-full max-w-lg p-7 shadow-2xl">
      <div className="flex items-start justify-between"><div><div className="mb-2 text-xs font-semibold uppercase tracking-[.18em] text-[#ac94ed]">New material</div><h2 className="text-2xl font-semibold">{projectId ? 'Add episode' : 'Import a video'}</h2><p className="muted mt-2 text-sm">Your video is stored as the original. A smaller preview and working assets are created automatically.</p></div><button type="button" onClick={onClose} aria-label="Close" className="muted"><X size={20} /></button></div>
      <div className="mt-6 space-y-5">
        {!projectId && <label><span className="label">Project name</span><input className="field" value={projectTitle} onChange={event => setProjectTitle(event.target.value)} maxLength={200} required placeholder="e.g. Pilot reference" /></label>}
        <label><span className="label">Episode name</span><input className="field" value={episodeTitle} onChange={event => setEpisodeTitle(event.target.value)} maxLength={200} required placeholder="e.g. Episode 01" /></label>
        <label className="block cursor-pointer rounded-xl border border-dashed border-[#565072] bg-[#1c1c2a] p-7 text-center hover:border-[#bca7ff]"><UploadCloud className="mx-auto mb-3 text-[#bca7ff]" size={30} /><span className="block text-sm font-medium">{file ? file.name : 'Choose a video file'}</span><span className="muted mt-1 block text-xs">MP4, MOV, MKV, WebM, AVI, M4V · up to 40 GB by default</span><input type="file" accept="video/*,.mkv,.m4v" className="hidden" onChange={event => setFile(event.target.files?.[0] || null)} required /></label>
      </div>
      {progress !== null && <div className="mt-5"><div className="mb-2 flex justify-between text-xs text-[#c2c8d2]"><span>Uploading</span><span>{Math.round(progress * 100)}%</span></div><div className="h-1.5 rounded-full bg-[#353a48]"><div className="h-full rounded-full bg-[#bca7ff]" style={{ width: `${progress * 100}%` }} /></div></div>}
      {error && <p className="mt-4 text-sm text-[#ff9fa7]">{error}</p>}
      <div className="mt-7 flex flex-wrap justify-end gap-2"><button type="button" className="btn btn-quiet" onClick={onClose}>Cancel</button>{!projectId && <button type="button" disabled={!projectTitle.trim() || progress !== null || creating} className="btn btn-quiet" onClick={createBlank}>Create empty project</button>}<button disabled={!file || progress !== null || creating} className="btn btn-primary" type="submit"><UploadCloud size={16} /> Upload video</button></div>
    </form>
  </div>
}

function Home() {
  const [projects, setProjects] = useState<Project[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [uploading, setUploading] = useState(false)
  const refresh = useCallback(async () => { try { setProjects(await api<Project[]>('/projects')); setError('') } catch (err) { setError((err as Error).message) } finally { setLoading(false) } }, [])
  useEffect(() => { refresh() }, [refresh])
  useEpisodeEvents(change => { if (change.queue) refresh() }, null)
  return <div className="min-h-screen"><header className="border-b hairline bg-[#10131a]"><div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4"><Brand /><div className="flex items-center gap-3"><WebSearchSources /><VisualEngineControl /><LocalModelControl /><button onClick={() => go('/storage')} className="btn btn-quiet">Storage &amp; cleanup</button></div></div></header>
    <main className="mx-auto max-w-7xl px-6 py-12"><div className="mb-10 flex flex-wrap items-end justify-between gap-5"><div><p className="mb-3 text-xs font-semibold uppercase tracking-[.18em] text-[#b49cf1]">Workspace</p><h1 className="text-4xl font-semibold tracking-tight text-white">Your projects</h1><p className="muted mt-3 text-sm">Organize reference videos, explore cuts, and build a reusable analysis record.</p></div><button onClick={() => setUploading(true)} className="btn btn-primary"><Plus size={17} /> New project</button></div>
      {error && <ErrorBanner message={error} clear={() => setError('')} />}
      {loading ? <div className="muted py-20 text-center">Loading projects…</div> : projects.length === 0 ? <div className="panel flex flex-col items-center px-6 py-20 text-center"><div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-[#302b45] text-[#c3aeff]"><Film size={30} /></div><h2 className="text-xl font-semibold">Start with a video</h2><p className="muted mt-2 max-w-md text-sm">Import a reference video to create a project and its first episode. Preparation begins as soon as the upload finishes.</p><button onClick={() => setUploading(true)} className="btn btn-primary mt-7"><UploadCloud size={17} /> Import video</button></div> : <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">{projects.map(project => <button key={project.id} onClick={() => go(`/project/${project.id}`)} className="panel group p-6 text-left transition hover:border-[#6d5b9b] hover:bg-[#191d27]"><div className="mb-8 flex items-center justify-between"><div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#27233a] text-[#bca7ff]"><FolderOpen size={21} /></div><ArrowRight size={18} className="muted transition group-hover:translate-x-1 group-hover:text-[#c3aeff]" /></div><h2 className="truncate text-lg font-semibold text-white">{project.title}</h2><p className="muted mt-1 line-clamp-2 h-10 text-sm">{project.synopsis || 'No synopsis yet'}</p><div className="mt-7 flex items-center justify-between border-t hairline pt-4 text-xs text-[#a0a8b5]"><span>{project.episodes.length} {project.episodes.length === 1 ? 'episode' : 'episodes'}</span><span>{new Date(`${project.created_at}Z`).toLocaleDateString()}</span></div></button>)}</div>}
    </main>{uploading && <UploadDialog onClose={() => setUploading(false)} onDone={(_, episodeId) => go(`/episode/${episodeId}`)} />}</div>
}

function ProjectView({ id }: { id: string }) {
  const [project, setProject] = useState<Project | null>(null)
  const [title, setTitle] = useState('')
  const [synopsis, setSynopsis] = useState('')
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const refresh = useCallback(async () => { try { const value = await api<Project>(`/projects/${id}`); setProject(value); setError('') } catch (err) { setError((err as Error).message) } }, [id])
  useEffect(() => { refresh() }, [refresh])
  useEpisodeEvents(change => { if (change.queue) refresh() }, null)
  useEffect(() => { if (project) { setTitle(project.title); setSynopsis(project.synopsis) } }, [project?.id])
  async function save() { setSaving(true); try { const result = await api<Project>(`/projects/${id}`, { method: 'PATCH', body: JSON.stringify({ title, synopsis }) }); setProject({ ...result, episodes: project?.episodes || [] }); setError('') } catch (err) { setError((err as Error).message) } finally { setSaving(false) } }
  async function remove() { if (!project || !window.confirm(`Delete “${project.title}” and all its episodes and media? This cannot be undone.`)) return; try { await api(`/projects/${id}`, { method: 'DELETE' }); go('/') } catch (err) { setError((err as Error).message) } }
  return <div className="min-h-screen"><header className="border-b hairline bg-[#10131a]"><div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4"><Brand /><div className="flex items-center gap-3"><WebSearchSources /><VisualEngineControl /><LocalModelControl /><button onClick={() => go('/')} className="btn btn-quiet"><ArrowLeft size={16} /> All projects</button></div></div></header><main className="mx-auto max-w-7xl px-6 py-10">
    {error && <ErrorBanner message={error} clear={() => setError('')} />}{!project ? <p className="muted">Loading project…</p> : <><div className="mb-10 flex flex-wrap items-end justify-between gap-4"><div><p className="mb-3 text-xs font-semibold uppercase tracking-[.18em] text-[#b49cf1]">Project</p><h1 className="text-3xl font-semibold">{project.title}</h1><p className="muted mt-2 text-sm">{project.episodes.length} episodes · Created {new Date(`${project.created_at}Z`).toLocaleDateString()}</p></div><button onClick={() => setUploading(true)} className="btn btn-primary"><Plus size={17} /> Add episode</button></div>
      <div className="grid gap-7 lg:grid-cols-[1fr_320px]"><section><div className="mb-4 flex items-center justify-between"><h2 className="text-lg font-semibold">Episodes</h2><span className="muted text-xs">Original videos and analysis</span></div><div className="panel overflow-hidden">{project.episodes.length === 0 ? <div className="muted p-12 text-center text-sm">No episodes yet. Add a video to begin.</div> : project.episodes.map((episode, index) => <button key={episode.id} onClick={() => go(`/episode/${episode.id}`)} className="flex w-full items-center gap-4 border-b hairline p-5 text-left transition last:border-b-0 hover:bg-[#1b202b]"><div className="flex h-14 w-20 shrink-0 items-center justify-center rounded-lg bg-[#252b38] text-[#a991e8]"><Video size={25} /></div><div className="min-w-0 flex-1"><div className="mb-1 flex items-center gap-2"><span className="text-xs font-semibold text-[#8d82ad]">{String(index + 1).padStart(2, '0')}</span><strong className="truncate text-sm text-white">{episode.title}</strong></div><div className="flex flex-wrap items-center gap-4"><Status status={episode.status} stage={episode.stage} /><span className="muted text-xs">{formatTime(episode.duration)}</span></div>{episode.error && <p className="mt-2 truncate text-xs text-[#ff9fa7]">{episode.error}</p>}</div><ChevronRight size={18} className="muted" /></button>)}</div></section>
      <aside className="panel h-fit p-6"><div className="mb-5 flex items-center gap-2 text-sm font-semibold"><Layers3 size={17} className="text-[#bca7ff]" /> Project context</div><label className="mb-4 block"><span className="label">Name</span><input className="field" value={title} onChange={event => setTitle(event.target.value)} maxLength={200} /></label><label className="block"><span className="label">Synopsis / context</span><textarea className="field min-h-36 resize-y" value={synopsis} onChange={event => setSynopsis(event.target.value)} placeholder="Describe the story, visual style, or notes that future analysis should know…" /></label><button onClick={save} disabled={saving || !title.trim()} className="btn btn-quiet mt-4 w-full"><Save size={15} /> Save context</button><div className="mt-7 border-t hairline pt-5"><button onClick={remove} className="text-xs text-[#e9919a] hover:underline"><Trash2 size={14} className="mr-1 inline" /> Delete project</button></div></aside></div><ContextLibrary projectId={id} projectTitle={project.title} episodes={project.episodes} /></>}
  </main>{uploading && <UploadDialog projectId={id} onClose={() => setUploading(false)} onDone={(_, episodeId) => go(`/episode/${episodeId}`)} />}</div>
}

type ContextDraft = Pick<ContextItem, 'kind' | 'title' | 'content' | 'episode_id' | 'is_main' | 'unregistered'> & { id?: string }
const contextKinds: { value: ContextItem['kind']; label: string }[] = [
  { value: 'chapter_synopsis', label: 'Chapter synopsis' }, { value: 'chapter_happenings', label: 'Chapter happenings' },
  { value: 'character', label: 'Character' }, { value: 'world', label: 'World' },
  { value: 'scenario', label: 'Scenario' }, { value: 'object', label: 'Object' }, { value: 'general', label: 'General' },
]

function ContextLibrary({ projectId, projectTitle, episodes }: { projectId: string; projectTitle: string; episodes: EpisodeSummary[] }) {
  const [items, setItems] = useState<ContextItem[]>([])
  const [registration, setRegistration] = useState<{ id?: string } | null>(null)
  const [draft, setDraft] = useState<ContextDraft | null>(null)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const load = useCallback(async () => { try { setItems(await api<ContextItem[]>(`/projects/${projectId}/context`)) } catch (err) { setError((err as Error).message) } }, [projectId])
  useEffect(() => { load() }, [load])
  async function save() {
    if (!draft) return
    setSaving(true)
    try {
      const path = draft.id ? `/context/${draft.id}` : `/projects/${projectId}/context`
      const result = await api<ContextItem>(path, { method: draft.id ? 'PUT' : 'POST', body: JSON.stringify({ ...draft, is_main: draft.kind === 'character' && !!draft.is_main }) })
      setDraft(result); setError(''); await load()
    } catch (err) { setError((err as Error).message) } finally { setSaving(false) }
  }
  async function remove() {
    const warning = draft?.unregistered ? ' Every box and line that uses this card loses it and is asked about again.' : ''
    if (!draft?.id || !window.confirm(`Delete context item “${draft.title}”?${warning}`)) return
    try { await api(`/context/${draft.id}`, { method: 'DELETE' }); setDraft(null); await load() } catch (err) { setError((err as Error).message) }
  }
  return <section className="mt-8"><div className="mb-4 flex flex-wrap items-center justify-between gap-3"><div><h2 className="text-lg font-semibold">Context library</h2><p className="muted mt-1 text-xs">Reusable story, character, and world details for later analysis.</p></div><div className="flex gap-2"><button onClick={() => setRegistration({})} className="btn btn-quiet"><UserPlus size={15} /> Add character</button><button onClick={() => setDraft({ kind: 'general', title: '', content: '', episode_id: null })} className="btn btn-quiet"><Plus size={15} /> Add context</button></div></div>
    {error && <ErrorBanner message={error} clear={() => setError('')} />}
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_420px]"><div className="panel min-h-52 overflow-hidden">{items.length ? items.map(item => <button key={item.id} onClick={() => { if (item.kind === 'character' && !item.unregistered) { setDraft(null); setRegistration({ id: item.id }) } else setDraft(item) }} className={`flex w-full items-center justify-between gap-4 border-b hairline px-5 py-4 text-left last:border-b-0 hover:bg-[#202531] ${draft?.id === item.id ? 'bg-[#27223a]' : ''}`}><div className="min-w-0"><div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[#a993e1]">{contextKinds.find(kind => kind.value === item.kind)?.label}{item.kind === 'character' && item.is_main ? ' · Main' : ''}{item.unregistered ? ' · Unregistered' : ''}{item.episode_id ? ` · ${episodes.find(episode => episode.id === item.episode_id)?.title || 'Episode'}` : ' · Project'}</div><strong className="block truncate text-sm">{item.title}</strong><p className="muted mt-1 truncate text-xs">{item.content || 'No details yet'}</p></div><ChevronRight size={16} className="muted shrink-0" /></button>) : <div className="muted flex h-full min-h-52 items-center justify-center px-6 text-center text-sm">Add a character, world, scenario, or chapter note.</div>}</div>
      <div className="panel p-5">{draft?.unregistered ? <div className="space-y-4"><div className="flex items-center justify-between"><h3 className="text-sm font-semibold">{draft.title}</h3><button onClick={() => setDraft(null)} className="muted" aria-label="Close context editor"><X size={17} /></button></div><p className="muted text-sm">An Unregistered card: a minor person who speaks or is boxed but has no character record. Pick the same number for one person's boxes and lines; analysis uses it as their name. It has no details, references or voice samples, and recognition never learns from it. Create a character instead when the person matters.</p><button onClick={remove} className="text-xs text-[#e9919a]"><Trash2 size={14} className="mr-1 inline" /> Delete</button></div> : draft ? <div className="space-y-4"><div className="flex items-center justify-between"><h3 className="text-sm font-semibold">{draft.id ? 'Edit context' : 'New context'}</h3><button onClick={() => setDraft(null)} className="muted" aria-label="Close context editor"><X size={17} /></button></div><div className="grid gap-3 sm:grid-cols-2"><label><span className="label">Type</span><select className="field" value={draft.kind} onChange={event => setDraft({ ...draft, kind: event.target.value as ContextItem['kind'] })}>{contextKinds.filter(kind => kind.value !== 'character').map(kind => <option key={kind.value} value={kind.value}>{kind.label}</option>)}</select></label><label><span className="label">Scope</span><select className="field" value={draft.episode_id || ''} onChange={event => setDraft({ ...draft, episode_id: event.target.value || null })}><option value="">Entire project</option>{episodes.map(episode => <option key={episode.id} value={episode.id}>{episode.title}</option>)}</select></label></div><label className="block"><span className="label">Title</span><input className="field" maxLength={200} value={draft.title} onChange={event => setDraft({ ...draft, title: event.target.value })} placeholder="e.g. Main character, Chapter 2" /></label>{draft.kind === 'character' && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={!!draft.is_main} onChange={event => setDraft({ ...draft, is_main: event.target.checked ? 1 : 0 })} /> Main character</label>}<label className="block"><span className="label">Details</span><textarea className="field min-h-36 resize-y" value={draft.content} onChange={event => setDraft({ ...draft, content: event.target.value })} placeholder="Write details that future analysis should use…" /></label><div className="flex items-center justify-between gap-3"><button onClick={remove} disabled={!draft.id} className="text-xs text-[#e9919a] disabled:opacity-30"><Trash2 size={14} className="mr-1 inline" /> Delete</button><button onClick={save} disabled={saving || !draft.title.trim()} className="btn btn-primary"><Save size={15} /> Save context</button></div></div> : <div className="muted flex min-h-52 items-center justify-center text-center text-sm">Select an item to edit, or add new context.</div>}</div></div>
    {registration && <CharacterRegistrationDialog projectId={projectId} projectTitle={projectTitle} episodes={episodes} characterId={registration.id}
      onClose={() => setRegistration(null)} onSaved={() => void load()} onDeleted={() => { setRegistration(null); void load() }} />}
  </section>
}

/** The playhead time over the video. It follows the playhead itself, so the editor does not render with every video frame. */
function PlayheadClock({ playhead, duration }: { playhead: PlayheadStore; duration: number }) {
  const time = usePlayheadValue(playhead, value => value)
  return <span className="font-mono tabular-nums text-[#e8dfff]">{formatTimecode(time)} <span className="text-[#5d6675]">/</span> <span className="text-[#9ca5b3]">{formatTimecode(duration)}</span></span>
}

const NO_JOBS: Job[] = []
const NO_RANGE: ReadonlySet<string> = new Set()
const DEFAULT_CUTS_WIDTH = 260
const MIN_TIMELINE = 160
// What an editor reload fetches: the episode (with its sequences and waveform) and the transcript, which can run to megabytes.
type EditorParts = { episode: boolean; transcript: boolean }
const EVERYTHING: EditorParts = { episode: true, transcript: true }
function Editor({ id, route }: { id: string; route: EditorRoute }) {
  const toast = useToast()
  const [episode, setEpisode] = useState<Episode | null>(null)
  const [project, setProject] = useState<Project | null>(null)
  const [waveform, setWaveform] = useState<Waveform | null>(null)
  const [transcript, setTranscript] = useState<TranscriptSegment[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null)
  const [selectedTranscriptId, setSelectedTranscriptId] = useState<string | null>(null)
  const [audioSelection, setAudioSelection] = useState<AudioSelection | null>(null)
  // The playhead is not state: a playing video would re-render the whole editor with every update (see playhead.ts).
  const playhead = useMemo(() => new PlayheadStore(), [id])
  const [playing, setPlaying] = useState(false)
  const [cutDetection, setCutDetection] = useState<{ cutId: string; jobId: string } | null>(null)
  const [loadError, setLoadError] = useState('')
  const [analysisOpen, setAnalysisOpen] = useState(false)
  const closeAnalysis = useCallback(() => setAnalysisOpen(false), [])
  // The speaker review (SpeakerReviewDialog.tsx): where it started and the line it shows now, for the address.
  const [speakerReview, setSpeakerReview] = useState<{ start: string | null; time: number; key: number } | null>(null)
  const [speakerLine, setSpeakerLine] = useState<string | null>(null)
  const closeSpeakerReview = useCallback(() => setSpeakerReview(null), [])
  // Where the Analysis dialog is (tab and, on Run, the section). The dialog reads it when it opens and reports changes.
  const [dialogPlace, setDialogPlace] = useState<{ tab: DialogTab; section: RunSection }>({ tab: route.tab, section: route.section })
  const [dialogKey, setDialogKey] = useState(0)
  const reportPlace = useCallback((tab: DialogTab, section: RunSection) => setDialogPlace(previous => previous.tab === tab && previous.section === section ? previous : { tab, section }), [])
  const [routeApplied, setRouteApplied] = useState(false)
  const [activeTab, setActiveTab] = useState<InspectorTab>('cut')
  const [audioView, setAudioView] = useState<AudioView>('lines')
  const [sequences, setSequences] = useState<SequenceSummary[]>([])
  const [sequenceOpen, setSequenceOpen] = useState<string | null>(null)
  // The other end of a Shift+click range on the timeline; the selected cut is the anchor.
  const [rangeToId, setRangeToId] = useState<string | null>(null)
  const [sequenceDraft, setSequenceDraft] = useState<{ from: number; to: number; key: number } | null>(null)
  const closeSequence = useCallback(() => setSequenceOpen(null), [])
  const refreshSequences = useCallback(() => { void sequenceApi.list(id).then(setSequences).catch(() => {}) }, [id])
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [registration, setRegistration] = useState<CapturedFrame | 'edit' | null>(null)
  const [capturing, setCapturing] = useState(false)
  const [glossaryOpen, setGlossaryOpen] = useState(false)
  const [matcherOpen, setMatcherOpen] = useState(false)
  const [outfitsOpen, setOutfitsOpen] = useState(false)
  const [autopilotOpen, setAutopilotOpen] = useState(false)
  const [audioRange, setAudioRange] = useState<(Pick<EpisodeAudioRange, 'start_time' | 'end_time' | 'kind'> & { id?: string }) | null>(null)
  const [runMultiple, setRunMultiple] = useState<false | { stage?: 'prepare' }>(false)
  const closeRunMultiple = useCallback(() => setRunMultiple(false), [])
  // Run Multiple's "Waiting for you" list, floating over the editor (WaitingForYou.tsx); stays open between visits.
  const [waitingOpen, setWaitingOpen] = usePref<boolean | { episodeId: string; range: CutRange }>('editor.waitingForYou', false)
  const heldRange = typeof waitingOpen === 'object' && waitingOpen.episodeId === id ? waitingOpen.range : undefined
  const closeSettings = useCallback(() => setSettingsOpen(false), [])
  // The queue drawer, opened at the top or at Needs attention.
  const [queueOpen, setQueueOpen] = useState<false | 'top' | 'attention'>(false)
  const closeQueue = useCallback(() => setQueueOpen(false), [])
  const [queueSummary, setQueueSummary] = useState<QueueSummary | null>(null)
  const [inboxOpen, setInboxOpen] = useState(false)
  const [inboxCounts, setInboxCounts] = useState<InboxCounts | null>(null)
  const loadInboxCounts = useCallback(() => { api<InboxCounts>('/autopilot/inbox-counts').then(setInboxCounts).catch(() => undefined) }, [])
  useEffect(() => { loadInboxCounts(); const timer = setInterval(loadInboxCounts, 60000); return () => clearInterval(timer) }, [loadInboxCounts])
  useEpisodeEvents(change => { if (change.data || change.jobs) loadInboxCounts() }, id)
  const [filtersOpen, setFiltersOpen] = useState(false)
  const [cutsCollapsed, setCutsCollapsed] = usePref('editor.cutsCollapsed', false)
  const [timelineHeight, setTimelineHeight] = usePref<number | null>('editor.timelineHeight', null)
  const video = useRef<HTMLVideoElement>(null)
  const playbackEnd = useRef<number | null>(null)
  const latestEpisode = useRef<Episode | null>(null)
  const waveformVersion = useRef<string | null>(null)
  // A reload keeps the identity of everything that did not change, so memoized children skip their render.
  const showEpisode = useCallback((value: Episode) => {
    const shared = shareEpisode(latestEpisode.current, value)
    latestEpisode.current = shared
    setEpisode(shared)
  }, [])
  const loadParts = useCallback(async (parts: EditorParts) => {
    try {
      const [value, segments, list] = await Promise.all([
        parts.episode ? api<Episode>(`/episodes/${id}`) : null,
        parts.transcript ? api<TranscriptSegment[]>(`/episodes/${id}/transcript`) : null,
        parts.episode ? sequenceApi.list(id) : null,
      ])
      if (segments) setTranscript(segments)
      if (list) setSequences(list)
      if (value) {
        showEpisode(value)
        const preparedBy = value.jobs.find(job => job.pipeline === 'prepare' && job.status === 'done')?.id || 'initial'
        const preparing = value.jobs.some(job => job.pipeline === 'prepare' && (job.status === 'queued' || job.status === 'running'))
        const waveformKey = `${id}:${preparedBy}`
        if (!preparing && waveformVersion.current !== waveformKey) {
          const nextWaveform = await api<Waveform>(`/episodes/${id}/waveform`)
          const latest = latestEpisode.current
          const latestPrepare = latest?.jobs.find(job => job.pipeline === 'prepare' && job.status === 'done')?.id || 'initial'
          const prepareRunning = latest?.jobs.some(job => job.pipeline === 'prepare' && (job.status === 'queued' || job.status === 'running'))
          if (latest?.id === id && !prepareRunning && latestPrepare === preparedBy) {
            setWaveform(nextWaveform)
            waveformVersion.current = waveformKey
          }
        }
      }
      setLoadError('')
    } catch (err) { setLoadError((err as Error).message) }
  }, [id, showEpisode])
  // While analysis runs, events arrive faster than an episode loads. One load runs at a time and every request made
  // meanwhile joins a single follow-up load, so a caller that awaits still sees data newer than its own change.
  const loading = useRef<{ running: Promise<void>; next: { loader: typeof loadParts; parts: EditorParts; done: Promise<void> } | null }>({ running: Promise.resolve(), next: null })
  const load = useCallback((parts: EditorParts) => {
    const queue = loading.current
    // A load queued for another episode is not joined: it would never fetch this one.
    if (queue.next?.loader === loadParts) {
      queue.next.parts = { episode: queue.next.parts.episode || parts.episode, transcript: queue.next.parts.transcript || parts.transcript }
      return queue.next.done
    }
    const next = { loader: loadParts, parts: { ...parts }, done: Promise.resolve() }
    next.done = queue.running.then(() => {
      if (queue.next === next) queue.next = null
      queue.running = loadParts(next.parts)
      return queue.running
    })
    queue.next = next
    return next.done
  }, [loadParts])
  const refresh = useCallback(() => load(EVERYTHING), [load])
  // The speaker review shows its own saves at once; only the transcript (not the episode) needs reading again.
  const reloadTranscript = useCallback(() => { void load({ episode: false, transcript: true }) }, [load])
  // The event counters read before the editor's first load: the event stream's first message is compared with them, so
  // opening an episode does not load everything a second time when nothing changed in between.
  const baseline = useRef<{ id: string; revision: Revisions } | null>(null)
  const refreshQueue = useCallback(async () => {
    try {
      const status = await api<EpisodeStatus>(`/episodes/${id}/status`)
      if (baseline.current?.id !== id && status.revision) baseline.current = { id, revision: status.revision }
      setQueueSummary(status.queue)
      setEpisode(current => current?.id === id && (current.status !== status.status || current.stage !== status.stage) ? { ...current, status: status.status, stage: status.stage } : current)
    }
    catch (err) { setLoadError((err as Error).message) }
  }, [id])
  // The status (with the counters) is read first, so anything that changes after it is news to the first event.
  useEffect(() => { void refreshQueue().finally(() => { void refresh() }) }, [refresh, refreshQueue])
  useEpisodeEvents((change, revisions) => {
    const base = change.initial && revisions && baseline.current?.id === id ? baseline.current.revision : null
    const moved = (field: 'jobs' | 'data' | 'stale' | 'queue') => base ? revisions![field] !== base[field] : change[field]
    const transcript = base ? (revisions!.transcript === undefined ? moved('data') : revisions!.transcript !== base.transcript) : change.transcript
    if (moved('jobs') || moved('queue')) void refreshQueue()
    if (moved('data') || moved('stale')) void load({ episode: true, transcript })
  }, id)
  // Cut Assistance edits the transcript outside this editor; reload it as soon as a proposal is applied.
  useEffect(() => { const reload = () => { void load({ episode: false, transcript: true }) }; window.addEventListener('framewise:transcript-changed', reload); return () => window.removeEventListener('framewise:transcript-changed', reload) }, [load])
  useEffect(() => { if (episode) api<Project>(`/projects/${episode.project_id}`).then(setProject).catch(() => {}) }, [episode?.project_id])
  useEffect(() => { setSelectedId(null); setSelectedChunkId(null); setSelectedTranscriptId(null); setAudioSelection(null); setWaveform(null); setTranscript([]); setSequences([]); setSequenceOpen(null); setRangeToId(null); setSequenceDraft(null); playhead.set(0); playbackEnd.current = null }, [id, playhead])
  const selected = [...(episode?.cuts || []), ...(episode?.archived_cuts || [])].find(cut => cut.id === selectedId)
  const selectedChunk = episode?.chunks.find(chunk => chunk.id === selectedChunkId)
  const cutDetectionJob = cutDetection?.cutId === selectedId ? episode?.jobs.find(job => job.id === cutDetection.jobId) : undefined
  const duration = episode?.duration || 0
  const cutFilters = useCutFilters()
  const needs = useCutNeeds(episode ? id : null)
  // What "the next human action" means in the analysis dialog: the active Needs-you filters, else every kind of need.
  const focusKeys = useMemo(() => { const keys = [...cutFilters.active].filter(isNeedKey); return new Set<NeedKey>(keys.length ? keys : NEED_ORDER) }, [cutFilters.active])
  const range = useMemo(() => {
    if (!episode || !rangeToId || !selectedId || rangeToId === selectedId) return null
    const from = episode.cuts.findIndex(cut => cut.id === selectedId), to = episode.cuts.findIndex(cut => cut.id === rangeToId)
    if (from < 0 || to < 0) return null
    const low = Math.min(from, to), high = Math.max(from, to)
    return { from: low, to: high, ids: new Set(episode.cuts.slice(low, high + 1).map(cut => cut.id)) as ReadonlySet<string> }
  }, [episode?.cuts, rangeToId, selectedId])
  // Handlers that memoized children receive keep one identity (useEvent) and still see the current state.
  const seek = useEvent((value: number) => { const target = Math.max(0, Math.min(duration, value)); playbackEnd.current = null; if (video.current) video.current.currentTime = target; playhead.seek(target) })
  // A cut that waits for the person opens where that is settled (the dialog then points at it).
  const openAnalysis = useEvent((cut: Cut) => {
    if (!analysisOpen) {
      const need = firstNeed(needs.get(cut.id), focusKeys)
      const place = need && placeForNeed(need.key)
      setDialogPlace(place ? { tab: place.tab, section: place.section ?? 'characters' } : { tab: defaultTab(cut), section: 'characters' })
    }
    setAnalysisOpen(true)
  })
  const openCutAnalysis = useEvent((cut: Cut) => { selectCut(cut, true); setActiveTab('cut'); openAnalysis(cut) })
  // The floating Waiting-for-you list opens a cut where its hold is settled. An open dialog is opened again (like a link that
  // names another place) when it is elsewhere or when arriving would move it to another of the cut's needs.
  const openCutAt = useEvent((cutId: string, tab: DialogTab, section?: RunSection) => {
    const cut = episode?.cuts.find(item => item.id === cutId)
    if (!cut) { toast({ tone: 'error', message: 'That cut no longer exists.' }); return }
    const place = { tab, section: section ?? dialogPlace.section }
    if (analysisOpen && !staysAt(needs.get(cut.id), focusKeys, place, dialogPlace)) setDialogKey(key => key + 1)
    setDialogPlace(place)
    selectCut(cut, true); setActiveTab('cut')
    setAnalysisOpen(true)
  })
  const selectCut = useEvent((cut: Cut, keepAnalysisOpen = false) => { setRangeToId(null); if (!keepAnalysisOpen) setAnalysisOpen(false); video.current?.pause(); setSelectedId(cut.id); setActiveTab(current => current === 'sequences' ? current : 'cut'); seek(cut.first_frame_time) })
  const navigateCut = useEvent((cut: Cut) => selectCut(cut, true))
  const extendSelection = useEvent((cut: Cut) => {
    if (!selectedId || !episode?.cuts.some(item => item.id === selectedId)) { selectCut(cut); return }
    setRangeToId(cut.id === selectedId ? null : cut.id); setActiveTab('cut')
  })
  const createSequenceFromRange = useEvent((from: number, to: number) => { setSequenceDraft(current => ({ from, to, key: (current?.key ?? 0) + 1 })); setActiveTab('sequences') })
  const collapseCuts = useEvent(() => setCutsCollapsed(true))
  // The address and the editor follow each other. A link (route) wins when it changes: it selects its cut and opens the dialog
  // where it says. Afterwards every cut and dialog change rewrites the address, so the address bar always holds a shareable link.
  useEffect(() => {
    if (!episode) return
    const cut = route.cutId ? [...episode.cuts, ...episode.archived_cuts].find(item => item.id === route.cutId) : undefined
    if (route.cutId && !cut) {
      if (!routeApplied) toast({ tone: 'error', message: 'The cut in that link no longer exists.' })
      setRouteApplied(true)
      return
    }
    if (cut) {
      if (cut.id !== selectedId) selectCut(cut, true)
      if (!route.analysis) { if (analysisOpen) setAnalysisOpen(false) }
      else if (!analysisOpen) { setDialogPlace({ tab: route.tab, section: route.section }); setAnalysisOpen(true) }
      else if (dialogPlace.tab !== route.tab || dialogPlace.section !== route.section) { setDialogPlace({ tab: route.tab, section: route.section }); setDialogKey(key => key + 1) }
    }
    setRouteApplied(true)
  }, [!!episode, route.cutId, route.analysis, route.tab, route.section])
  useEffect(() => {
    if (!episode || !routeApplied) return
    const path = editorPath({ episodeId: id, cutId: selectedId, analysis: analysisOpen && !!selectedId, tab: dialogPlace.tab, section: dialogPlace.section, speakers: speakerReview ? { lineId: speakerLine } : null })
    if (path !== editorPath(route)) replaceRoute(path)
  }, [!!episode, routeApplied, selectedId, analysisOpen, dialogPlace, speakerReview, speakerLine])
  // The speaker review opens from the Audio tab and the cut dialog's line list (speakerQueueView.requestSpeakerReview) or a link.
  const openSpeakerReview = useEvent((lineId: string | null) => {
    setAnalysisOpen(false); video.current?.pause()
    setSpeakerLine(lineId)
    setSpeakerReview(current => ({ start: lineId, time: playhead.time, key: (current?.key ?? 0) + 1 }))
  })
  useEffect(() => {
    const open = (event: Event) => openSpeakerReview((event as CustomEvent<{ lineId: string | null }>).detail?.lineId ?? null)
    window.addEventListener(SPEAKER_REVIEW_EVENT, open)
    return () => window.removeEventListener(SPEAKER_REVIEW_EVENT, open)
  }, [openSpeakerReview])
  useEffect(() => {
    if (!episode) return
    if (route.speakers && !speakerReview) openSpeakerReview(route.speakers.lineId)
    else if (!route.speakers && speakerReview && routeApplied) setSpeakerReview(null)
  }, [!!episode, !!route.speakers])
  const reviewCut = useEvent((cut: Cut) => { setSpeakerReview(null); openCutAnalysis(cut) })
  const selectChunk = useEvent((chunk: Chunk) => { setSelectedChunkId(chunk.id); setActiveTab('chunk'); seek(chunk.start_time) })
  const selectTranscript = useEvent((segment: TranscriptSegment) => { setSelectedTranscriptId(segment.id); setActiveTab('audio'); setAudioView('lines'); seek(segment.start_time) })
  const selectAudio = useEvent((range: AudioSelection | null) => { setAudioSelection(range); if (range) { setActiveTab('audio'); setAudioView('tools') } })
  const playRange = useEvent((start: number, end: number) => { const player = video.current; if (!player) return; player.currentTime = start; playbackEnd.current = end; void player.play().catch(err => toast({ message: (err as Error).message, tone: 'error' })) })
  const editAudioRange = useEvent((range?: EpisodeAudioRange) => {
    const from = audioSelection?.start ?? Math.max(0, Math.min(playhead.time, duration - 0.1))
    setAudioRange(range || { start_time: from, end_time: audioSelection?.end ?? Math.min(duration, from + 10), kind: 'manual' })
  })
  function togglePlay() { const player = video.current; if (!player) return; if (player.paused) void player.play().catch(() => {}); else player.pause() }
  // Playing a range (a cut, a line) pauses on the last frame before its end, frame by frame.
  useEffect(() => {
    const player = video.current
    if (!player) return
    const limiter = limitPlayback(player, () => playbackEnd.current, { onStop: () => { playbackEnd.current = null } })
    return () => limiter.dispose()
  }, [episode?.proxy_ready])
  const fail = (err: unknown) => toast({ message: (err as Error).message, tone: 'error' })
  const [mediaRequest, setMediaRequest] = useState(false)
  async function run(pipeline: 'prepare' | 'hardcuts') {
    if (mediaRequest) return
    if (pipeline === 'hardcuts' && episode?.cuts.length && !window.confirm('Detect the hard cuts of the whole video again? Notes and results stay on cuts whose boundary is found again; the others are archived. Earlier cut edits can no longer be undone.')) return
    setMediaRequest(true)
    try { await api(`/episodes/${id}/run`, jsonBody({ pipeline })); await refresh(); toast({ message: pipeline === 'prepare' ? 'Rebuilding the preview and waveform.' : 'Detecting hard cuts.' }) } catch (err) { fail(err) }
    finally { setMediaRequest(false) }
  }
  const [bulkDetectionWorking, setBulkDetectionWorking] = useState(false)
  async function queueCharacterStep(path: CharacterStep) {
    if (bulkDetectionWorking) return
    const rerun = path === 'character-detection-rerun'
    if (rerun && !window.confirm('Redo the automatic character labels in every cut? Your manual labels and the boxes you drew stay exactly as they are.')) return
    setBulkDetectionWorking(true)
    try {
      const result = await api<{ queued: number }>(`/episodes/${id}/${path}`, { method: 'POST' })
      await refresh()
      const boxes = path === 'character-boxes'
      const label = boxes ? 'box detection' : path === 'character-detection-all' ? 'character detection' : 'character recognition'
      const cuts = `${result.queued} ${result.queued === 1 ? 'cut' : 'cuts'}`
      toast(result.queued ? { tone: 'success', message: rerun ? `Queued recognition again for ${cuts}; your manual labels are kept.` : `Queued ${label} for ${cuts}.` }
        : { message: boxes ? 'No cuts need box detection.' : rerun ? 'Every box already has your label.' : 'No cuts with boxes need recognition. Run “Find character boxes” first.' })
    } catch (err) { fail(err) } finally { setBulkDetectionWorking(false) }
  }
  async function detectWithin(threshold: number) { if (!selected) return; try { const result = await api<{ job_id: string }>(`/cuts/${selected.id}/detect-hardcuts`, jsonBody({ scene_threshold: threshold })); setCutDetection({ cutId: selected.id, jobId: result.job_id }); await refresh() } catch (err) { fail(err) } }
  async function toggleAnalysis() { if (!selected) return; try { await api<Cut>(`/cuts/${selected.id}/analysis-enabled`, { method: 'PUT', body: JSON.stringify({ analysis_enabled: !selected.analysis_enabled }) }); await refresh() } catch (err) { fail(err) } }
  // A save shows its answer at once; the change event reloads the rest of the episode in the background.
  const patchEpisode = (patch: (current: Episode) => Episode) => setEpisode(current => { const next = current?.id === id ? patch(current) : current; latestEpisode.current = next; return next })
  async function saveNotes(notes: Pick<Cut, 'title' | 'description' | 'notes'>) { if (!selected) return; try { const saved = await api<Cut>(`/cuts/${selected.id}`, { method: 'PUT', body: JSON.stringify({ ...notes, results: selected.results }) }); const merge = (cut: Cut) => cut.id === saved.id ? { ...cut, ...saved } : cut; patchEpisode(current => ({ ...current, cuts: current.cuts.map(merge), archived_cuts: current.archived_cuts.map(merge) })); toast({ tone: 'success', message: `Saved the notes of cut ${selected.cut_index + 1}.` }) } catch (err) { fail(err) } }
  async function saveChunk(chunk: Chunk) { try { const saved = await api<Chunk>(`/chunks/${chunk.id}`, { method: 'PUT', body: JSON.stringify({ title: chunk.title, notes: chunk.notes }) }); patchEpisode(current => ({ ...current, chunks: current.chunks.map(item => item.id === saved.id ? saved : item) })); toast({ tone: 'success', message: `Saved chunk ${chunk.chunk_index + 1}.` }) } catch (err) { fail(err) } }
  async function saveSettings(settings: Episode['settings']) { try { await api(`/episodes/${id}/settings`, { method: 'PUT', body: JSON.stringify(settings) }); await refresh(); toast({ tone: 'success', message: 'Settings saved. Run Prepare or redetect cuts to apply them.' }); return true } catch (err) { fail(err); return false } }
  async function remove() { if (!episode || !window.confirm(`Delete “${episode.title}” and all its media? This cannot be undone.`)) return; try { await api(`/episodes/${id}`, { method: 'DELETE' }); go(`/project/${episode.project_id}`) } catch (err) { fail(err) } }
  // After a cut edit the playhead stays where it is, so several splits in a row need no scrubbing back.
  const cutEdits = useCutEdits({ episodeId: id, toast, onEpisode: showEpisode, onSelect: cutId => { setSelectedId(cutId); setActiveTab(current => current === 'sequences' ? current : 'cut') } })
  const jobs = episode?.jobs ?? NO_JOBS
  const active = (job: Job) => job.status === 'running' || job.status === 'queued'
  const busy = jobs.some(active)
  const cutQueueStates = useMemo(() => analysisQueueStates(jobs), [jobs])
  const jobsKey = useMemo(() => jobs.map(job => `${job.id}-${job.status}-${job.stage}`).join('|'), [jobs])
  const analysisBusy = jobs.some(job => (['prepare', 'hardcuts', 'character_detect'].includes(job.pipeline) || job.workflow === 'boundary_frame') && active(job))
  const hardcutsQueued = jobs.some(job => job.pipeline === 'hardcuts' && active(job))
  const characterBlock = bulkDetectionWorking ? 'Queuing…' : !episode?.cuts.length && !hardcutsQueued ? 'Detect hard cuts first.' : ''
  // Frames are cut from the preview made by Prepare (or the original before it), so only a new Prepare changes them;
  // each cut's own edges and frame times are added by cutFrameUrl.
  const frameVersion = jobs.find(job => job.pipeline === 'prepare' && job.status === 'done')?.id || 'original'
  const history = episode?.cut_history
  const activeSelected = selected?.active ? selected : undefined
  const historyReason = cutEdits.working ? 'Saving cut edit…' : ''
  const editReason = !activeSelected ? 'Select a cut first' : historyReason
  // Split works on the cut under the playhead, like a video editor, so several splits in a row need no reselecting.
  const splitTargetId = usePlayheadValue(playhead, time => episode?.cuts.find(cut => time >= cut.start_time + 0.1 && time <= cut.end_time - 0.1)?.id ?? null)
  const splitTarget = splitTargetId ? episode?.cuts.find(cut => cut.id === splitTargetId) : undefined
  const splitReason = historyReason || (!episode?.cuts.length ? 'Detect hard cuts first' : !splitTarget ? 'Move the playhead inside a cut, at least 0.1 s from its edges' : '')
  const mergeReason = editReason || (activeSelected && activeSelected.cut_index === (episode?.cuts.length || 0) - 1 ? 'This is the last cut' : '')
  const deleteReason = editReason || ((episode?.cuts.length || 0) < 2 ? 'The only cut cannot be deleted' : '')
  const split = () => { if (splitTarget && !splitReason) void cutEdits.edit('split', splitTarget.id, { time: playhead.time }) }
  const undo = () => { if (history?.undo && !historyReason) void cutEdits.undo() }
  const redo = () => { if (history?.redo && !historyReason) void cutEdits.redo() }
  const step = (direction: 1 | -1) => { if (!activeSelected || !episode) return; const target = episode.cuts[activeSelected.cut_index + direction]; if (target) selectCut(target) }
  async function registerCharacter() {
    if (!video.current || capturing) return
    setCapturing(true)
    try { setRegistration(await captureFrame(video.current)) }
    catch (reason) { fail(reason) }
    finally { setCapturing(false) }
  }
  useEditorShortcuts(!!episode && !registration && !capturing && !analysisOpen && !speakerReview && !sequenceOpen && !settingsOpen && !glossaryOpen && !outfitsOpen && !matcherOpen && !autopilotOpen && !inboxOpen && !audioRange && !runMultiple && !queueOpen, {
    playPause: togglePlay, split, undo, redo, previous: () => step(-1), next: () => step(1),
    nextNeeding: () => { if (!episode) return; const next = nextNeedingAction(episode.cuts, selectedId, cutFilters.active, needs); if (next) selectCut(next) },
    clearSelection: range ? () => setRangeToId(null) : undefined,
    filters: () => setFiltersOpen(true),
  })
  const editTools = <>
    <IconButton icon={UserPlus} size="sm" text="Register character" label="Register character at playhead" disabled={!episode?.proxy_ready || capturing} onClick={() => void registerCharacter()} />
    <IconButton icon={Undo2} size="sm" label={history?.undo ? `Undo: ${history.undo.label}` : 'Nothing to undo'} shortcut="Ctrl+Z" title={historyReason || (history?.undo ? `Undo: ${history.undo.label} (Ctrl+Z)` : 'Nothing to undo')} disabled={!history?.undo || !!historyReason} onClick={undo} />
    <IconButton icon={Redo2} size="sm" label={history?.redo ? `Redo: ${history.redo.label}` : 'Nothing to redo'} shortcut="Ctrl+Shift+Z" title={historyReason || (history?.redo ? `Redo: ${history.redo.label} (Ctrl+Shift+Z)` : 'Nothing to redo')} disabled={!history?.redo || !!historyReason} onClick={redo} />
    <span className="mx-1 h-5 w-px bg-[#2c323d]" aria-hidden />
    <IconButton icon={Scissors} size="sm" text="Split" label="Split the cut under the playhead" title={splitReason || `Split cut ${(splitTarget?.cut_index ?? 0) + 1} at the playhead (S). Undo with Ctrl+Z.`} disabled={!!splitReason} onClick={split} />
    <IconButton icon={Merge} size="sm" text="Merge" label="Merge the selected cut with the next one" title={mergeReason || 'Merge the selected cut with the next one. Undo with Ctrl+Z.'} disabled={!!mergeReason} onClick={() => activeSelected && void cutEdits.edit('merge-next', activeSelected.id)} />
    <IconButton icon={Trash2} size="sm" tone="danger" label="Delete the selected cut" title={deleteReason || 'Delete the selected cut; its time joins a neighbour and its notes are archived. Undo with Ctrl+Z.'} disabled={!!deleteReason} onClick={() => activeSelected && void cutEdits.edit('delete', activeSelected.id)} />
  </>
  const resize = useRef<{ pointerId: number; y: number; height: number } | null>(null)
  const timelineBox = useRef<HTMLDivElement>(null)
  const clampHeight = (value: number) => Math.round(Math.max(MIN_TIMELINE, Math.min(window.innerHeight * 0.6, value)))
  const workspaceStyle = { '--cuts-w': cutsCollapsed ? '0px' : `${DEFAULT_CUTS_WIDTH}px`, ...(timelineHeight ? { '--timeline-h': `${timelineHeight}px` } : {}) } as CSSProperties
  const audioBusy = jobs.some(job => ['transcribe', 'voice_sample', 'subtitles', 'subtitle_locate', 'speaker_attribution'].includes(job.pipeline) && active(job))
  return <EpisodeEventsContext.Provider value={id}><ShortcutsPanel /><div className="editor-shell bg-[#0d1016]">
    <EditorHeader projectId={episode?.project_id} projectTitle={project?.title} episodeTitle={episode?.title} status={episode?.status || 'queued'} stage={episode?.stage}
      hasCuts={!!episode?.cuts.length} mediaBlocked={mediaRequest ? 'Queuing…' : ''} characterBlock={characterBlock} onCharacterStep={step => void queueCharacterStep(step)}
      onDetectCuts={() => void run('hardcuts')} onPrepare={() => void run('prepare')}
      onRunMultiple={stage => setRunMultiple({ stage })}
      queue={queueSummary} running={jobs.some(job => job.status === 'running')} onOpenQueue={focus => setQueueOpen(focus || 'top')}
      inbox={{ mine: mineCount(inboxCounts, id), elsewhere: elsewhereText(inboxCounts, id) }} onOpenInbox={() => setInboxOpen(true)}
      onOpenSettings={() => setSettingsOpen(true)} onOpenGlossary={() => setGlossaryOpen(true)} onOpenOutfits={() => setOutfitsOpen(true)} onOpenMatcher={() => setMatcherOpen(true)} onEditCharacter={() => setRegistration('edit')} onOpenAutopilot={() => setAutopilotOpen(true)} onDeleteEpisode={() => void remove()} />
    {!episode ? <div className="muted p-12">{loadError || 'Loading episode…'}</div> : <div className="editor-workspace" style={workspaceStyle}>
      <aside className="editor-cuts scrollbar" hidden={cutsCollapsed} aria-label="Cut list">
        <CutGallery cuts={episode.cuts} selectedId={selectedId} onSelect={selectCut} onOpenAnalysis={openCutAnalysis} frameVersion={frameVersion} queueStates={cutQueueStates} onCollapse={collapseCuts} />
        <ArchivedCuts cuts={episode.archived_cuts} selectedId={selectedId} onSelect={selectCut} onOpenAnalysis={openCutAnalysis} />
      </aside>
      <main className="editor-stage min-w-0">
        {cutsCollapsed && <button type="button" onClick={() => setCutsCollapsed(false)} className="absolute left-0 top-3 z-10 flex items-center gap-1 rounded-r-lg border border-l-0 border-[#353c48] bg-[#1b202a] py-2 pl-1.5 pr-2 text-[11px] font-semibold text-[#c3c8d2] hover:bg-[#272e3a]" title="Show the cut list"><PanelLeftOpen size={14} aria-hidden /> Cuts</button>}
        {loadError && <p role="alert" className="mx-4 mt-3 rounded-lg border border-[#63363e] bg-[#2b191f] px-3 py-2 text-xs text-[#ffb6bc]">Could not refresh the episode: {loadError}</p>}
        {episode.error && <p className="mx-4 mt-3 rounded-lg border border-[#63363e] bg-[#2b191f] px-3 py-2 text-xs text-[#ffb6bc]">{episode.error}</p>}
        <div className={`flex min-h-0 flex-1 flex-col pb-2 pr-4 pt-3 ${cutsCollapsed ? 'pl-16' : 'pl-4'}`}>
          <div className="preview-stage relative overflow-hidden rounded-xl border border-[#303540] bg-black shadow-2xl">{episode.proxy_ready ? <video ref={video} src={mediaUrl(id, 'proxy')} className="h-full w-full" controls onSeeking={() => playhead.markSeek()} onTimeUpdate={event => playhead.set(event.currentTarget.currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} /> : <div className="flex h-full flex-col items-center justify-center text-center"><Film size={36} className="mb-4 text-[#a58ae8]" /><strong className="text-sm">{busy ? episode.stage : 'Preview unavailable'}</strong><p className="muted mt-2 text-xs">{busy ? 'Video preparation runs in the background.' : 'Use Cuts › Rebuild preview & waveform to create the preview.'}</p></div>}</div>
          <div className="mt-2 flex items-center justify-between gap-3 text-xs text-[#9ca5b3]">
            <div className="flex items-center gap-3"><IconButton icon={playing ? Pause : Play} label={playing ? 'Pause' : 'Play'} shortcut="Space" size="sm" onClick={togglePlay} /><PlayheadClock playhead={playhead} duration={duration} /></div>
            <span className="min-w-0 truncate" title={episode.original_filename}>{episode.width && episode.height ? `${episode.width} × ${episode.height}` : '—'} · {episode.original_filename}</span>
          </div>
        </div>
      </main>
      <aside id="inspector-panel" className="editor-inspector bg-[#131720]" role="tabpanel" aria-labelledby={`inspector-tab-${activeTab}`}>
        {activeTab === 'cut' ? range ? <RangeInspector cuts={episode.cuts} needs={needs} from={range.from} to={range.to} onSelect={selectCut} onOpenAnalysis={openCutAnalysis} onClear={() => setRangeToId(null)} onCreateSequence={createSequenceFromRange} />
          : selected ? <CutInspector cut={selected} cuts={episode.cuts} queueState={cutQueueStates.get(selected.id)} playhead={playhead} duration={duration} frameVersion={frameVersion}
          sceneThreshold={episode.settings.scene_threshold ?? 0.32} detectionJob={cutDetectionJob} onSelect={selectCut} onPlay={playRange} onSeek={seek} onOpenAnalysis={() => { if (selected) openAnalysis(selected) }}
          onToggleAnalysis={() => void toggleAnalysis()} onSaveNotes={saveNotes} onApplyTiming={(start, end) => void cutEdits.edit('timing', selected.id, { start, end })} onDetectWithin={threshold => void detectWithin(threshold)}
          onCopy={text => { void navigator.clipboard?.writeText(text).then(() => toast({ message: `Copied ${text}`, duration: 2000 })).catch(() => {}) }} />
          : <div className="p-8 text-center"><div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-[#282438] text-[#bca7ff]"><Scissors size={21} /></div><h2 className="text-sm font-semibold">Select a cut</h2><p className="muted mt-2 text-xs leading-5">Choose a segment in the timeline or the cut list to see its notes, frames and timing.</p></div>
        : activeTab === 'chunk' ? <ChunkInspector chunk={selectedChunk} onPlay={playRange} onSave={saveChunk} />
        : activeTab === 'audio' ? <TranscriptEditor hasAudio={episode.has_audio} subtitleLanguage={episode.subtitle_language} subtitleRun={episode.subtitles.run} jobs={jobs} episodeId={id} projectId={episode.project_id} duration={duration} playhead={playhead} segments={transcript} selectedId={selectedTranscriptId} onSelect={setSelectedTranscriptId} onSaved={refresh} playRange={playRange} audioSelection={audioSelection} onAudioSelection={selectAudio} view={audioView} onViewChange={setAudioView} />
        : <SequencePanel episodeId={id} cuts={episode.cuts} selectedCut={selected} draft={sequenceDraft} sequences={sequences} onChanged={refresh} onOpen={setSequenceOpen} />}
      </aside>
      <nav className="editor-rail" aria-label="Inspector">
        <InspectorRail value={activeTab} onChange={setActiveTab} busy={{ audio: audioBusy, sequences: sequences.some(sequence => sequence.pending_jobs > 0) }} counts={{ sequences: sequences.length }} />
      </nav>
      <div ref={timelineBox} className="editor-timeline border-t hairline">
        <div role="separator" aria-orientation="horizontal" aria-label="Resize the timeline" aria-valuenow={timelineHeight || undefined} tabIndex={0} className="resize-handle" title="Drag to resize the timeline; double-click to reset"
          onPointerDown={event => { if (event.button !== 0) return; event.currentTarget.setPointerCapture(event.pointerId); resize.current = { pointerId: event.pointerId, y: event.clientY, height: timelineBox.current?.getBoundingClientRect().height || 300 } }}
          onPointerMove={event => { const drag = resize.current; if (drag?.pointerId === event.pointerId) setTimelineHeight(clampHeight(drag.height - (event.clientY - drag.y))) }}
          onPointerUp={() => { resize.current = null }} onPointerCancel={() => { resize.current = null }} onDoubleClick={() => setTimelineHeight(null)}
          onKeyDown={event => { if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return; event.preventDefault(); const current = timelineHeight || timelineBox.current?.getBoundingClientRect().height || 300; setTimelineHeight(clampHeight(current + (event.key === 'ArrowUp' ? 24 : -24))) }} />
        <div className="scrollbar min-h-0 flex-1 overflow-auto">
          <Timeline key={id} activeFilters={cutFilters.active} filterDisplay={cutFilters.display} onToggleFilter={cutFilters.toggle} onClearFilters={cutFilters.clear} onFilterDisplay={cutFilters.setDisplay} filtersOpen={filtersOpen} onFiltersOpenChange={setFiltersOpen} editTools={editTools}
            audioRanges={episode.audio_ranges} onEditAudioRange={editAudioRange}
            duration={duration} waveform={waveform} hasAudio={episode.has_audio} preparing={jobs.some(job => job.pipeline === 'prepare' && active(job))} chunks={episode.chunks} cuts={episode.cuts} cutQueueStates={cutQueueStates} transcript={transcript} playhead={playhead} selectedCutId={selectedId} selectedChunkId={selectedChunkId} selectedTranscriptId={selectedTranscriptId} onSeek={seek} onSelectCut={selectCut} onExtendSelection={extendSelection} rangeIds={range?.ids ?? NO_RANGE} needs={needs} onOpenCutAnalysis={openCutAnalysis} onSelectChunk={selectChunk} onSelectTranscript={selectTranscript} audioSelection={audioSelection} onSelectAudio={selectAudio} sequences={sequences} onOpenSequence={setSequenceOpen} />
        </div>
      </div>
    </div>}
    {episode && analysisOpen && selected && <AnalysisDialog key={dialogKey} initialTab={dialogPlace.tab} initialSection={dialogPlace.section} onPlace={reportPlace} cut={selected} cuts={episode.cuts} previousCut={selected.active ? adjacentCut(episode.cuts, selected, -1, cutFilters.active, needs) : undefined} nextCut={selected.active ? adjacentCut(episode.cuts, selected, 1, cutFilters.active, needs) : undefined} needs={needs.get(selected.id)} focusKeys={focusKeys} onNavigate={navigateCut} episodeId={id} projectId={episode.project_id} proxyReady={episode.proxy_ready} waveform={waveform} transcript={transcript} hasAudio={episode.has_audio} preparingAudio={jobs.some(job => job.pipeline === 'prepare' && active(job))} busy={analysisBusy} jobs={jobs} jobsKey={jobsKey} frameVersion={frameVersion} onStarted={refresh} onClose={closeAnalysis} />}
    {episode && speakerReview && <SpeakerReviewDialog key={speakerReview.key} episodeId={id} projectId={episode.project_id} transcript={transcript} cuts={episode.cuts} waveform={waveform}
      hasAudio={episode.has_audio} preparing={jobs.some(job => job.pipeline === 'prepare' && active(job))} start={speakerReview.start} time={speakerReview.time}
      onClose={closeSpeakerReview} onLine={setSpeakerLine} onChanged={reloadTranscript} onOpenCut={reviewCut} />}
    {episode && sequenceOpen && <SequenceDialog projectId={episode.project_id} key={sequenceOpen} sequenceId={sequenceOpen} episodeId={id} proxyReady={episode.proxy_ready} onClose={closeSequence} onChanged={refreshSequences} />}
    {episode && queueOpen && <QueueDrawer episodeId={id} focus={queueOpen === 'attention' ? 'attention' : null} onClose={closeQueue} onChanged={refresh} onSummary={setQueueSummary}
      onOpenCut={cutId => { const cut = [...episode.cuts, ...episode.archived_cuts].find(item => item.id === cutId); if (cut) openCutAnalysis(cut); else toast({ tone: 'error', message: 'That cut no longer exists.' }) }}
      onOpenSequence={setSequenceOpen} />}
    {episode && inboxOpen && <InboxDrawer episodeId={id} onClose={() => { setInboxOpen(false); loadInboxCounts() }} onChanged={() => { void refresh(); loadInboxCounts() }} />}
    {episode && registration && <CharacterRegistrationDialog projectId={episode.project_id} projectTitle={project?.title}
      episodes={project?.episodes} episodeId={id} frame={registration === 'edit' ? undefined : registration}
      chooseCharacter={registration === 'edit'} onClose={() => setRegistration(null)}
      onSaved={result => { void refresh(); toast({ tone: 'success', message: `Saved ${result.character.title}.` }) }} />}
    {episode && glossaryOpen && <NameGlossaryDialog projectId={episode.project_id} onClose={() => setGlossaryOpen(false)} />}
    {episode && matcherOpen && <CharacterMatcherDialog projectId={episode.project_id} episodeId={id} onClose={() => setMatcherOpen(false)} />}
    {episode && outfitsOpen && <OutfitsDialog projectId={episode.project_id} onClose={() => setOutfitsOpen(false)} />}
    {episode && autopilotOpen && <AutopilotProfileDialog projectId={episode.project_id} onClose={() => setAutopilotOpen(false)} />}
    {episode && audioRange && <AudioRangeDialog episodeId={id} initial={audioRange} duration={duration} playhead={playhead} onClose={() => setAudioRange(null)} onSaved={refresh} />}
    {episode && settingsOpen && <EpisodeSettingsDialog episode={episode} initial={episode.settings} onSave={saveSettings} onDelete={() => void remove()} onClose={closeSettings} />}
    {episode && runMultiple && <RunMultipleDialog episodeId={id} cuts={episode.cuts} subtitleLanguage={episode.subtitle_language} initialStage={runMultiple.stage}
      onClose={closeRunMultiple} onOpenInbox={() => setInboxOpen(true)} onChanged={() => { void refresh(); loadInboxCounts() }}
      onFloatHeld={range => { setWaitingOpen(range.from_cut !== undefined || range.to_cut !== undefined ? { episodeId: id, range } : true); closeRunMultiple() }} />}
    {episode && waitingOpen && <WaitingForYou key={`${heldRange?.from_cut ?? ''}-${heldRange?.to_cut ?? ''}`} episodeId={id}
      range={heldRange} currentCutId={selectedId} onOpenCut={openCutAt} onClose={() => setWaitingOpen(false)} />}
  </div></EpisodeEventsContext.Provider>
}

export default function App() {
  const route = useRoute()
  const editor = parseEditorRoute(route)
  // The editor stays mounted while its address changes from cut to cut (key: the episode only).
  return <ToastProvider>{route === '/storage' ? <Storage /> : route.startsWith('/project/') ? <ProjectView key={route} id={route.slice(9)} /> : editor ? <Editor key={editor.episodeId} id={editor.episodeId} route={editor} /> : <Home />}</ToastProvider>
}
