import { memo } from 'react'
import { Plus } from 'lucide-react'
import { Avatar } from './CharacterSelect'
import { keyFor, type Tile } from './speakerQueueView'

type Props = {
  tiles: Tile[]
  pictures: Record<string, string>
  /** The line's character now, ticked. */
  current: string | null
  disabled: boolean
  /** `wholeVoice`: Shift held, every open line of the voice gets the character. */
  onPick: (id: string, wholeVoice: boolean) => void
  /** "+ Unregistered N" (key U). */
  newCardTitle: string
  onNewCard: () => void
}

/**
 * The speakers to pick from as a grid of faces: one tile per character with its key (1–9, 0, then letters), the suggested
 * ones first. A click or the key picks; Shift picks for the whole voice.
 */
export const CharacterGrid = memo(function CharacterGrid({ tiles, pictures, current, disabled, onPick, newCardTitle, onNewCard }: Props) {
  const firstCard = tiles.findIndex(tile => tile.card)
  return <div role="listbox" aria-label="Who speaks this line?" className="grid grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))] gap-1.5">
    {tiles.map((tile, index) => {
      const key = keyFor(index)
      const chosen = tile.id === current
      return <button key={tile.id} type="button" role="option" aria-selected={chosen} disabled={disabled} aria-keyshortcuts={key ?? undefined}
        onClick={event => onPick(tile.id, event.shiftKey)}
        title={`${tile.title}${key ? ` (press ${key.toUpperCase()}; Shift+${key.toUpperCase()} for every open line of this voice)` : ''}${tile.lines ? ` · ${tile.lines} lines in this episode` : ''}`}
        className={`relative flex min-w-0 items-center gap-2 rounded-lg border p-1.5 text-left disabled:opacity-50 ${index === firstCard ? 'col-start-1' : ''} ${chosen ? 'border-[#8f78d8] bg-[#3a3058]' : tile.suggested ? 'border-[#6d5526] bg-[#262116] hover:bg-[#30291a]' : 'border-[#2c323d] bg-[#181d26] hover:border-[#56464d] hover:bg-[#1f2530]'}`}>
        <Avatar src={pictures[tile.id]} name={tile.title} className="h-11 w-11" />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-xs font-semibold">{tile.title}</span>
          <span className="muted block truncate text-[10px]">{tile.suggested ? <span className="text-[#f0c979]">suggested</span> : tile.card ? 'unregistered' : tile.lines ? `${tile.lines} lines` : ' '}{chosen ? ' · now' : ''}</span>
        </span>
        {key && <kbd className="absolute right-1 top-1 rounded border border-[#454b5b] bg-[#11151d] px-1.5 font-mono text-[10px] uppercase leading-4 text-[#c3c8d2]">{key}</kbd>}
      </button>
    })}
    <button type="button" disabled={disabled} onClick={onNewCard} aria-keyshortcuts="u" title="A new numbered card for a minor person without a record (press U)"
      className="flex min-w-0 items-center gap-2 rounded-lg border border-dashed border-[#3b4352] p-1.5 text-left text-xs text-[#c3c8d2] hover:bg-[#1f2530] disabled:opacity-50">
      <span className="grid h-11 w-11 shrink-0 place-items-center rounded-md bg-[#232a35]"><Plus size={18} aria-hidden /></span>
      <span className="min-w-0 flex-1 truncate">+ {newCardTitle}</span>
      <kbd className="rounded border border-[#454b5b] bg-[#11151d] px-1.5 font-mono text-[10px] uppercase leading-4">u</kbd>
    </button>
  </div>
})
