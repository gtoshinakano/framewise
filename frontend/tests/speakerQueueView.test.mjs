import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  buildQueue, byParent, cutAt, gridOrder, keyFor, lineCounts, nextWaiting, openOfVoice, remapQueue, resolveLine, speakerOpen,
  startIndex, suggestedCharacters, tileForCode, TILE_KEYS, wantsLook, windowAround, withSaved,
} from '../src/speakerQueueView.ts'

const line = (id, t0, t1, extra = {}) => ({ id, episode_id: 'e', start_time: t0, end_time: t1, text: `line ${id}`, speaker_label: 'S1',
  character_context_id: null, deleted: false, origin: 'model', model_id: null, parent_id: null, superseded_by: null, created_at: '', updated_at: '',
  speaker_source: null, confidence: null, evidence_json: null, ...extra })

test('open speakers follow the backend rule (cut_readiness.speaker_open)', () => {
  assert.equal(speakerOpen(line('a', 0, 1)), true)
  assert.equal(speakerOpen(line('a', 0, 1, { speaker_source: 'left_unknown' })), false)
  assert.equal(speakerOpen(line('a', 0, 1, { character_context_id: 'k', confidence: 'low', speaker_source: 'voice' })), true)
  assert.equal(speakerOpen(line('a', 0, 1, { character_context_id: 'k', confidence: 'low', speaker_source: 'manual' })), false)
  assert.equal(speakerOpen(line('a', 0, 1, { character_context_id: 'k', confidence: 'medium', speaker_source: 'voice' })), false)
  assert.equal(wantsLook(line('a', 0, 1, { character_context_id: 'k', confidence: 'medium', speaker_source: 'voice' }), true), true)
  assert.equal(wantsLook(line('a', 0, 1, { character_context_id: 'k', confidence: 'medium', speaker_source: 'agent' }), true), false)
  assert.equal(wantsLook(line('a', 0, 1, { character_context_id: 'k', confidence: 'high' }), true), false)
})

test('the queue holds the waiting current lines in time order, plus the line it was asked to start at', () => {
  const lines = [
    line('c', 5, 6), line('a', 1, 2), line('done', 3, 4, { character_context_id: 'k' }),
    line('gone', 2, 3, { deleted: true }), line('old', 2, 3, { superseded_by: 'x' }),
    line('medium', 7, 8, { character_context_id: 'k', confidence: 'medium', speaker_source: 'voice' }),
  ]
  assert.deepEqual(buildQueue(lines, false), ['a', 'c'])
  assert.deepEqual(buildQueue(lines, true), ['a', 'c', 'medium'])
  assert.deepEqual(buildQueue(lines, false, null, true), ['a', 'done', 'c', 'medium'])
  assert.deepEqual(buildQueue(lines, false, 'done'), ['a', 'done', 'c'])
})

test('the review starts at the requested line, else at the first waiting line at the playhead', () => {
  const lines = new Map([['a', line('a', 1, 2)], ['b', line('b', 5, 6)], ['c', line('c', 9, 10)]])
  assert.equal(startIndex(['a', 'b', 'c'], lines, 'c', 0), 2)
  assert.equal(startIndex(['a', 'b', 'c'], lines, null, 5.5), 1)
  assert.equal(startIndex(['a', 'b', 'c'], lines, 'missing', 3), 1)
  assert.equal(startIndex(['a', 'b', 'c'], lines, null, 50), 0)
})

test('a queued id follows its revisions: saved here first, then the server chain', () => {
  const a2 = line('a2', 1, 2, { parent_id: 'a', character_context_id: 'k' })
  const a3 = line('a3', 1, 2, { parent_id: 'a2' })
  const current = new Map([['a', line('a', 1, 2)]])
  // Saved here, not reloaded yet: the old line is still current but the swap wins and the saved revision is shown.
  assert.equal(resolveLine('a', current, new Map(), new Map([['a', a2]]), new Map([['a2', a2]])), a2)
  // Reloaded: a later revision made elsewhere is found through its parent.
  const reloaded = new Map([['a3', a3]])
  assert.equal(resolveLine('a', reloaded, byParent([a3]), new Map([['a', a2]]), new Map()), a3)
  // Deleted here.
  assert.equal(resolveLine('a', current, new Map(), new Map([['a', null]]), new Map()), null)
  // Gone with no trace.
  assert.equal(resolveLine('z', current, new Map(), new Map(), new Map()), null)
})

test('the earlier part of a split stands for the original line', () => {
  const left = line('l', 1, 2, { parent_id: 'o' }), right = line('r', 2, 3, { parent_id: 'o' })
  assert.equal(byParent([right, left]).get('o'), left)
})

test('lines as they stand after local saves', () => {
  const a = line('a', 1, 2), b = line('b', 3, 4)
  const a2 = line('a2', 1, 2, { character_context_id: 'k' }), n = line('n', 2.5, 2.8)
  const result = withSaved([a, b], new Map([['a', a2], ['b', null]]), new Map([['a2', a2], ['n', n]]))
  assert.deepEqual(result.map(item => item.id), ['a2', 'n'])
})

test('the queue after a save: replacements take the first place, new lines go where they belong in time', () => {
  const times = { a: 1, b: 3, c: 5, b1: 3, b2: 4, b3: 3, m: 1, n: 4, early: 0.5, late: 9 }
  const at = id => times[id]
  assert.deepEqual(remapQueue(['a', 'b', 'c'], ['b'], ['b3'], at), ['a', 'b3', 'c'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], ['b'], ['b1', 'b2'], at), ['a', 'b1', 'b2', 'c'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], ['a', 'b'], ['m'], at), ['m', 'c'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], ['b'], [], at), ['a', 'c'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], [], ['n'], at), ['a', 'b', 'n', 'c'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], [], ['early'], at), ['early', 'a', 'b', 'c'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], [], ['late'], at), ['a', 'b', 'c', 'late'])
  assert.deepEqual(remapQueue(['a', 'b', 'c'], [], ['unknown'], at), ['a', 'b', 'c', 'unknown'])
  // A line the queue does not hold (a settled neighbour) is edited: the queue does not change.
  assert.deepEqual(remapQueue(['a', 'b'], ['x'], ['x2'], at), ['a', 'b'])
  assert.deepEqual(remapQueue(['a', 'b'], ['b'], ['b'], at), ['a', 'b'])
})

test('moving on skips lines that no longer wait', () => {
  const open = [true, false, false, true]
  assert.equal(nextWaiting(4, 0, index => open[index]), 3)
  assert.equal(nextWaiting(4, 3, index => open[index]), null)
  assert.equal(nextWaiting(4, 1, () => false), 2)
})

test('the window shows the line and its neighbours, at most a few seconds away', () => {
  const lines = [line('a', 0, 1), line('b', 10, 12), line('c', 12.5, 20)]
  assert.deepEqual(windowAround(lines, 1, 4), { start: 6, end: 16 })
  assert.deepEqual(windowAround(lines, 0, 4), { start: 0, end: 5 })
  const many = [0, 1, 2, 3, 4, 5, 6, 7].map(n => line(String(n), n * 2, n * 2 + 1))
  assert.deepEqual(windowAround(many, 4), { start: 2, end: 15 })
  assert.deepEqual(windowAround(many, 4, 12, 0.4, 1), { start: 6, end: 11 })
  assert.deepEqual(windowAround([line('x', 5, 6)], 0), { start: 4.6, end: 6.4 })
})

test('suggestions read the guess, the voice matches and Qwen, each once and only known characters', () => {
  const characters = [{ id: 'k', title: 'Mai' }, { id: 'm', title: 'Sakuta' }, { id: 'n', title: 'Tomoe' }]
  const evidence = JSON.stringify({ evidence: [['m', 0.5], ['zz', 0.4], ['k', 0.3]], qwen: { speaker: ' tomoe ' } })
  assert.deepEqual(suggestedCharacters({ character_context_id: 'k', evidence_json: evidence }, characters), ['k', 'm', 'n'])
  assert.deepEqual(suggestedCharacters({ character_context_id: null, evidence_json: 'not json' }, characters), [])
})

test('the grid puts suggestions first, then the most heard, then by name, cards last', () => {
  const characters = [{ id: 'a', title: 'Zed' }, { id: 'b', title: 'Amy' }, { id: 'c', title: 'Bob' }, { id: 'u2', title: 'Unregistered 2', unregistered: 1 }, { id: 'u1', title: 'Unregistered 1', unregistered: 1 }]
  const counts = lineCounts([line('1', 0, 1, { character_context_id: 'a' }), line('2', 0, 1, { character_context_id: 'a' }), line('3', 0, 1, { character_context_id: 'c', deleted: true })])
  const tiles = gridOrder(characters, ['c'], counts)
  assert.deepEqual(tiles.map(tile => tile.id), ['c', 'a', 'b', 'u1', 'u2'])
  assert.equal(tiles[0].suggested, true)
  assert.equal(tiles[1].lines, 2)
})

test('tile keys: digits then letters the review does not use, from the physical key', () => {
  assert.equal(keyFor(0), '1'); assert.equal(keyFor(9), '0'); assert.equal(keyFor(10), 'q')
  for (const reserved of ['e', 'l', 'r', 'u']) assert.equal(TILE_KEYS.includes(reserved), false)
  assert.equal(new Set(TILE_KEYS).size, TILE_KEYS.length)
  assert.equal(tileForCode('Digit1'), 0)
  assert.equal(tileForCode('Numpad0'), 9)
  assert.equal(tileForCode('KeyQ'), 10)
  assert.equal(tileForCode('KeyR'), -1)
  assert.equal(tileForCode('Space'), -1)
})

test('a voice counts only its open current lines', () => {
  const lines = [line('a', 0, 1), line('b', 1, 2, { character_context_id: 'k' }), line('c', 2, 3, { speaker_label: 'S2' }), line('d', 3, 4, { deleted: true })]
  assert.equal(openOfVoice(lines, 'S1'), 1)
  assert.equal(openOfVoice(lines, ''), 0)
})

test('the cut a moment falls in', () => {
  const cuts = [{ id: '1', start_time: 0, end_time: 2 }, { id: '2', start_time: 2, end_time: 5 }, { id: '3', start_time: 6, end_time: 8 }]
  assert.equal(cutAt(cuts, 2)?.id, '2')
  assert.equal(cutAt(cuts, 7.9)?.id, '3')
  assert.equal(cutAt(cuts, 5.5), null)
  assert.equal(cutAt([], 1), null)
})
