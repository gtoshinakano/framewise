import { test } from 'node:test'
import assert from 'node:assert/strict'
import { layerScale, playbackSource, uncoveredVoice, vocalsNote } from '../src/vocalsView.ts'

// 10 s view, 100 bins of 0.1 s each.
const view = { start: 100, end: 110 }
const peaksWith = (...ranges) => Array.from({ length: 100 }, (_, index) => ranges.some(([from, to, level]) => index >= from && index < to) ? ranges.find(([from, to]) => index >= from && index < to)[2] : 0.001)

test('voice that no line covers is reported with its times', () => {
  const peaks = peaksWith([10, 20, 0.3], [50, 60, 0.3])
  assert.deepEqual(uncoveredVoice(peaks, view, [{ start: 104.9, end: 106.1 }]), [{ start: 101, end: 102 }])
})

test('a line covers the voice up to a short slack at its edges', () => {
  const peaks = peaksWith([10, 20, 0.3])
  assert.deepEqual(uncoveredVoice(peaks, view, [{ start: 101.1, end: 101.9 }]), [])
})

test('quiet residue, short bursts and nothing at all report nothing', () => {
  assert.deepEqual(uncoveredVoice(peaksWith([10, 30, 0.01]), view, []), [])
  assert.deepEqual(uncoveredVoice(peaksWith([10, 12, 0.5]), view, []), [])
  assert.deepEqual(uncoveredVoice(null, view, []), [])
  assert.deepEqual(uncoveredVoice([], view, []), [])
})

test('parts closer than the join gap become one stretch', () => {
  const peaks = peaksWith([10, 15, 0.3], [17, 22, 0.3])
  assert.deepEqual(uncoveredVoice(peaks, view, []), [{ start: 101, end: 102.2 }])
})

test('the scale follows the layer that is shown', () => {
  assert.equal(layerScale('both', [0.5, 0.25], [0.1]), 2)
  assert.equal(layerScale('voices', [0.5], [0.25]), 4)
  assert.equal(layerScale('voices', [0.5], null), 1 / 0.08)
  assert.equal(layerScale('original', [0.01], [0.5]), 1 / 0.08)
})

test('only the voices layer plays the voice track, and only once it is ready', () => {
  assert.equal(playbackSource('voices', true), 'vocals')
  assert.equal(playbackSource('voices', false), 'audio')
  assert.equal(playbackSource('both', true), 'audio')
})

test('the note says what the separation is doing', () => {
  const base = { has_audio: true, version: null }
  assert.equal(vocalsNote(null), null)
  assert.equal(vocalsNote({ ...base, state: 'ready', version: '1', job: { id: 'j', status: 'done', stage: 'Complete', error: null } }), null)
  assert.deepEqual(vocalsNote({ ...base, state: 'missing', job: { id: 'j', status: 'queued', stage: 'queued', error: null } }), { text: 'Waiting for the audio GPU', busy: true, failed: false })
  assert.deepEqual(vocalsNote({ ...base, state: 'missing', job: { id: 'j', status: 'running', stage: 'Separating voices · 40%', error: null } }), { text: 'Separating voices · 40%', busy: true, failed: false })
  assert.deepEqual(vocalsNote({ ...base, state: 'missing', job: { id: 'j', status: 'failed', stage: 'Failed', error: 'not installed' } }), { text: 'not installed', busy: false, failed: true })
  assert.equal(vocalsNote({ ...base, state: 'stale', job: null }).text, 'Out of date: Prepare ran again')
  assert.equal(vocalsNote({ ...base, state: 'missing', job: null }), null)
})
