import assert from 'node:assert/strict'
import { outboundActionPreview } from './connector-action-safety'

const created = outboundActionPreview('calendar_create', {
  title: 'Launch review',
  startAt: '2026-07-11T10:00',
  endAt: '2026-07-11T11:00',
  attendees: ['maya@example.com'],
})!
assert.equal(created.excerpt, 'Launch review · 2026-07-11T10:00 → 2026-07-11T11:00', 'the approver sees when the event is')
assert.ok(created.text.includes('2026-07-11T10:00 → 2026-07-11T11:00'))

const moved = outboundActionPreview('calendar_update', { id: 'calendar:work:evt-1', title: 'Sync', startAt: 1_783_764_000_000 })!
assert.equal(moved.excerpt, 'Sync · 1783764000000', 'an update that only moves the start still shows the new start')

const legacy = outboundActionPreview('calendar_create', { title: 'Pair', start: '2026-07-12T09:00', end: '2026-07-12T09:30' })!
assert.equal(legacy.excerpt, 'Pair · 2026-07-12T09:00 → 2026-07-12T09:30', 'start/end callers keep working')

assert.equal(outboundActionPreview('calendar_create', { title: 'Untimed' })!.excerpt, 'Untimed')
console.log('connector-action-safety calendar event time: ok')
