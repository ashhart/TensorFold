import assert from 'node:assert/strict'
import { buildRoomRunMemoryEntry, formatRoomMemory, updateRoomMemorySummary } from './room-collaboration.ts'
import type { Room, RoomMemoryEntry } from './types'

const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const emoji = '\u{1F680}'
const room = (fields: Partial<Room>) => ({ id: 'r1', events: [], memory: [], ...fields }) as unknown as Room

const request = buildRoomRunMemoryEntry(room({}), `${'a'.repeat(498)}${emoji} and more`)!
assert.equal(request.text, `Request: ${'a'.repeat(497)}...`, 'the request cut fits 500 units and drops a split emoji')
const early = buildRoomRunMemoryEntry(room({}), `${'a'.repeat(496)}${emoji} and more`)!
assert.equal(early.text, `Request: ${'a'.repeat(496)}...`, 'an emoji across the 497-unit cut is dropped whole')

const claims = Array.from({ length: 6 }, (_, i) => ({ id: `e${i}`, kind: 'claim', seat: 'alice', text: 'c'.repeat(400) }))
const busy = buildRoomRunMemoryEntry(room({ finalText: 'f'.repeat(3000), events: claims } as Partial<Room>), 'Ship it')!
assert.ok(busy.text.length <= 1800 && busy.text.endsWith('...'), `entry is ${busy.text.length} units`)

const entry = { ...request, text: 'done' } as RoomMemoryEntry
const summary = updateRoomMemorySummary(`${'p'.repeat(4992)}${emoji} later`, entry)
assert.ok(!loneSurrogate.test(summary) && summary.length === 4999, 'the running summary cut drops a split emoji')
const prompt = formatRoomMemory(room({ memorySummary: `${'q'.repeat(4982)}${emoji} later` }))
assert.ok(!loneSurrogate.test(prompt) && prompt.length === 4999, 'the memory prompt cut drops a split emoji')
console.log('room memory cuts: ok')
