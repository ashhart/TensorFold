import assert from 'node:assert/strict'
import { createEventSpine } from './event-spine'

let id = 0
const options = { now: () => 1_700_000_000_000, newEventId: () => `e${++id}` }

const purged = createEventSpine(options)
purged.append({ aggregate: 'thread', streamId: 'A', type: 'thread.created', payload: {} })
purged.append({ aggregate: 'thread', streamId: 'A', type: 'thread.updated', payload: {} })
purged.clearAll()
const rebooted = createEventSpine(options, purged.snapshotState())
assert.equal(rebooted.headSequence, 2, 'head is restored from the purge watermark')
const next = rebooted.append({ aggregate: 'thread', streamId: 'B', type: 'thread.created', payload: {} })
assert.equal(next.sequence, 3, 'the first event after a purge and restart does not reuse a sequence')
assert.deepEqual(rebooted.readSince(2).events.map((event) => event.streamId), ['B'], 'the new event is readable')
assert.equal(rebooted.project('p', () => {}).applied, 1, 'projectors apply the new event')

const compacted = createEventSpine(options)
compacted.append({ aggregate: 'thread', streamId: 'C', type: 'thread.created', payload: {} })
compacted.compactThrough(1)
const resumed = createEventSpine(options, compacted.snapshotState())
assert.equal(resumed.append({ aggregate: 'thread', streamId: 'C', type: 'thread.updated', payload: {} }).sequence, 2)
assert.deepEqual(resumed.readSince(1).events.map((event) => event.type), ['thread.updated'], 'full compaction keeps the head too')
console.log('event spine restart-head tests passed')
