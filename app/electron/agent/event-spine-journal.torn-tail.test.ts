import assert from 'node:assert/strict'
import type { CommandReceipt, SpineEvent } from './event-spine'
import { encodeSpineLine, readSpineJournal, spineJournalWriter } from './event-spine-journal'

const event = (sequence: number, payload: Record<string, unknown> = {}): SpineEvent => ({
  sequence, eventId: `e${sequence}`, aggregate: 'thread', streamId: 'A', streamVersion: sequence, type: 'thread.turn-started',
  occurredAt: 1, commandId: null, causationEventId: null, correlationId: null, actor: null, payload,
})
const receipt: CommandReceipt = { commandId: 'c1', aggregate: 'thread', streamId: 'A', kind: 'turn', status: 'accepted', resultSequence: 3, error: null, at: 1 }
const memFs = (initial: string, partialFailures = 0) => {
  let text = initial
  let failures = partialFailures
  return {
    text: () => text,
    async appendFile(_file: string, data: string) {
      if (failures-- > 0) { text += data.slice(0, 20); throw new Error('disk full') }
      text += data
    },
    async readFile() { return text },
  }
}

// Each crash cut an event just after a record-shaped object in its payload; none of them is a journal record.
const decoys = [{ t: 'event', e: event(9) }, { t: 'receipt', r: { ...receipt, commandId: 'fake' } }, { t: 'compacted', s: 50 }, { t: 'cursor', p: 'ui', s: 99 }]
const tornAt = (sequence: number, decoy: object) => {
  const line = encodeSpineLine({ t: 'event', e: event(sequence, { decoy, more: 1 }) })
  return line.slice(0, line.indexOf(JSON.stringify(decoy)) + JSON.stringify(decoy).length)
}
const crashed = encodeSpineLine({ t: 'event', e: event(1) }) + decoys.map((decoy, i) => tornAt(i + 10, decoy)).join('\n')
const empty = { events: [1], receipts: [], cursors: {}, compactedThrough: 0 }
const summary = (state: Awaited<ReturnType<typeof readSpineJournal>>) => ({
  events: (state.events ?? []).map((e) => e.sequence), receipts: (state.receipts ?? []).map((r) => r.commandId), cursors: state.cursors,
  compactedThrough: state.compactedThrough,
})
const fs = memFs(crashed)
assert.deepEqual(summary(await readSpineJournal(fs, '/spine.jsonl')), empty, 'torn events restore no records from their payloads')

const writer = spineJournalWriter(fs, '/spine.jsonl')
writer.onEvent(event(3, { t: 'nested' }))
writer.onReceipt(receipt)
writer.onCursor('ui', 3)
await writer.flush()
const restored = await readSpineJournal(fs, '/spine.jsonl')
assert.deepEqual(summary(restored), { events: [1, 3], receipts: ['c1'], cursors: { ui: 3 }, compactedThrough: 0 }, 'appends after a crash restore')
assert.deepEqual(restored.events?.[1].payload, { t: 'nested' })

// An append that fails part-way also leaves a partial line; the next append must not be glued onto it.
const failing = memFs('', 1)
const errors: string[] = []
const retry = spineJournalWriter(failing, '/spine.jsonl', (message) => errors.push(message))
retry.onEvent(event(1))
retry.onEvent(event(2))
retry.onEvent(event(3))
await retry.flush()
assert.equal(errors.length, 1)
assert.deepEqual(((await readSpineJournal(failing, '/spine.jsonl')).events ?? []).map((e) => e.sequence), [2, 3], 'appends after a failure are restored')
console.log('event spine journal torn-tail tests passed')
