// Run: jiti src/lib/spine-projector.baseline-pages.test.ts
import assert from 'node:assert/strict'
import { catchUpFromSpine } from './spine-projector'
import type { ReadSinceResult, SpineEvent } from './types'

const ev = (sequence: number): SpineEvent => ({ eventId: `e${sequence}`, sequence, aggregate: 'thread', streamId: 't1',
  streamVersion: sequence, type: 'agent.run-done', payload: {}, occurredAt: sequence, commandId: null, causationEventId: null,
  correlationId: null, actor: null })

function host(head: number, startCursor: number, pageLimit = 1, maxPages = 40) {
  let cursor = startCursor
  const deps = {
    pageLimit, maxPages,
    readSince: async ({ since, limit }: { since: number; limit?: number }): Promise<ReadSinceResult> => {
      const events: SpineEvent[] = []
      for (let seq = since + 1; seq <= head && events.length < (limit ?? Infinity); seq++) events.push(ev(seq))
      return { events, hasMore: since + events.length < head, snapshotRequired: false }
    },
    loadCursor: () => cursor,
    saveCursor: (sequence: number) => { cursor = sequence },
  }
  return { deps, cursorNow: () => cursor }
}

// A host whose history is longer than maxPages × pageLimit (41 > 40 × 1).
const fresh = host(41, 0)
assert.equal(await catchUpFromSpine(fresh.deps), null, 'the baseline is silent')
assert.equal(fresh.cursorNow(), 41, 'the baseline cursor reaches the head, not a partial page cap')
assert.equal(await catchUpFromSpine(fresh.deps), null, 'old history is not reported as news on the next catch-up')
assert.equal(fresh.cursorNow(), 41)

const away = host(100, 10)
const missed = await catchUpFromSpine(away.deps)
assert.equal(missed?.toSequence, 50, 'a real catch-up still stops at maxPages')
assert.equal(missed?.eventCount, 40)
assert.equal(missed?.summary, 'While disconnected: 40 runs finished.')

let calls = 0
const stuck = { pageLimit: 1, loadCursor: () => 0, saveCursor: () => {},
  readSince: async (): Promise<ReadSinceResult> => { calls++; return { events: [ev(0)], hasMore: true, snapshotRequired: false } } }
assert.equal(await catchUpFromSpine(stuck), null)
assert.equal(calls, 1, 'a baseline page that does not advance the cursor stops paging')
console.log('PASS spine-projector: a first-run baseline pages to the head')
