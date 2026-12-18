import assert from 'node:assert/strict'
import { createObserverHub, observerEventForAgentEvent, sanitizeObserverPayload } from './observer-hooks'
import type { AgentEvent } from './types'

const lone = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const split = `${'a'.repeat(299)}\u{1F680} failed`
const fits = `${'a'.repeat(298)}\u{1F680} failed`

const clean = sanitizeObserverPayload({ message: split, nested: { note: split }, list: [split] })
assert.equal(clean.message, `${'a'.repeat(299)}…`)
assert.deepEqual(clean.nested, { note: `${'a'.repeat(299)}…` })
assert.deepEqual(clean.list, [`${'a'.repeat(299)}…`])
assert.equal(sanitizeObserverPayload({ message: fits }).message, `${'a'.repeat(298)}\u{1F680}…`)
assert.equal(sanitizeObserverPayload({ message: 'short \u{1F680}' }).message, 'short \u{1F680}')

const hub = createObserverHub({ now: () => 5 })
const seen: unknown[] = []
hub.register('probe', (event) => { seen.push(event.payload.message) })
const mapped = observerEventForAgentEvent({ runId: 'r1', threadId: 't1', type: 'error', message: split } as AgentEvent)
assert.ok(mapped)
hub.emit(mapped.kind, { payload: mapped.payload })
assert.equal(seen.length, 1)
assert.doesNotMatch(String(seen[0]), lone)
assert.doesNotMatch(JSON.stringify(hub.recent(1)), /\\ud83d/)
console.log('observer-hooks: the string cut keeps emoji whole')
