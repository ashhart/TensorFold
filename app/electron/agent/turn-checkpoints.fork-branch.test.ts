import assert from 'node:assert/strict'
import { captureConversationCheckpoint, sequentialIdFactory, type CheckpointDeps } from './conversation-checkpoints'
import { TurnCheckpointLedger } from './turn-checkpoints'

const deps: CheckpointDeps = { clock: { now: () => 1_000 }, newId: sequentialIdFactory('cvk') }
const snapshot = (content: string) => captureConversationCheckpoint(deps, { apiMessages: [{ role: 'user', content }], timeline: [] })

const ledger = new TurnCheckpointLedger(deps)
ledger.record({ threadId: 'th1', turn: 1, conversation: snapshot('one'), fileRef: 'ref-1' })
ledger.record({ threadId: 'th1', turn: 2, conversation: snapshot('two'), fileRef: 'ref-2' })

const first = ledger.forkFrom(2)
const second = ledger.forkFrom(2)
const third = ledger.forkFrom(1)
assert.deepEqual([first.branch, second.branch, third.branch], ['fork-1', 'fork-2', 'fork-3'], 'every fork gets its own branch')
assert.equal(ledger.forkFrom(1, { branch: 'try-sqlite' }).branch, 'try-sqlite', 'an explicit branch is kept')

const blob = JSON.parse(JSON.stringify(ledger.serialize({ maxTurns: 1 })))
assert.deepEqual(blob.forks, ['fork-1', 'fork-2', 'fork-3', 'try-sqlite'])
const revived = TurnCheckpointLedger.restore(blob, { clock: deps.clock, newId: sequentialIdFactory('fresh') })
assert.equal(revived.forkFrom(2).branch, 'fork-4', 'a restored ledger does not reuse a branch handed out before the restart')

const legacy = TurnCheckpointLedger.restore({ version: 1, entries: blob.entries, forks: ['fork-1', 7, ''] })
assert.equal(legacy.forkFrom(2).branch, 'fork-2', 'non-string fork names are ignored')
const fresh = new TurnCheckpointLedger(deps)
fresh.record({ threadId: 'th2', turn: 1, conversation: snapshot('solo') })
assert.equal('forks' in fresh.serialize(), false, 'a ledger that never forked serializes as before')
