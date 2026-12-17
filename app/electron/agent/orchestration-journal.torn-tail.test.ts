import assert from 'node:assert/strict'
import {
  appendJournalEvent,
  readJournal,
  journalPathFor,
  _resetOrchestrationJournalState,
  type OrchestrationJournalFsDeps,
} from './orchestration-journal'

const files = new Map<string, string>()
const fs: OrchestrationJournalFsDeps = {
  async mkdir() { return undefined },
  async appendFile(file, data) { files.set(file, (files.get(file) ?? '') + data) },
  async readFile(file) {
    const raw = files.get(file)
    if (raw === undefined) throw new Error('ENOENT')
    return raw
  },
}

// After a restart, an append onto a journal whose last line was cut short by a crash must stay readable.
_resetOrchestrationJournalState()
const created = JSON.stringify({ seq: 1, type: 'created', actor: 'system', ts: 1 })
files.set(journalPathFor('/srv/journals', 'm1'), `${created}\n{"seq":2,"type":"sta`)
assert.deepEqual(await appendJournalEvent('/srv/journals', 'm1', { type: 'started', actor: 'system', ts: 5 }, fs), { seq: 2 })
assert.deepEqual(await appendJournalEvent('/srv/journals', 'm1', { type: 'completed', actor: 'agent', ts: 6 }, fs), { seq: 3 })
assert.deepEqual((await readJournal('/srv/journals', 'm1', fs)).map((e) => `${e.seq}:${e.type}`), ['1:created', '2:started', '3:completed'])

// A journal that ends cleanly gets no blank line.
_resetOrchestrationJournalState()
files.set(journalPathFor('/srv/journals', 'm2'), `${created}\n`)
await appendJournalEvent('/srv/journals', 'm2', { type: 'started', actor: 'system', ts: 5 }, fs)
assert.equal(files.get(journalPathFor('/srv/journals', 'm2')), `${created}\n${JSON.stringify({ seq: 2, type: 'started', actor: 'system', ts: 5 })}\n`)
console.log('orchestration-journal: an append after a torn last line starts on its own line')
