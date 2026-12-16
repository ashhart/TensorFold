import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { _resetThreadJournalState, appendThreadEvent, journalPath, readThreadJournal } from './thread-journal'

const baseDir = await fs.mkdtemp(path.join(os.tmpdir(), 'thread-journal-torn-'))
try {
  const file = journalPath(baseDir, 't1')
  const intact = JSON.stringify({ seq: 1, ts: 1, event: { type: 'turn', n: 1 } })
  await fs.writeFile(file, `${intact}\n{"seq":2,"ts":2,"event":{"type":"tu`, 'utf8')
  _resetThreadJournalState()

  assert.deepEqual(await appendThreadEvent(baseDir, 't1', { type: 'turn', n: 3 }), { seq: 2 })
  assert.deepEqual(await appendThreadEvent(baseDir, 't1', { type: 'turn', n: 4 }), { seq: 3 })
  const entries = await readThreadJournal(baseDir, 't1')
  assert.deepEqual(entries.map((entry) => [entry.seq, (entry.event as { n: number }).n]), [[1, 1], [2, 3], [3, 4]],
    'the first append after a torn tail starts on its own line')

  await fs.writeFile(journalPath(baseDir, 't2'), `${intact}\n`, 'utf8')
  _resetThreadJournalState()
  await appendThreadEvent(baseDir, 't2', { type: 'turn', n: 2 })
  assert.doesNotMatch(await fs.readFile(journalPath(baseDir, 't2'), 'utf8'), /\n\n/, 'an intact journal gets no blank line')
} finally {
  _resetThreadJournalState()
  await fs.rm(baseDir, { recursive: true, force: true })
}
console.log('thread journal torn-tail tests passed')
