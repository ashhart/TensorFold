import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdtempSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { Thread } from '../agent/types'
import { closeSessionSearchIndexes, searchSessionIndex, selectSessionSearchCandidates, syncSessionSearchIndex } from './session-search-index'

const root = mkdtempSync(path.join(os.tmpdir(), 'tensorfold-search-visible-cap-'))
const blind = (token: string) => createHash('sha256').update(`synthetic-visible-cap-key:${token}`).digest('hex')
const thread = (id: string, text: string, updatedAt: number): Thread => ({ id, title: `Synthetic ${id}`, kind: 'chat', cwd: '', providerId: null,
  model: null, createdAt: 1, updatedAt, status: 'idle', apiMessages: [{ role: 'user', content: text }], timeline: [{ id: `${id}-body`, kind: 'user', text }] })
try {
  const file = path.join(root, 'synthetic.sqlite')
  const others = Array.from({ length: 205 }, (_, index) => thread(`other-${index}`, 'needle', 1_000 + index))
  const owner = thread('owner', `needle ${Array.from({ length: 300 }, (_, index) => `topic${index}`).join(' ')}`, 2)
  syncSessionSearchIndex(file, [...others, owner], blind)

  const result = searchSessionIndex(file, [owner], { query: 'needle' }, blind)
  assert.deepEqual(result.matches.map((match) => match.threadId), ['owner'], 'rows of threads the caller cannot search do not use up the cap')

  const narrowed = selectSessionSearchCandidates(file, [owner, ...others.slice(0, 3)], { query: 'needle' }, blind, 2, false)
  assert.equal(narrowed.threads.length, 2)
  assert.equal(narrowed.truncated, true, 'a cap reached among searchable threads is still disclosed')
  const covered = selectSessionSearchCandidates(file, [owner, ...others], { query: 'needle' }, blind)
  assert.equal(covered.threads.length, 200)
  assert.equal(covered.truncated, true)
  console.log('PASS session index: ranking is limited to searchable threads before the candidate cap')
} finally {
  closeSessionSearchIndexes()
  rmSync(root, { recursive: true, force: true })
}
