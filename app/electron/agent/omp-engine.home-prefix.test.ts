import assert from 'node:assert/strict'
import { isSafeOmpSessionPath } from './omp-engine'

const saved = { home: process.env.HOME, vontra: process.env.VONTRA_HOME }
try {
  process.env.HOME = '/synthetic-root/al'
  delete process.env.VONTRA_HOME
  assert.equal(isSafeOmpSessionPath('/synthetic-root/al/.vontra/omp-sessions/s1.jsonl'), true)
  assert.equal(isSafeOmpSessionPath('/synthetic-root/al/notes/s2.jsonl'), true)
  assert.equal(isSafeOmpSessionPath('/synthetic-root/alice/.vontra/omp-sessions/s1.jsonl'), false, 'another user whose home shares the prefix')
  assert.equal(isSafeOmpSessionPath('/synthetic-root/al.backup/s1.jsonl'), false)
  process.env.VONTRA_HOME = '/synthetic-data/vontra'
  assert.equal(isSafeOmpSessionPath('/synthetic-data/vontra/omp-sessions/s1.jsonl'), true)
  assert.equal(isSafeOmpSessionPath('/synthetic-data/vontra-old/omp-sessions/s1.jsonl'), false, 'a sibling of the data folder')
  assert.equal(isSafeOmpSessionPath('/tmp/s3.jsonl'), true)
} finally {
  if (saved.home === undefined) delete process.env.HOME
  else process.env.HOME = saved.home
  if (saved.vontra === undefined) delete process.env.VONTRA_HOME
  else process.env.VONTRA_HOME = saved.vontra
}
console.log('PASS omp resume paths stay inside the home and data folders, not folders that share their prefix')
