// Run: node electron/store/write-infra.state-order.test.ts
import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import os from 'node:os'

const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-state-order-'))
process.env.VONTRA_HOME = profile
const { writeTensorFoldStudioStateJson, writeProtectedJson, readProtectedJson } = await import('./write-infra')
const read = (name: string) => readProtectedJson<unknown>(path.join(profile, 'state', name), null)
const errors: string[] = []
const originalError = console.error
console.error = (...args: unknown[]) => { errors.push(args.join(' ')) }

try {
  // Fresh install: a boot re-write of [] is issued first, then a save that already has a thread.
  await Promise.all([
    writeTensorFoldStudioStateJson(['state', 'threads.json'], []),
    writeTensorFoldStudioStateJson(['state', 'threads.json'], [{ id: 'thread-new' }]),
  ])
  assert.deepEqual(await read('threads.json'), [{ id: 'thread-new' }], 'the later populated save is not overwritten by the earlier empty one')

  await writeTensorFoldStudioStateJson(['state', 'jobs.json'], [])
  await Promise.all([
    writeTensorFoldStudioStateJson(['state', 'jobs.json'], []),
    writeProtectedJson(path.join(profile, 'state', 'jobs.json'), [{ id: 'job-new' }]),
  ])
  assert.deepEqual(await read('jobs.json'), [{ id: 'job-new' }], 'a collection save after the boot write over an empty file wins')

  await Promise.all([
    writeTensorFoldStudioStateJson(['state', 'rooms.json'], [{ id: 'room-one' }]),
    writeTensorFoldStudioStateJson(['state', 'rooms.json'], [{ id: 'room-two' }]),
  ])
  assert.deepEqual(await read('rooms.json'), [{ id: 'room-two' }], 'populated writes keep last-call-wins order')

  assert.equal(errors.length, 0)
  await writeTensorFoldStudioStateJson(['state', 'rooms.json'], [])
  assert.deepEqual(await read('rooms.json'), [{ id: 'room-two' }], 'an empty write still keeps a populated file')
  assert.equal(errors.length, 1)
  assert.match(errors[0], /Skipped overwriting .*rooms\.json with an empty collection/)

  await writeTensorFoldStudioStateJson(['state', 'missions.json'], [])
  assert.deepEqual(await read('missions.json'), [], 'an absent file still receives an empty collection')

  const outside = path.join(profile, 'outside')
  await fs.mkdir(outside)
  await fs.symlink(outside, path.join(profile, 'linked-state'))
  const { writeTensorFoldStudioJson } = await import('./write-infra')
  await assert.rejects(() => writeTensorFoldStudioJson(['linked-state', 'record.json'], { id: 'record' }), /symlinked state directory/)
  console.log('PASS write-infra: an empty boot state write keeps call order and still keeps populated files')
} finally {
  console.error = originalError
  await fs.rm(profile, { recursive: true, force: true })
}
