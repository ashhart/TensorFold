// Run: node electron/main/host/room-merge.non-conflict.test.ts
import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { localRoomMergeRunner as runner, mergeRoomWorktreeBranches } from './room-merge'

async function git(cwd: string, cmd: string): Promise<string> {
  const r = await runner.exec(`git ${cmd}`, { cwd })
  assert.equal(r.code, 0, `git ${cmd} failed: ${r.stderr || r.stdout}`)
  return r.stdout.trim()
}

const root = await mkdtemp(path.join(tmpdir(), 'vontra-room-merge-error-'))
try {
  await git(root, 'init -b main')
  await git(root, 'config user.name "TensorFold Studio Test"')
  await git(root, 'config user.email "vontra-test@local"')
  await writeFile(path.join(root, 'base.txt'), 'base\n', 'utf8')
  await git(root, 'add base.txt')
  await git(root, 'commit -m initial')
  await git(root, 'checkout -b vontra/room-aaaa1111')
  await writeFile(path.join(root, 'room.txt'), 'from room\n', 'utf8')
  await git(root, 'add room.txt')
  await git(root, `commit -m 'room work'`)
  await git(root, 'checkout main')

  // The second branch was never created, so git refuses before any merge starts: there is nothing to resolve.
  const result = await mergeRoomWorktreeBranches(runner, root, 'main', ['vontra/room-aaaa1111', 'vontra/room-bbbb2222', 'vontra/room-cccc3333'])
  assert.equal(result.status, 'error', 'a merge git refused outright is not reported as a conflict')
  assert.equal(result.ok, false)
  assert.equal(result.conflict, null, 'no conflict ticket is drafted for a merge that never conflicted')
  assert.deepEqual(result.merged, ['vontra/room-aaaa1111'])
  assert.deepEqual(result.remaining, ['vontra/room-bbbb2222', 'vontra/room-cccc3333'])
  assert.match(result.message, /vontra\/room-bbbb2222/)
  const prefix = 'Could not merge vontra/room-bbbb2222 into main: '
  assert.ok(result.message.startsWith(prefix) && result.message.length > prefix.length, 'the message carries git\'s own reason')
  assert.doesNotMatch(result.message, /conflict/i)
  assert.equal((await runner.exec('git rev-parse -q --verify MERGE_HEAD', { cwd: root })).code !== 0, true)
  assert.equal(await git(root, 'status --porcelain'), '')
  console.log('PASS room merge: a branch git cannot merge is an error with git\'s reason, not a conflict')
} finally { await rm(root, { recursive: true, force: true }) }
