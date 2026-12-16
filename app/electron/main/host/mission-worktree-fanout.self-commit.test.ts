import assert from 'node:assert/strict'
import os from 'node:os'
import path from 'node:path'
import { promises as fs } from 'node:fs'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { createMissionAttemptWorktrees, integrateMissionAttemptWinner } from './mission-worktree-fanout'

const run = promisify(execFile)
const sandbox = await fs.mkdtemp(path.join(os.tmpdir(), 'vontra-mission-self-commit-'))
const root = path.join(sandbox, 'repo')
await fs.mkdir(root)
process.env.VONTRA_HOME = path.join(sandbox, 'vontra-home')
const git = async (cwd: string, ...args: string[]) => (await run('git', args, { cwd })).stdout.trim()

try {
  await git(root, 'init', '-b', 'main')
  await git(root, 'config', 'user.name', 'Test')
  await git(root, 'config', 'user.email', 'test@example.com')
  await fs.writeFile(path.join(root, 'base.txt'), 'base\n')
  await git(root, 'add', 'base.txt')
  await git(root, 'commit', '-m', 'base')

  // The winning attempt commits its own work, so its worktree status is clean when it is selected.
  const batch = await createMissionAttemptWorktrees(root, 'mission-self-commit', 1, 2)
  const winner = batch.attempts[1]
  await fs.writeFile(path.join(winner.cwd, 'winner.txt'), 'committed by the attempt\n')
  await git(winner.cwd, 'add', 'winner.txt')
  await git(winner.cwd, 'commit', '-m', 'attempt work')
  const attemptHead = await git(winner.cwd, 'rev-parse', 'HEAD')
  assert.equal(await git(winner.cwd, 'status', '--porcelain'), '')

  const integrated = await integrateMissionAttemptWinner(batch, winner.id, true)
  assert.equal(integrated.ok, true)
  assert.equal(integrated.merged, true)
  assert.equal(integrated.commit, attemptHead)
  assert.equal(await fs.readFile(path.join(root, 'winner.txt'), 'utf8'), 'committed by the attempt\n')
  assert.equal(await git(root, 'merge-base', '--is-ancestor', attemptHead, 'HEAD').then(() => true), true)

  // An attempt that changed nothing still merges nothing and leaves the base branch where it was.
  const before = await git(root, 'rev-parse', 'HEAD')
  const idle = await createMissionAttemptWorktrees(root, 'mission-idle', 2, 2)
  const selected = await integrateMissionAttemptWinner(idle, 'attempt-1', true)
  assert.equal(selected.ok, true)
  assert.equal(selected.merged, false)
  assert.equal(selected.commit, null)
  assert.equal(await git(root, 'rev-parse', 'HEAD'), before)

  console.log('PASS mission fan-out: a winner that committed its own work is merged, not deleted with its branch')
} finally {
  await fs.rm(sandbox, { recursive: true, force: true })
}
