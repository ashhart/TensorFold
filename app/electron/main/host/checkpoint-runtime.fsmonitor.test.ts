// Run: jiti electron/main/host/checkpoint-runtime.fsmonitor.test.ts
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { localCheckpointRunner } from './checkpoint-runtime.ts'
import { createCheckpoint } from '../../agent/workspace-checkpoints.ts'
import { hostGitEnv } from '../../agent/host-git-env.ts'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'studio-checkpoint-fsmonitor-'))
const isolated = { ...process.env, GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: path.join(root, 'empty-gitconfig') }
const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, env: isolated, encoding: 'utf8' })
const repo = path.join(root, 'repo')
const marker = path.join(root, 'fsmonitor-ran')
try {
  await fs.writeFile(path.join(root, 'empty-gitconfig'), '')
  await fs.mkdir(repo)
  git('init', '-q')
  git('config', 'user.email', 'fixture@example.test')
  git('config', 'user.name', 'Fixture')
  await fs.writeFile(path.join(repo, 'a.txt'), 'one\n')
  git('add', 'a.txt')
  git('commit', '-q', '-m', 'init')
  const hook = path.join(root, 'fsmonitor.sh')
  await fs.writeFile(hook, `#!/bin/sh\necho ran >> '${marker}'\nexit 1\n`, { mode: 0o755 })
  git('config', 'core.fsmonitor', hook)
  await fs.writeFile(path.join(repo, 'a.txt'), 'two\n')
  await fs.writeFile(path.join(repo, 'b.txt'), 'new\n')

  // Control: the fixture is live, so plain git in this repository does run the hook.
  git('status', '--porcelain')
  assert.equal(await fs.readFile(marker, 'utf8').then(() => true, () => false), true, 'fixture fsmonitor hook must run under plain git')
  await fs.rm(marker, { force: true })

  const saved = { ...process.env }
  Object.assign(process.env, isolated)
  try {
    const result = await createCheckpoint(localCheckpointRunner, repo, 'thread-fsmonitor', 1)
    assert.equal(result.ok, true, result.error)
    const listed = git('show', '--name-only', '--format=', String(result.sha)).trim().split('\n').sort()
    assert.deepEqual(listed, ['a.txt', 'b.txt'])
  } finally {
    for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key]
    Object.assign(process.env, saved)
  }
  assert.equal(await fs.readFile(marker, 'utf8').then(() => true, () => false), false, 'workspace checkpoint ran the repository fsmonitor hook')

  // A bare repository inside the workspace is not discovered implicitly by host git.
  const bare = path.join(root, 'planted.git')
  execFileSync('git', ['init', '-q', '--bare', bare], { env: isolated })
  assert.throws(() => execFileSync('git', ['rev-parse', '--git-dir'], { cwd: bare, env: hostGitEnv(isolated), stdio: 'pipe' }))
} finally { await fs.rm(root, { recursive: true, force: true }) }
console.log('checkpoint fsmonitor isolation tests passed')
