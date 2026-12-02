import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { inspectFailure, LocalBackend, WORKSPACE_PATH_CHANGED } from './workspace-backend'

// list_dir and save_artifact's probe call readdir and stat after resolving; the backend re-checks at the call.
const root = await fs.mkdtemp(path.join(os.tmpdir(), 'studio-listing-'))
const outside = await fs.mkdtemp(path.join(os.tmpdir(), 'studio-listing-outside-'))
const backend = new LocalBackend(root, async () => ({ code: 0, stdout: '', stderr: '' }))
try {
  await fs.mkdir(path.join(root, 'inside'))
  await fs.writeFile(path.join(root, 'inside', 'a.txt'), 'abc')
  await fs.writeFile(path.join(outside, 'private-name.txt'), 'outside the workspace')
  await fs.symlink('inside', path.join(root, 'alias'))
  // The state a swap leaves behind: the resolved names are now links out of the workspace.
  await fs.symlink(outside, path.join(root, 'escape'))
  await fs.symlink(path.join(outside, 'private-name.txt'), path.join(root, 'escape.txt'))

  assert.deepEqual((await backend.readdir(path.join(root, 'inside'))).map((e) => e.name), ['a.txt'])
  assert.deepEqual((await backend.readdir(path.join(root, 'alias'))).map((e) => e.name), ['a.txt'], 'a link inside the workspace still lists')
  const info = await backend.stat(path.join(root, 'inside', 'a.txt'))
  assert.equal(info.isFile, true)
  assert.equal(info.size, 3)
  assert.equal((await backend.stat(path.join(root, 'alias', 'a.txt'))).size, 3, 'a link inside the workspace still stats')

  await assert.rejects(() => backend.readdir(path.join(root, 'escape')), /escapes the workspace/, 'main: listed the outside directory')
  await assert.rejects(() => backend.stat(path.join(root, 'escape.txt')), /escapes the workspace/, 'main: returned the outside file\'s size')
  await assert.rejects(() => backend.stat(path.join(root, 'escape', 'private-name.txt')), /escapes the workspace/)

  // A swap between stat's resolve and its re-check: canonicalWorkspacePath lstats the path once, then canonicalStat
  // lstats the resolved path; right after that second call the file becomes a link to another in-workspace file.
  const swapped = path.join(root, 'inside', 'swapped.txt')
  await fs.writeFile(swapped, 'first')
  await fs.writeFile(path.join(root, 'inside', 'other.txt'), 'another file')
  const realLstat = fs.lstat
  let calls = 0
  ;(fs as any).lstat = async (p: Parameters<typeof fs.lstat>[0], ...rest: any[]) => {
    const out = await (realLstat as any).call(fs, p, ...rest)
    if (path.basename(String(p)) === 'swapped.txt' && ++calls === 2) { // by name: the second is the resolved path
      await fs.rm(swapped)
      await fs.symlink('other.txt', swapped)
    }
    return out
  }
  let raced: any = null
  try {
    raced = await backend.stat(swapped).then(() => null, (error) => error)
  } finally {
    ;(fs as any).lstat = realLstat
  }
  assert.equal(calls >= 2, true, 'the swap ran inside the stat')
  assert.equal(raced?.code, WORKSPACE_PATH_CHANGED, 'the PR head threw an unnamed error')
  assert.match(String(raced?.message), /no longer resolves to the same file/)
  // save_artifact's reply: a raced swap is a changed path, anything else is still a missing file
  assert.deepEqual(inspectFailure('inside/swapped.txt', raced), {
    ok: false, output: 'Cannot inspect inside/swapped.txt — the path changed while it was being inspected; retry with the path as it is now.', meta: 'path_changed',
  })
  assert.equal(inspectFailure('inside/gone.txt', await backend.stat(path.join(root, 'inside', 'gone.txt')).then(() => null, (e) => e)).meta, 'missing')
} finally {
  await fs.rm(root, { recursive: true, force: true })
  await fs.rm(outside, { recursive: true, force: true })
}
console.log('workspace listing and stat canonical path tests passed')
