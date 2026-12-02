import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { LocalBackend } from './workspace-backend'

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
} finally {
  await fs.rm(root, { recursive: true, force: true })
  await fs.rm(outside, { recursive: true, force: true })
}
console.log('workspace listing and stat canonical path tests passed')
