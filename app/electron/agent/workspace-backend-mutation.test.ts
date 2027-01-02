import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { LocalBackend } from './workspace-backend'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'workspace-mutation-'))
const outside = await fs.mkdtemp(path.join(os.tmpdir(), 'workspace-mutation-outside-'))
const backend = new LocalBackend(root, async () => ({ code: 0, stdout: '', stderr: '' }))
const realRename = fs.rename
try {
  await fs.mkdir(path.join(root, 'inside'))
  await fs.writeFile(path.join(root, 'inside', 'source.txt'), 'inside')
  await fs.writeFile(path.join(outside, 'private.txt'), 'outside')
  const alias = path.join(root, 'alias')
  await fs.symlink(path.join(root, 'inside', 'source.txt'), alias)
  const target = path.join(root, 'renamed.txt')
  let swapped = false
  ;(fs as any).rename = async (from: any, to: any) => {
    if (!swapped) {
      swapped = true
      await fs.rm(alias)
      await fs.symlink(outside, alias)
    }
    return realRename(from, to)
  }
  const raced = await backend.rename(alias, target).then(() => null, (error) => error)
  assert.ok(raced, 'a symlink swap during rename is refused')
  assert.match(String(raced.message), /escapes the workspace|no longer resolves to the same file/)
  assert.equal(await fs.readFile(path.join(outside, 'private.txt'), 'utf8'), 'outside', 'the outside file is never renamed')
  assert.equal(await fs.readFile(target, 'utf8'), 'inside', 'the canonical in-workspace source was used')
  const removeAlias = path.join(root, 'remove-alias')
  await fs.symlink(target, removeAlias)
  await backend.remove(removeAlias)
  await assert.rejects(fs.stat(target), /ENOENT/, 'remove uses the canonical target and tolerates a dangling alias')
  const outsideAlias = path.join(root, 'outside-alias')
  await fs.symlink(path.join(outside, 'private.txt'), outsideAlias)
  await assert.rejects(backend.remove(outsideAlias), /escapes the workspace/)
  assert.equal(await fs.readFile(path.join(outside, 'private.txt'), 'utf8'), 'outside', 'remove never follows an outside symlink')
} finally {
  ;(fs as any).rename = realRename
  await fs.rm(root, { recursive: true, force: true })
  await fs.rm(outside, { recursive: true, force: true })
}
console.log('workspace-backend mutations use canonical paths and detect symlink swaps')
