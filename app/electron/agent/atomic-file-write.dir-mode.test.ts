import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { atomicWriteWorkspaceFile } from './atomic-file-write'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'vontra-atomic-dir-mode-'))
const previous = process.umask(0o022)
try {
  const target = path.join(root, 'src', 'feature', 'index.ts')
  await atomicWriteWorkspaceFile(root, target, 'export {}\n')
  assert.equal(await fs.readFile(target, 'utf8'), 'export {}\n')
  for (const dir of [path.join(root, 'src'), path.join(root, 'src', 'feature')]) {
    assert.equal((await fs.stat(dir)).mode & 0o777, 0o755, `${dir} follows the umask like mkdir -p`)
  }
  assert.equal((await fs.stat(target)).mode & 0o777, 0o644, 'the new file follows the same umask')
  assert.deepEqual((await fs.readdir(path.join(root, 'src'))).sort(), ['feature'], 'no temporary folder is left behind')
} finally {
  process.umask(previous)
  await fs.rm(root, { recursive: true, force: true })
}
console.log('atomic-file-write dir mode: ok')
