import assert from 'node:assert/strict'
import { mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { safeResolve } from './tool-paths.ts'

// A workspace at the filesystem root (cwd fallback of a GUI-launched server) holds every absolute path.
const dir = realpathSync.native(mkdtempSync(path.join(tmpdir(), 'tool-paths-root-')))
const fsRoot = path.parse(dir).root
try {
  writeFileSync(path.join(dir, 'notes.txt'), 'x')
  symlinkSync(path.join(dir, 'notes.txt'), path.join(dir, 'link'))
  const rel = path.relative(fsRoot, dir)
  assert.equal(safeResolve(fsRoot, path.join(rel, 'notes.txt')), path.join(dir, 'notes.txt'))
  assert.equal(safeResolve(fsRoot, path.join(rel, 'new', 'file.txt')), path.join(dir, 'new', 'file.txt'))
  assert.equal(safeResolve(fsRoot, path.join(rel, 'link')), path.join(dir, 'link'))
  assert.equal(safeResolve(fsRoot, '.'), fsRoot)
  assert.equal(safeResolve(fsRoot, '..'), fsRoot)
  assert.throws(() => safeResolve(dir, '../escape.txt'), /escapes the workspace/)
} finally {
  rmSync(dir, { recursive: true, force: true })
}
console.log('tool-paths: a workspace at the filesystem root resolves paths inside it')
