import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { projectMemorySourceSnapshots } from './project-memory-renderer'

const entry = (sourceRef: string) => ({ id: `m-${sourceRef}`, projectId: 'p', sourceType: 'file', sourceRef }) as any
const unverified = (sourceRef: string) => ({ sourceRef, exists: false, updatedAt: null })

const root = mkdtempSync(path.join(os.tmpdir(), 'vontra-memory-paths-'))
const previousCwd = process.cwd()
try {
  const project = path.join(root, 'project')
  mkdirSync(path.join(project, 'docs'), { recursive: true })
  writeFileSync(path.join(project, '..notes.md'), 'dot-dot prefixed name inside the project')
  writeFileSync(path.join(project, 'docs', '..draft.md'), 'nested dot-dot prefixed name')
  writeFileSync(path.join(project, 'README.md'), 'regular file')
  writeFileSync(path.join(root, 'outside.md'), 'sibling of the project folder')

  // Names that merely begin with two dots are still files inside the project folder.
  const local = projectMemorySourceSnapshots({ id: 'p', cwd: project, workspace: null } as any,
    ['..notes.md', 'docs/..draft.md', 'README.md', '../outside.md', '..', path.join(root, 'outside.md')].map(entry))
  assert.equal(local['..notes.md'].exists, true)
  assert.equal(typeof local['..notes.md'].updatedAt, 'number')
  assert.equal(local['docs/..draft.md'].exists, true)
  assert.equal(local['README.md'].exists, true)
  assert.deepEqual(local['../outside.md'], unverified('../outside.md'))
  assert.deepEqual(local['..'], unverified('..'))
  assert.deepEqual(local[path.join(root, 'outside.md')], unverified(path.join(root, 'outside.md')))

  // A project without a folder must not resolve its sources against the app's own working folder.
  process.chdir(project)
  for (const cwd of ['', '   ']) {
    const folderless = projectMemorySourceSnapshots({ id: 'p', cwd, workspace: null } as any, [entry('README.md')])
    assert.deepEqual(folderless['README.md'], unverified('README.md'))
  }
} finally {
  process.chdir(previousCwd)
  rmSync(root, { recursive: true, force: true })
}

console.log('PASS project memory sources: dot-dot prefixed names stay inside, folderless projects stay unverified')
