import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(new URL('./room-worktree.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true } }).outputText
const git = (cwd: string, ...args: string[]) => execFileSync('git', args, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim()
const commands: string[] = []
const inspectGitRepository = async (cwd: string) => {
  const topLevel = git(cwd, 'rev-parse', '--show-toplevel')
  return { cwd: path.resolve(cwd), exists: true, insideWorkTree: true, topLevel, branch: null, hasCommits: true }
}
const modules: Record<string, unknown> = {
  '../../agent/security': { auditPreview: (value: string) => value },
  '../../store': { safeSegment: (value: string) => value, vontraPath: (...parts: string[]) => path.join('/synthetic-root', ...parts), writeTensorFoldStudioProtectedJson: async () => {} },
  './audit': { auditEvent: async () => {} },
  './workspace': { inspectGitRepository, qq: (value: string) => JSON.stringify(value), sh: async () => '', shStrict: async (command: string) => { commands.push(command) } },
}
const nodeRequire = createRequire(import.meta.url)
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? nodeRequire(id), loaded, loaded.exports)

const tmp = mkdtempSync(path.join(os.tmpdir(), 'room-worktree-'))
try {
  // The room data lives inside an enclosing repository, like a home folder tracked in Git.
  const outer = path.join(tmp, 'outer')
  mkdirSync(outer)
  git(outer, 'init', '-q')
  const project = { id: 'project-1234567', name: 'Project', cwd: path.join(tmp, 'project') }
  mkdirSync(project.cwd)
  git(project.cwd, 'init', '-q')
  const roomAt = (name: string) => ({ id: `${name}-1234567`, name, createdAt: 0, rootCwd: path.join(outer, 'rooms', name) })

  const empty = roomAt('empty')
  mkdirSync(path.join(empty.rootCwd, 'code'), { recursive: true })
  assert.equal(await loaded.exports.ensureRoomWorktree(project, empty), path.join(empty.rootCwd, 'code'))
  assert.equal(commands.length, 1, 'an empty code folder inside another repository gets a real worktree')
  assert.match(commands[0], /worktree add -b "vontra\/room-empty-12" ".*code" HEAD/)

  const occupied = roomAt('occupied')
  mkdirSync(path.join(occupied.rootCwd, 'code'), { recursive: true })
  writeFileSync(path.join(occupied.rootCwd, 'code', 'notes.txt'), 'x')
  await assert.rejects(loaded.exports.ensureRoomWorktree(project, occupied), /already occupied/, 'a used folder is not taken for a worktree')
  assert.equal(commands.length, 1)

  const existing = roomAt('existing')
  mkdirSync(path.join(existing.rootCwd, 'code'), { recursive: true })
  git(path.join(existing.rootCwd, 'code'), 'init', '-q')
  assert.equal(await loaded.exports.ensureRoomWorktree(project, existing), path.join(existing.rootCwd, 'code'))
  assert.equal(commands.length, 1, 'a folder that is its own repository root is reused')
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
console.log('PASS ensureRoomWorktree reuses only a repository root, not a folder inside an enclosing repository')
