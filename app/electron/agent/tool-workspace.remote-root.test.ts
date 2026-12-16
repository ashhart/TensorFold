import assert from 'node:assert/strict'
import { relWorkspace, resolveWorkspacePath, safeResolveRemote, workspaceBackend } from './tool-workspace'
import { SshBackend, type SshBackendSession } from './workspace-backend'
import type { SshSftpLike } from './ssh-connection'

assert.equal(safeResolveRemote('/', 'etc/hosts'), '/etc/hosts')
assert.equal(safeResolveRemote('/', 'srv/app/../logs/a.txt'), '/srv/logs/a.txt')
assert.equal(safeResolveRemote('/', undefined), '/')
assert.equal(safeResolveRemote('/', '../..'), '/')

const ctx = { cwd: '/', workspace: { kind: 'ssh' as const, path: '/', hostId: 'host' } }
const target = resolveWorkspacePath(ctx, 'var/log/syslog')
assert.equal(target, '/var/log/syslog')
assert.equal(relWorkspace(ctx, target), 'var/log/syslog')

assert.equal(safeResolveRemote('/srv/app/', 'src/a.ts'), '/srv/app/src/a.ts')
assert.throws(() => safeResolveRemote('/srv/app', '../app-other/x'), /escapes the workspace/)
assert.throws(() => safeResolveRemote('/srv/app', '/etc/hosts'), /escapes the workspace/)

function remote(root: string, canonical = (value: string) => `${value}\n`) {
  const probes: Array<{ path: string; stdout: string }> = []
  const operations: string[] = []
  const sftp: SshSftpLike = {
    async readdir(dir) {
      operations.push(`list ${dir}`)
      return [{ filename: 'readme.txt', attrs: { mode: 0o100644, size: 5, mtime: 1 } }]
    },
    async readFile(file) { operations.push(`read ${file}`); return Buffer.from('hello') },
    async stat(file) {
      operations.push(`stat ${file}`)
      if (file.includes('/.git')) throw new Error('ENOENT')
      return { isDirectory: false, isFile: true, mode: 0o100644, size: 5, mtime: 1 }
    },
    async writeFile() { throw new Error('Unexpected write') },
    async mkdir() { throw new Error('Unexpected mkdir') },
    async unlink() { throw new Error('Unexpected unlink') },
    async rename() { throw new Error('Unexpected rename') },
  }
  const session: SshBackendSession = {
    async exec(command) {
      const match = /^realpath -m -- '([^']*)' 2>\/dev\/null/.exec(command)
      assert.ok(match, command)
      const stdout = canonical(match[1])
      probes.push({ path: match[1], stdout })
      return { code: 0, stdout, stderr: '' }
    },
    async sftp() { operations.push('sftp'); return sftp },
  }
  return { backend: new SshBackend(root, session), probes, operations }
}

const rooted = remote('/')
const backend = workspaceBackend({ ...ctx, backend: rooted.backend })
assert.equal(backend, rooted.backend)
const entries = [{ name: 'readme.txt', isDirectory: false, isFile: true, size: 5 }]
assert.deepEqual(await backend.readdir(resolveWorkspacePath(ctx, undefined)), entries)
assert.deepEqual(await backend.readdir(resolveWorkspacePath(ctx, 'srv')), entries)
assert.equal(await backend.readFile(resolveWorkspacePath(ctx, 'srv/readme.txt')), 'hello')
assert.ok(rooted.probes.some((probe) => probe.path === '/' && probe.stdout === '/\n'))
assert.ok(rooted.operations.includes('list /'))
assert.ok(rooted.operations.includes('read /srv/readme.txt'))

for (const rejected of ['', '\n', ' \t\n', '/__vontra_reject__']) {
  const unresolved = remote('/', (value) => value === '/' ? rejected : `${value}\n`)
  await assert.rejects(unresolved.backend.readdir('/srv'), /workspace root could not be canonicalized/)
  await assert.rejects(unresolved.backend.readFile('/srv/readme.txt'), /workspace root could not be canonicalized/)
  assert.deepEqual(unresolved.operations, [])
}
for (const rejected of ['', '\n', '/__vontra_reject__']) {
  const unresolved = remote('/', (value) => value === '/srv' ? rejected : `${value}\n`)
  await assert.rejects(unresolved.backend.readdir('/srv'), /escapes the workspace/)
  assert.deepEqual(unresolved.operations, [])
}

let attempts = 0
const retry = remote('/', (value) => value === '/' && attempts++ === 0 ? '\n' : `${value}\n`)
await assert.rejects(retry.backend.readdir('/srv'), /workspace root could not be canonicalized/)
assert.deepEqual(retry.operations, [])
assert.deepEqual(await retry.backend.readdir('/srv'), entries)

const nested = remote('/srv/app/', (value) => {
  if (value === '/srv/app/') return '/srv/app///\n'
  if (value === '/srv/app/link') return '/srv/app-other\n'
  return `${value}\n`
})
assert.deepEqual(await nested.backend.readdir('/srv/app'), entries)
assert.deepEqual(await nested.backend.readdir('/srv/app/src'), entries)
assert.equal(await nested.backend.readFile('/srv/app/readme.txt'), 'hello')
const beforeReject = [...nested.operations]
await assert.rejects(nested.backend.readdir('/srv/app/link'), /escapes the workspace/)
await assert.rejects(nested.backend.readFile('/srv/app-other/readme.txt'), /escapes the workspace/)
assert.deepEqual(nested.operations, beforeReject)
console.log('remote workspace at /: ok')
