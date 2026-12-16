import assert from 'node:assert/strict'
import { SshBackend, type SshBackendSession } from './workspace-backend'
import type { SshSftpLike } from './ssh-connection'

const files = new Map<string, string>([
  ['/srv/app/src/index.ts', 'export {}'],
  ['/srv/app/.ssh/id_ed25519', 'private key'],
  ['/srv/app/.env', 'TOKEN=1'],
])
const sftp: SshSftpLike = {
  async readFile(p) { const f = files.get(p); if (f == null) throw new Error('ENOENT'); return Buffer.from(f) },
  async writeFile(p, data) { files.set(p, String(data)) },
  async readdir(p) {
    const names = new Set([...files.keys()].filter((k) => k.startsWith(`${p}/`)).map((k) => k.slice(p.length + 1).split('/')[0]))
    return [...names].map((filename) => ({ filename, attrs: { mode: 0o100644, size: 1, mtime: 1 } }))
  },
  async stat(p) {
    if (files.has(p)) return { isDirectory: false, isFile: true, mode: 0o100644, size: files.get(p)!.length, mtime: 1 }
    throw new Error('ENOENT')
  },
  async mkdir() {}, async unlink() {}, async rename() {},
}
const session: SshBackendSession = {
  async exec(command) {
    const m = /^realpath -m -- '(.*?)' 2>\/dev\/null/.exec(command)
    return { code: 0, stdout: m ? `${m[1]}\n` : '', stderr: '' }
  },
  async sftp() { return sftp },
}
const backend = new SshBackend('/srv/app', session)

await assert.rejects(backend.readdir('/srv/app/.ssh'), /safety policy: refuses reading credential directories/, 'list_dir .ssh is refused')
await assert.rejects(backend.stat('/srv/app/.ssh/id_ed25519'), /safety policy/, 'stat of a private key is refused')
await assert.rejects(backend.stat('/srv/app/.env'), /safety policy/)
assert.deepEqual((await backend.readdir('/srv/app/src')).map((e) => e.name), ['index.ts'], 'ordinary folders still list')
assert.equal((await backend.stat('/srv/app/src/index.ts')).size, 9)

assert.equal(await backend.exists('/srv/app/.env'), true, 'existence checks still see read-blocked files')
await assert.rejects(backend.writeFile('/srv/app/.env', 'TOKEN=2', { ifExists: 'error' }), /already exists/)
assert.equal(files.get('/srv/app/.env'), 'TOKEN=1')
assert.equal(await backend.exists('/srv/app/missing.txt'), false)
console.log('workspace-backend SSH read policy: ok')
