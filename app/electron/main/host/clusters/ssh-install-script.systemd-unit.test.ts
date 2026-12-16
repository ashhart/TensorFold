import assert from 'node:assert/strict'
import vm from 'node:vm'
import path from 'node:path'
import { constants } from 'node:fs'
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { SSH_INSTALL_PROGRAM } from './ssh-install-script'

// Runs the real remote install program on Linux against an in-memory fs and returns the written systemd unit.
function installUnit(home: string): string {
  const uid = 1001
  const files = new Map<string, { directory: boolean; mode: number; data: Buffer }>([[home, { directory: true, mode: 0o755, data: Buffer.alloc(0) }]])
  const fds = new Map<number, string>()
  let nextFd = 1
  const fs = {
    constants,
    lstatSync(file: string) {
      const entry = files.get(file)
      if (!entry) throw Object.assign(new Error('Synthetic missing file'), { code: 'ENOENT' })
      return { mode: entry.mode, uid, size: entry.data.length, isDirectory: () => entry.directory, isFile: () => !entry.directory, isSymbolicLink: () => false }
    },
    existsSync: (file: string) => files.has(file),
    mkdirSync(file: string, { mode }: { mode: number }) { files.set(file, { directory: true, mode, data: Buffer.alloc(0) }) },
    openSync(file: string, _flags: number, mode: number) { files.set(file, { directory: false, mode, data: Buffer.alloc(0) }); fds.set(nextFd, file); return nextFd++ },
    writeFileSync(fd: number, data: string | Buffer) { files.get(fds.get(fd)!)!.data = Buffer.from(data) },
    fsyncSync() {},
    closeSync(fd: number) { fds.delete(fd) },
  }
  const commands: string[][] = []
  const modules: Record<string, unknown> = {
    'node:fs': fs, 'node:path': path, 'node:crypto': { createHash },
    'node:os': { homedir: () => home, platform: () => 'linux' },
    'node:child_process': { execFileSync: (_file: string, args: string[]) => { commands.push(Array.from(args)); return Buffer.alloc(0) } },
  }
  const stdin = new EventEmitter(), stdout: string[] = []
  const process = { stdin, stdout: { write: (value: string) => stdout.push(value) }, stderr: { write() {} }, getuid: () => uid, execPath: '/synthetic/bin/node', exitCode: 0, exit() { throw new Error('exit') } }
  new vm.Script(SSH_INSTALL_PROGRAM).runInNewContext({ require: (name: string) => modules[name], process, Buffer })
  const bundle = Buffer.from('module.exports={synthetic:true}')
  const payload = { schema: 1, home, uid, platform: 'linux', nodePath: '/synthetic/bin/node', enginePath: '/synthetic/bin/tensorfold-native', port: 8766, commandId: 'synthetic-command-0001', bundleSha256: createHash('sha256').update(bundle).digest('hex'), bundle: bundle.toString('base64') }
  stdin.emit('data', Buffer.from(JSON.stringify(payload))); stdin.emit('end')
  assert.equal(process.exitCode, 0)
  assert.equal(JSON.parse(stdout.join('')).started, true)
  assert.deepEqual(commands.at(-1), ['--user', 'enable', '--now', 'tensorfold-cluster.service'])
  return files.get(path.join(home, '.config', 'systemd', 'user', 'tensorfold-cluster.service'))!.data.toString()
}
const setting = (unit: string, key: string) => unit.split('\n').filter(line => line.startsWith(`${key}=`)).map(line => line.slice(key.length + 1))

// systemd takes WorkingDirectory= as one literal absolute path; a quoted value is a fatal unit error.
const plain = installUnit('/srv/synthetic')
assert.deepEqual(setting(plain, 'WorkingDirectory'), ['/srv/synthetic/.local/share/tensorfold-cluster'])
assert.deepEqual(setting(plain, 'ExecStart'), ['"/synthetic/bin/node" "/srv/synthetic/.local/share/tensorfold-cluster/cluster-node.js" "--config" "/srv/synthetic/.local/share/tensorfold-cluster/config.json"'])

// Spaces stay literal and a percent sign is escaped as a systemd specifier, still without quotes.
const unusual = installUnit('/srv/Synthetic User 100%')
assert.deepEqual(setting(unusual, 'WorkingDirectory'), ['/srv/Synthetic User 100%%/.local/share/tensorfold-cluster'])
assert.ok(setting(unusual, 'WorkingDirectory').every(value => path.posix.isAbsolute(value) && !value.includes('"')))

console.log('PASS Linux cluster install: the systemd unit writes an unquoted absolute WorkingDirectory= with escaped specifiers')
