import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { SshManager, SSH_STATUS_CHANNEL } from './ssh'
import type { SshConnectionState, SshHost } from '../../agent/types'
import type { SshClientLike } from '../../agent/ssh-connection'

// A transport the test drives by hand: ready, error and close arrive only when the test emits them.
class ManualClient extends EventEmitter implements SshClientLike {
  ended = 0
  constructor(private readonly clients: ManualClient[]) { super() }
  connect() { this.clients.push(this) }
  exec(_command: string, _options: any, cb: (err: any, stream: any) => void) { cb(new Error('not connected'), undefined) }
  sftp(cb: (err: any, sftp: any) => void) { cb(new Error('not connected'), undefined) }
  end() { this.ended++ }
}
const host: SshHost = { id: 'host1', label: 'box', hostName: 'box.example.com', user: 'deploy', port: 22, identityFiles: [], origin: 'manual', createdAt: 0, updatedAt: 0 }
const workspace = { kind: 'ssh' as const, hostId: 'host1', path: '/srv' }
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

const clients: ManualClient[] = []
const statuses: SshConnectionState[] = []
const manager = new SshManager({
  getHosts: () => [host],
  getTrustedKeys: () => [],
  saveTrustedKey: () => {},
  sendEvent: (channel, payload) => { if (channel === SSH_STATUS_CHANNEL) statuses.push(payload as SshConnectionState) },
  clientFactory: () => new ManualClient(clients),
  readIdentityFile: async () => null,
  agentSock: () => null,
})

// Attempt A fails authentication; its transport closes only later, as ssh2 does after an error or a timeout.
const a = manager.ensureConnected('host1')
await settle()
const [clientA] = clients
clientA.emit('error', new Error('All configured authentication methods failed'))
await assert.rejects(a, /authentication methods failed/)
assert.equal(manager.status('host1').phase, 'error')

// The user retries and B connects.
const b = manager.ensureConnected('host1')
await settle()
assert.equal(clients.length, 2, 'the retry opens its own transport')
const clientB = clients[1]
clientB.emit('ready')
const backend = await b
assert.equal(manager.backendForWorkspace(workspace), backend)

clientA.emit('close')
await settle()
assert.equal(manager.backendForWorkspace(workspace), backend, 'a late close of the failed attempt keeps the new session installed')
assert.equal(manager.status('host1').phase, 'connected')
assert.equal(statuses.at(-1)?.phase, 'connected')
assert.equal(await manager.ensureConnected('host1'), backend, 'later callers reuse the live session')
assert.equal(clients.length, 2, 'no third transport is opened')
assert.equal(clientB.ended, 0)

// The live session's own drop is still reported and invalidates it.
clientB.emit('close')
await settle()
assert.equal(manager.status('host1').phase, 'disconnected')
assert.equal(manager.backendForWorkspace(workspace), undefined)

// A failure whose transport closes before any retry keeps the error and its reason.
const c = manager.ensureConnected('host1')
await settle()
const clientC = clients[2]
clientC.emit('error', new Error('Connection refused'))
await assert.rejects(c, /Connection refused/)
clientC.emit('close')
await settle()
assert.deepEqual([manager.status('host1').phase, manager.status('host1').lastError], ['error', 'Connection refused'])
assert.equal(statuses.at(-1)?.phase, 'error')

console.log('PASS ssh manager: a failed attempt\'s late close never drops the session a retry connected')
