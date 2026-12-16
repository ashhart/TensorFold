import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { SshManager, SSH_STATUS_CHANNEL } from './ssh'
import type { SshConnectionState, SshHost } from '../../agent/types'
import type { SshClientLike } from '../../agent/ssh-connection'

// A transport that becomes ready only when the test says so, so a disconnect can land mid-connect.
class ManualReadyClient extends EventEmitter implements SshClientLike {
  ended = 0
  constructor(private readonly clients: ManualReadyClient[]) { super() }
  connect() { this.clients.push(this) }
  exec(_command: string, _options: any, cb: (err: any, stream: any) => void) { cb(new Error('not connected'), undefined) }
  sftp(cb: (err: any, sftp: any) => void) { cb(new Error('not connected'), undefined) }
  end() { this.ended++ }
}
const host: SshHost = { id: 'host1', label: 'box', hostName: 'box.example.com', user: 'deploy', port: 22, identityFiles: [], origin: 'manual', createdAt: 0, updatedAt: 0 }
const workspace = { kind: 'ssh' as const, hostId: 'host1', path: '/srv' }
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

function harness() {
  const clients: ManualReadyClient[] = []
  const statuses: SshConnectionState[] = []
  const manager = new SshManager({
    getHosts: () => [host],
    getTrustedKeys: () => [],
    saveTrustedKey: () => {},
    sendEvent: (channel, payload) => { if (channel === SSH_STATUS_CHANNEL) statuses.push(payload as SshConnectionState) },
    clientFactory: () => new ManualReadyClient(clients),
    readIdentityFile: async () => null,
    agentSock: () => null,
  })
  return { manager, clients, statuses }
}

{
  const { manager, clients, statuses } = harness()
  const pending = manager.ensureConnected('host1')
  await settle()
  assert.equal(clients.length, 1, 'the connect attempt reached the transport')
  manager.disconnect('host1')
  clients[0].emit('ready')
  await assert.rejects(pending, /disconnected while connecting/)
  assert.equal(clients[0].ended, 1, 'the late transport is closed')
  assert.equal(manager.backendForWorkspace(workspace), undefined, 'no session is installed after the disconnect')
  assert.equal(statuses.at(-1)?.phase, 'disconnected')

  // A connect started after the cancelled attempt settled is not affected by it.
  const later = manager.ensureConnected('host1')
  await settle()
  assert.equal(clients.length, 2)
  clients[1].emit('ready')
  const laterBackend = await later
  assert.equal(manager.backendForWorkspace(workspace), laterBackend)
  assert.equal(statuses.at(-1)?.phase, 'connected')
  manager.disconnect('host1')
  assert.equal(clients[1].ended, 1)
}

for (const order of ['cancelled attempt first', 'new attempt first'] as const) {
  const { manager, clients, statuses } = harness()
  const a = manager.ensureConnected('host1')
  const aOutcome = a.then(() => 'fulfilled', (error: Error) => error.message)
  await settle()
  manager.disconnect('host1')
  const b = manager.ensureConnected('host1')
  await settle()
  assert.equal(clients.length, 2, `${order}: a Connect after Disconnect starts its own transport`)
  const [clientA, clientB] = clients
  if (order === 'cancelled attempt first') {
    clientA.emit('ready')
    assert.match(await aOutcome, /disconnected while connecting/)
    const joined = manager.ensureConnected('host1')
    await settle()
    assert.equal(clients.length, 2, 'a caller arriving after A settled joins the pending B')
    clientB.emit('ready')
    assert.equal(await joined, await b)
  } else {
    clientB.emit('ready')
    await b
    clientA.emit('ready')
    assert.match(await aOutcome, /disconnected while connecting/)
  }
  const backend = await b
  assert.equal(clientA.ended, 1, `${order}: the cancelled transport is closed`)
  assert.equal(clientB.ended, 0, `${order}: the new transport stays open`)
  assert.equal(manager.backendForWorkspace(workspace), backend, `${order}: the new session is installed`)
  assert.equal(statuses.at(-1)?.phase, 'connected')

  clientA.emit('close')
  await settle()
  assert.equal(manager.backendForWorkspace(workspace), backend, `${order}: a late close of A keeps B installed`)
  assert.equal(manager.status('host1').phase, 'connected')
  assert.equal(statuses.at(-1)?.phase, 'connected')
  assert.equal(await manager.ensureConnected('host1'), backend, `${order}: later callers reuse B`)
  assert.equal(clients.length, 2, `${order}: no third transport is needed`)
}

console.log('PASS ssh manager: a disconnect cancels only the in-flight attempt, never the Connect requested after it')
