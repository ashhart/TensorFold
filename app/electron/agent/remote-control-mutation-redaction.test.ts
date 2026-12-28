// Run: jiti electron/agent/remote-control-mutation-redaction.test.ts
import assert from 'node:assert/strict'
import { createServer } from 'node:net'
import { createRemoteControlServer, type RemoteControlServerDeps } from './remote-control'
import { createPairingRegistry } from './pairing-sessions'
import type { RemoteControlSettings } from './types'

async function freePort(): Promise<number> {
  const probe = createServer()
  await new Promise<void>((resolve, reject) => { probe.once('error', reject); probe.listen(0, '127.0.0.1', resolve) })
  const port = (probe.address() as { port: number }).port
  await new Promise<void>((resolve) => probe.close(() => resolve()))
  return port
}

const secretThread = { id: 'thread-1', title: 'T', cwd: '/synthetic-owner/private', apiMessages: [{ role: 'user', content: 'SECRET-THREAD' }] }
const secretProject = { id: 'project-1', name: 'P', cwd: '/synthetic-owner/private', memory: 'SECRET-PROJECT' }

async function fixture(withRedactor: boolean) {
  const settings: RemoteControlSettings = {
    enabled: true, serverName: 'Mutation fixture', bindHost: '127.0.0.1', allowLan: false,
    port: await freePort(), authToken: 'fixture-owner-token', lastStartedAt: null, lastClientAt: null, lastError: null,
  }
  const registry = createPairingRegistry()
  const device = registry.redeemPairingLink(registry.issuePairingLink('Fixture phone').credential).session!
  const redacted: string[] = []
  const server = createRemoteControlServer({
    getSettings: () => settings, getSnapshot: () => Promise.resolve({}), getPairedSnapshot: () => Promise.resolve({}),
    heartbeatIntervalMs: 25, onClientSeen: () => {}, onStarted: () => {}, onError: () => {}, audit: () => {},
    deleteThread: async () => ({ ...secretThread }),
    restoreThread: async () => ({ ...secretThread }),
    updateProject: async () => ({ ...secretProject }),
    ...(withRedactor ? { redactPairedEvent: (event: { kind: string; data: any }) => { redacted.push(event.kind); return { kind: event.kind, data: { id: event.data.id, redacted: true } } } } : {}),
    pairing: {
      issuePairingLink: (label: string) => registry.issuePairingLink(label),
      authorizeSessionToken: (token: string) => registry.authorizeSessionToken(token),
      redeemPairingLink: (credential: string) => registry.redeemPairingLink(credential),
      listSessions: () => registry.listSessions(), revokeSession: (id: string) => registry.revokeSession(id),
    },
  } as unknown as RemoteControlServerDeps)
  await server.syncFromSettings()
  return { server, device, redacted, base: server.status().url! }
}

async function post(base: string, route: string, token: string, body: unknown = {}) {
  const response = await fetch(`${base}${route}`, { method: 'POST', headers: { Authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify(body) })
  return { status: response.status, text: await response.text() }
}

const roleBefore = process.env.VONTRA_SECURITY_ROLE
process.env.VONTRA_SECURITY_ROLE = 'owner'
try {
  const routes: Array<[string, string]> = [['/v1/threads/thread-1/archive', 'thread'], ['/v1/threads/thread-1/restore', 'thread'], ['/v1/projects/project-1/update', 'project']]
  {
    const f = await fixture(true)
    try {
      for (const [route, kind] of routes) {
        const paired = await post(f.base, route, f.device.token, route.endsWith('/update') ? { name: 'P2' } : {})
        assert.equal(paired.status, 202, `${route}: ${paired.text}`)
        assert.ok(!paired.text.includes('SECRET') && !paired.text.includes('/synthetic-owner'), `${route} leaked to a paired device: ${paired.text}`)
        assert.deepEqual(JSON.parse(paired.text).redacted, true)
        assert.equal(f.redacted.at(-1), kind)
        const owner = await post(f.base, route, 'fixture-owner-token', route.endsWith('/update') ? { name: 'P2' } : {})
        assert.equal(owner.status, 202)
        assert.ok(owner.text.includes('SECRET'), 'the owner still receives the full record')
      }
      console.log('PASS paired mutation responses go through the paired redactor')
    } finally { await f.server.stop?.() }
  }
  {
    const f = await fixture(false)
    try {
      for (const [route] of routes) {
        const paired = await post(f.base, route, f.device.token, route.endsWith('/update') ? { name: 'P2' } : {})
        assert.equal(paired.status, 202, `${route}: ${paired.text}`)
        assert.deepEqual(Object.keys(JSON.parse(paired.text)), ['id'], `${route} without a redactor returns only the id`)
      }
      console.log('PASS paired mutation responses fail closed without a redactor')
    } finally { await f.server.stop?.() }
  }
} finally {
  if (roleBefore === undefined) delete process.env.VONTRA_SECURITY_ROLE
  else process.env.VONTRA_SECURITY_ROLE = roleBefore
}
process.exit(0)
