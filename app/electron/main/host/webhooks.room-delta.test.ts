// Run: node electron/main/host/webhooks.room-delta.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./webhooks.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const store: any = { webhooks: [] }
const posts: any[] = []
const audits: unknown[] = []
const modules: Record<string, unknown> = {
  electron: { app: { getVersion: () => '0.0.0-test' } },
  'node:crypto': { randomUUID: () => 'synthetic-uuid' },
  '../../agent/types': {},
  '../../agent/security': {
    auditPreview: (value: unknown, max: number) => String(value ?? '').slice(0, max),
    isSafeExternalUrl: () => true,
    assertOutboundWebhookUrlResolved: async (url: string) => ({ url }),
    SECRET_MASK: '********',
  },
  '../../agent/pinned-fetch': {
    discardResponseBody: async () => {},
    pinnedFetch: async (_target: { url: string }, init: any) => { posts.push(JSON.parse(init.body)); return { ok: true, status: 200 } },
  },
  '../../agent/webhook-server': { signWebhook: (secret: string) => `sig:${secret}` },
  '../state': { store },
  './audit': { auditEvent: async (_name: string, data: unknown) => { audits.push(data) } },
  './persistence': { persistWebhooks: () => {} },
}
const module = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => {
  if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
  return modules[id]
}, module, module.exports)
const { emitOutboundWebhooks } = module.exports

store.webhooks = [{ id: 'wh_synthetic', name: 'Synthetic', direction: 'outbound', enabled: true, url: 'https://hooks.example.invalid/a',
  secretRef: 'secret-one', approvalRequired: true, approvedAt: 1, eventKinds: ['room'], deliveries: [], createdAt: 1, updatedAt: 1 }]
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve)) }

// room-seat-runtime sends a 'delta' per streamed chunk of a seat's reply; emitRoom forwards every room event.
for (const chunk of ['Hel', 'lo', ' there']) emitOutboundWebhooks('room', { roomId: 'room-1', type: 'delta', seat: 'Builder', chunk })
await settle()
assert.equal(posts.length, 0, 'streamed room deltas are not posted to webhooks')
assert.equal(audits.length, 0)
assert.deepEqual(store.webhooks[0].deliveries, [], 'deltas do not fill the delivery history')

emitOutboundWebhooks('room', { roomId: 'room-1', type: 'status', state: 'running' })
emitOutboundWebhooks('room', { roomId: 'room-1', type: 'event', item: { id: 'ev1', tick: 3, kind: 'speak', seat: 'Builder', target: 'all', text: 'Done.' } })
emitOutboundWebhooks('room', { roomId: 'room-1', type: 'final', text: 'All tickets landed.' })
await settle()
assert.equal(posts.length, 3, 'status, event and final events are still posted')
const data = posts.map((post) => post.data)
assert.equal(data[0].state, 'running', 'a status webhook says which state the room entered')
assert.equal(data[1].seat, 'Builder', 'an event webhook names the seat')
assert.equal(data[1].tick, 3)
assert.equal(data[2].text, 'All tickets landed.')
console.log('room webhooks skip per-token deltas and carry the status state and event seat')
