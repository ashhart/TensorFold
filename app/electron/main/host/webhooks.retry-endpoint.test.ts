// Run: node electron/main/host/webhooks.retry-endpoint.test.ts
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(fileURLToPath(new URL('./webhooks.ts', import.meta.url)), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const store: any = { webhooks: [] }
const posts: { url: string; signature: string }[] = []
let onPost: (() => void) | null = null
const modules: Record<string, unknown> = {
  electron: { app: { getVersion: () => '0.0.0-test' } },
  'node:crypto': { randomUUID: () => 'synthetic-uuid' },
  '../../agent/types': {},
  '../../agent/security': {
    auditPreview: (value: unknown, max: number) => String(value).slice(0, max),
    isSafeExternalUrl: () => true,
    assertOutboundWebhookUrlResolved: async (url: string) => ({ url }),
    SECRET_MASK: '********',
  },
  '../../agent/pinned-fetch': {
    discardResponseBody: async () => {},
    pinnedFetch: async (target: { url: string }, init: any) => {
      posts.push({ url: target.url, signature: init.headers['x-vontra-signature'] })
      const change = onPost; onPost = null; change?.()
      return { ok: false, status: 503 }
    },
  },
  '../../agent/webhook-server': { signWebhook: (secret: string) => `sig:${secret}` },
  '../state': { store },
  './audit': { auditEvent: async () => {} },
  './persistence': { persistWebhooks: () => {} },
}
const module = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => {
  if (!(id in modules)) throw new Error(`Unexpected import ${id}`)
  return modules[id]
}, module, module.exports)
const { deliverOutboundWebhook } = module.exports

const endpoint = (): any => ({
  id: 'wh_synthetic', name: 'Synthetic', direction: 'outbound', enabled: true, url: 'https://hooks.example.invalid/a',
  secretRef: 'secret-one', approvalRequired: true, approvedAt: 1, eventKinds: [], deliveries: [], createdAt: 1, updatedAt: 1,
})
async function deliver(change?: (live: any) => void) {
  const live = endpoint(); store.webhooks = [live]; posts.length = 0
  onPost = change ? () => change(live) : null
  const record = await deliverOutboundWebhook(live, 'ticket', { id: 't1', title: 'Synthetic ticket' })
  return { record, posts: [...posts] }
}

const steady = await deliver()
assert.equal(steady.posts.length, 3, 'an unchanged endpoint still gets its three attempts')
assert.equal(steady.record.attempts, 3)

const cases: [string, (live: any) => void][] = [
  ['deleted', () => { store.webhooks = [] }],
  ['disabled', live => { live.enabled = false }],
  ['re-pointed', live => { Object.assign(live, { url: 'https://other.example.invalid/b', approvedAt: null }) }],
  ['approval revoked', live => { live.approvedAt = null }],
  ['secret rotated', live => { live.secretRef = 'secret-two' }],
]
for (const [label, change] of cases) {
  const { record, posts: sent } = await deliver(change)
  assert.equal(sent.length, 1, `no retry is posted after the endpoint was ${label}`)
  assert.equal(record.status, 'failed')
  assert.equal(record.attempts, 1)
  assert.match(record.error, /changed|removed/i, label)
  assert.ok(sent.every(post => post.signature === 'sig:secret-one'))
}
console.log('PASS outbound webhook retries stop once the endpoint is deleted, disabled, re-pointed, unapproved or re-keyed')
