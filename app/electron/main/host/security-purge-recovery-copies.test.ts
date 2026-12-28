import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

// Purge clears webhook previews and Google drafts from recovery copies; live files keep credentials and config.

const home = mkdtempSync(path.join(os.tmpdir(), 'vontra-purge-recovery-'))
const state = path.join(home, 'state')
mkdirSync(state, { recursive: true, mode: 0o700 })
process.env.VONTRA_HOME = home

const { createSecurityPurgeRuntime } = await import('./security-purge-runtime.ts')
const { store } = await import('../state.ts')
const { defaultSettings, loadWebhooks, protectJsonPayload, readProtectedJson, revealJsonPayload, saveWebhooks, writeProtectedJson } = await import('../../store.ts')

const PREVIEW = 'SYNTHETIC-WEBHOOK-PREVIEW-BODY'
const DRAFT = 'SYNTHETIC-GOOGLE-DRAFT-TEXT'
const now = 1_800_000_000_000
const endpoint = (preview: string) => ({
  id: 'wh-keep', name: 'Synthetic hook', direction: 'outbound', enabled: true, scope: {}, url: 'https://hooks.example.test/in',
  secretRef: 'SYNTHETIC-WEBHOOK-SECRET-REF', signatureMode: 'hmac-sha256', replayWindowSeconds: 300, capturePolicy: 'metadata',
  triggerPolicy: 'none', createdAt: 1, updatedAt: 1, deliveries: [{ id: 'whd-1', at: 1, status: 'delivered', payloadPreview: preview }],
})
const googleState = (draft: string) => ({
  version: 1, actions: [],
  accounts: [{ id: 'account-a', subject: 'synthetic_subject_a', email: 'person-a@example.com', revision: 1, status: 'connected', capabilities: ['gmail.read'], connectedAt: now, tokens: { accessToken: 'SYNTHETIC-GOOGLE-ACCESS', refreshToken: 'SYNTHETIC-GOOGLE-REFRESH', expiresAt: now, scopes: ['openid'] } }],
  drafts: [{ id: 'draft-1', accountId: 'account-a', localOnly: true, to: ['person-b@example.com'], subject: 'Synthetic subject', text: draft, createdAt: now, updatedAt: now }],
})
const envelope = (value: unknown) => JSON.stringify(protectJsonPayload(value))
const decode = (file: string) => revealJsonPayload<any>(JSON.parse(readFileSync(file, 'utf8')), null)

const runtime = (googleFile: string) => createSecurityPurgeRuntime({
  aborters: new Map(), roomAborters: new Map(), missionAborters: new Map(), pendingApprovals: new Map(), pendingApprovalMeta: new Map(),
  missionApprovalResolvers: new Map(), abortAutomations() {}, clearThreadCues() {},
  checkpointRecordCount: () => 0, pairingRecordCount: () => 0, eventSpineRecordCount: () => 0, providerStatusRecordCount: () => 0,
  clearCheckpoints: async () => {}, clearPairingSessions: async () => {}, clearEventSpine: async () => {}, clearProviderStatus: async () => {},
  clearUsageMemory: async () => {}, beginLearningPurge: async () => {}, purgeLearningData: async () => ({ removedPaths: [], files: 0 }),
  endLearningPurge() {}, purgeBrowserAutomation: async () => {}, quiesceOrchestrationJournal: async () => {}, resumeOrchestrationJournal() {},
  quiesceProviderStatus: async () => {}, resumeProviderStatus() {}, quiesceLoops: async () => {}, resumeLoops() {},
  workspaceMutationGuard: { acquireGlobal: async () => ({ release() {} }) },
  // Same live-file transaction as GoogleWorkspaceService.purgeLocalDrafts: drop drafts, keep accounts.
  purgeGoogleWorkspaceDrafts: async () => {
    const current = await readProtectedJson<any>(googleFile, null, false, true)
    if (current) await writeProtectedJson(googleFile, { ...current, drafts: [] })
  },
} as any)

// ---- Live stores plus every kind of recovery copy the store layer leaves beside them ----
store.settings = defaultSettings()
store.webhooks = [endpoint(PREVIEW) as any]
await saveWebhooks(store.webhooks)
const googleFile = path.join(state, 'google-workspace.protected.json')
await writeProtectedJson(googleFile, googleState(DRAFT))
const webhookQuarantineCopy = path.join(state, 'webhooks.json.undecryptable-2026-01-01T00-00-00-000Z-aaaa0001.bak')
const webhookLegacyCopy = path.join(state, 'webhooks.json.legacy-safe-storage-2026-01-01T00-00-00-000Z-aaaa0002.bak')
const webhookUnreadableCopy = path.join(state, 'webhooks.json.undecryptable-2026-01-01T00-00-00-000Z-aaaa0003.bak')
const webhookStaleTemp = path.join(state, 'webhooks.json.tmp-99999999-1')
const googleQuarantineCopy = path.join(state, 'google-workspace.protected.json.undecryptable-2026-01-01T00-00-00-000Z-aaaa0004.bak')
const googleMalformedCopy = path.join(state, 'google-workspace.protected.json.undecryptable-2026-01-01T00-00-00-000Z-aaaa0005.bak')
writeFileSync(webhookQuarantineCopy, envelope([endpoint(PREVIEW)]), { mode: 0o600 })
writeFileSync(webhookLegacyCopy, JSON.stringify([endpoint(PREVIEW)]), { mode: 0o600 })
writeFileSync(webhookUnreadableCopy, `{"encrypted":"${PREVIEW}"`, { mode: 0o600 })
writeFileSync(webhookStaleTemp, JSON.stringify([endpoint(PREVIEW)]), { mode: 0o600 })
writeFileSync(googleQuarantineCopy, envelope(googleState(DRAFT)), { mode: 0o600 })
writeFileSync(googleMalformedCopy, `{"drafts":"${DRAFT}"`, { mode: 0o600 })

const result = await runtime(googleFile).purgeLocalMemory()
assert.equal(result.ok, true, 'purge with clearable recovery copies succeeds')

const leftovers = readdirSync(state).filter((name) => name.startsWith('webhooks.json') || name.startsWith('google-workspace.protected.json'))
for (const name of leftovers) {
  const bytes = readFileSync(path.join(state, name), 'utf8')
  assert.ok(!bytes.includes(PREVIEW) && !bytes.includes(DRAFT), `${name} keeps no plaintext preview or draft`)
  const decoded = JSON.stringify(decode(path.join(state, name)))
  assert.ok(!decoded.includes(PREVIEW) && !decoded.includes(DRAFT), `${name} decodes to no preview or draft`)
}

const liveWebhooks = await loadWebhooks()
assert.deepEqual(liveWebhooks.map((w) => [w.id, w.url, w.secretRef, w.deliveries]), [['wh-keep', 'https://hooks.example.test/in', 'SYNTHETIC-WEBHOOK-SECRET-REF', []]], 'live webhook config and secret stay')
const liveGoogle = decode(googleFile)
assert.equal(liveGoogle.accounts[0].tokens.refreshToken, 'SYNTHETIC-GOOGLE-REFRESH', 'live Google tokens stay')
assert.deepEqual(liveGoogle.drafts, [], 'live Google drafts are cleared')

for (const copy of [webhookQuarantineCopy, webhookLegacyCopy]) {
  const decoded = decode(copy)
  assert.deepEqual(decoded.map((w: any) => [w.secretRef, w.deliveries]), [['SYNTHETIC-WEBHOOK-SECRET-REF', []]], `${path.basename(copy)} keeps config without previews`)
}
const googleCopy = decode(googleQuarantineCopy)
assert.equal(googleCopy.accounts[0].tokens.refreshToken, 'SYNTHETIC-GOOGLE-REFRESH', 'Google recovery copy keeps its credentials')
assert.deepEqual(googleCopy.drafts, [], 'Google recovery copy drops draft text')
for (const copy of [webhookUnreadableCopy, webhookStaleTemp, googleMalformedCopy]) {
  assert.equal(existsSync(copy), false, `${path.basename(copy)} cannot be sanitized, so it is removed`)
}

// ---- A quarantined live store still holds content that cannot be cleared: the purge must fail ----
const failHome = mkdtempSync(path.join(os.tmpdir(), 'vontra-purge-recovery-fail-'))
mkdirSync(path.join(failHome, 'state'), { recursive: true, mode: 0o700 })
process.env.VONTRA_HOME = failHome
writeFileSync(path.join(failHome, 'state', 'webhooks.json'), JSON.stringify({ encrypted: 'safe-json:v1:AAAA' }), { mode: 0o600 })
store.settings = defaultSettings()
store.webhooks = await loadWebhooks()
assert.deepEqual(store.webhooks, [], 'an unreadable live webhook store loads empty and is quarantined')
await assert.rejects(runtime(path.join(failHome, 'state', 'google-workspace.protected.json')).purgeLocalMemory(), /recovery copies/, 'purge reports failure instead of success')
const events = readFileSync(path.join(failHome, 'security-events.jsonl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line))
assert.deepEqual(events.filter((event) => event.kind === 'security.purge_local_memory_failed').at(-1)?.failedLabels, ['recoveryCopies'], 'failure is audited')
assert.ok(readdirSync(path.join(failHome, 'state')).some((name) => name.startsWith('webhooks.json.undecryptable-')), 'the quarantine copy is kept for recovery')
rmSync(home, { recursive: true, force: true })
rmSync(failHome, { recursive: true, force: true })
console.log('security purge recovery-copy tests passed')
