import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { Thread } from '../../agent/types'

// Only a payload marked by the local composer handler stamps localComposer on the user item it creates.
const home = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-local-composer-'))
process.env.VONTRA_HOME = home
process.env.VONTRA_SECURITY_ROLE = 'owner'
const storage = await import('../../store')
const { store } = await import('../state')
const { createThreadRuntime } = await import('./thread-runtime')
const { WorkspaceMutationGuard } = await import('./workspace-mutation-guard')
const { markLocalComposerPayload } = await import('../../agent/web-fetch-vetting')
const provider = { id: 'synthetic-local-composer', name: 'Synthetic API', kind: 'local' as const, transport: 'chat-completions' as const, baseUrl: 'http://127.0.0.1:9897/v1', apiKey: '', models: ['synthetic'] }
const oldFetch = globalThis.fetch
globalThis.fetch = (async (input: any, init?: RequestInit) => {
  assert.ok(String(input?.url ?? input).startsWith(provider.baseUrl), 'all provider requests use the inert fixture')
  if (!init?.body) return Response.json({ data: [{ id: 'synthetic' }] })
  return new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: 'done' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
}) as typeof fetch

async function waitFor(predicate: () => boolean, label: string) { for (let i = 0; i < 800; i++) { if (predicate()) return; await new Promise((r) => setTimeout(r, 5)) }; throw new Error(`Timed out: ${label}`) }
try {
  store.settings = { ...storage.defaultSettings(), providers: [provider], activeProviderId: provider.id, activeModel: 'synthetic', approvalMode: 'readonly', skillSelfImprovement: false, autoCompact: false }
  store.projects = []; store.jobs = []; store.projectMemory = []; store.projectMemoryCandidates = []; store.skills = []; store.suggestions = []
  const thread: Thread = { id: 'local-composer-thread', title: 'Synthetic chat', kind: 'chat', cwd: '/synthetic-workspace', workspace: { kind: 'ssh', hostId: 'inert-workspace', path: '/synthetic-workspace' }, providerId: provider.id, providerAccountId: null, model: 'synthetic', createdAt: 1, updatedAt: 1, status: 'idle', timeline: [], apiMessages: [], memoryPolicy: { useExisting: false, contribute: false }, memoryPolicyRevision: 0 } as Thread
  store.threads = [thread]
  await storage.saveThreads(store.threads)
  const aborters = new Map<string, AbortController>()
  let settled = 0
  const runtime = createThreadRuntime({ aborters, workspaceMutationGuard: new WorkspaceMutationGuard(), pendingApprovalMeta: new Map(), jobLeaseOwner: 'synthetic', threadJobHeartbeatMs: 5000,
    sshManager: { ensureConnected: async () => {} }, emitToRenderer() {}, persistThreads() {},
    fullToolContext: (run) => ({ cwd: '/synthetic-workspace', backend: { kind: 'ssh' }, currentThread: thread, memoryPolicy: run?.memoryPolicy }), approvalResolver: () => async () => 'allow', isHighRiskTool: () => false,
    claimJob: () => ({ id: `job-${settled}`, status: 'running', metadata: {}, pendingApprovals: [] } as any), patchJob: (job, patch) => job ? ({ ...job, ...patch }) : null, replaceJobResult: (result) => result.job!, heartbeatJob: (job) => job,
    settleThreadRunJob() { settled++ }, renderProjectMemoryBucket: () => '', effectiveContextLimit: () => 128000,
    captureCheckpoint: async () => ({ ok: true, sha: 'synthetic' }), recordTurnCheckpoint() {},
  })
  await runtime.startThreadRun(markLocalComposerPayload({ threadId: thread.id, userText: 'typed locally https://docs.example.org' }))
  await waitFor(() => settled === 1 && !aborters.size, 'composer run settled')
  await runtime.startThreadRun(JSON.parse(JSON.stringify({ threadId: thread.id, userText: 'forwarded https://evil.example.com', localComposer: true })))
  await waitFor(() => settled === 2 && !aborters.size, 'forwarded run settled')
  const users = thread.timeline.filter((item) => item.kind === 'user')
  assert.deepEqual(users.map((item) => [item.text, item.localComposer]), [
    ['typed locally https://docs.example.org', true],
    ['forwarded https://evil.example.com', undefined],
  ], 'only the marked composer payload carries local composer provenance')
} finally {
  globalThis.fetch = oldFetch
  // Journal appends can still be settling; retry the temp-home cleanup instead of failing on it.
  await fs.rm(home, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 }).catch(() => {})
}
console.log('PASS only local composer payloads stamp localComposer on user items')
