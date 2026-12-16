// Run: node electron/main/host/approval-runtime.live-lease.test.ts
import assert from 'node:assert/strict'
import { claimJobLease, enqueueJob, heartbeatJobLease, updateJob, type JobPatch } from '../../agent/jobs'
import type { ApprovalPolicyScope } from '../../agent/approval-policy'
import type { Job } from '../../agent/types'
import { store } from '../state'
import { createApprovalRuntime, type JobHandle } from './approval-runtime'

const policy = { scope: 'tool', key: 'run_command', label: 'Run command', explanation: 'Synthetic policy.' } as ApprovalPolicyScope
const leaseOwner = 'synthetic-host-lease'

async function approveDuringLiveRun(calls: string[], resolveFirst: string) {
  store.threads = []
  const queued = enqueueJob([], { kind: 'thread', owner: 'thread-1', threadId: 'thread-1', projectId: null })
  const claimed = claimJobLease(queued.jobs, queued.job.id, leaseOwner)
  store.jobs = updateJob(claimed.jobs, queued.job.id, { currentRunId: 'run-1' }).jobs
  let job: Job | null = store.jobs[0]
  const handle: JobHandle = { get: () => job, set: (next) => { job = next } }
  const pendingApprovals = new Map<string, (d: 'allow' | 'allow_always' | 'deny') => void>()
  const pendingApprovalMeta = new Map<string, { threadId: string; itemId: string; tool: string; policy: ApprovalPolicyScope }>()
  const runtime = createApprovalRuntime({
    pendingApprovals, pendingApprovalMeta, emitJob() {}, emitToRenderer() {}, persistJobs() {}, persistThreads() {},
    findApprovalRule: async () => null,
    patchJob: (current: Job | null, patch: JobPatch) => {
      if (!current) return null
      const result = updateJob(store.jobs, current.id, patch)
      store.jobs = result.jobs
      return result.job ?? current
    },
  })
  const resolver = runtime.approvalResolver(new AbortController(), handle)
  const decisions = calls.map((callId) => {
    pendingApprovalMeta.set(callId, { threadId: 'thread-1', itemId: `item-${callId}`, tool: 'run_command', policy })
    return resolver(callId)
  })
  for (let i = 0; i < 5; i++) await Promise.resolve()
  assert.equal(store.jobs[0].status, 'waiting_approval')
  pendingApprovals.get(resolveFirst)!('allow')
  assert.equal(await decisions[calls.indexOf(resolveFirst)], 'allow')
  return { saved: store.jobs[0], handled: job! }
}

const single = await approveDuringLiveRun(['call-1'], 'call-1')
assert.equal(single.saved.status, 'running')
assert.equal(single.saved.leaseOwner, leaseOwner, 'the live run keeps its job lease after the approval')
assert.equal(single.saved.currentRunId, 'run-1')
assert.ok(single.saved.leaseExpiresAt && single.saved.leaseExpiresAt > Date.now())
assert.ok(heartbeatJobLease(store.jobs, single.saved.id, leaseOwner).job, 'the run can still renew its lease')
assert.equal(single.handled.leaseOwner, leaseOwner)

const overlapping = await approveDuringLiveRun(['call-a', 'call-b'], 'call-a')
assert.equal(overlapping.saved.status, 'waiting_approval', 'a job with another unresolved approval keeps waiting')
assert.equal(overlapping.saved.leaseOwner, leaseOwner)

console.log('PASS approval runtime: a live run keeps its job lease and waiting state across a resolved approval')
