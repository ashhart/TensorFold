import assert from 'node:assert/strict'
import { extractLocalPrReviewOutcome, localPrApprovalEvidence } from './pr-loop'
import type { Thread, TimelineItem } from './types'

const threadId = 'thread_review'
const toolPass = (runId: string, at: number): TimelineItem => ({
  id: `tool_${runId}`, kind: 'tool', tool: 'run_command', command: 'git diff main...HEAD', state: 'ok', createdAt: at,
  trace: { traceId: `trace-tool-${runId}`, surface: 'tool', runId, threadId },
  eventReceipt: { id: `receipt-${runId}`, kind: 'tool_result_saved', runId, threadId, itemId: `tool_${runId}`, state: 'ok', summary: 'Diff inspected.', evidenceRefs: [`tool_${runId}`], createdAt: at },
})
const reply = (runId: string, text: string, at: number): TimelineItem => ({
  id: `reply_${runId}`, kind: 'assistant', text, createdAt: at, trace: { traceId: `trace-${runId}`, surface: 'model', runId, threadId },
})
const review = (first: string, second: string): Thread => ({
  id: threadId, title: 'Review local PR', kind: 'task', projectId: 'project_1', cwd: '/srv/local-pr', providerId: 'codex',
  providerAccountId: null, model: 'model-a', createdAt: 1_000, updatedAt: 2_000, status: 'idle', apiMessages: [],
  timeline: [
    { id: 'summary', kind: 'notice', tool: 'local_pr_summary', title: 'Implementation summary ready', text: 'Diff ready.', state: 'ok', createdAt: 1_100 },
    toolPass('run-1', 1_200), reply('run-1', first, 1_300),
    toolPass('run-2', 1_400), reply('run-2', second, 1_500),
  ],
})

for (const rejection of ['Not approved. You must fix the null check in foo.ts.', 'Not yet approved: the parser change has no test.', 'Not ready to merge until the migration is reverted.']) {
  const outcome = extractLocalPrReviewOutcome(review(rejection, 'APPROVED after re-checking the diff.'))
  assert.deepEqual(outcome.approvals.map((approval) => approval.reviewPassId), ['run-2'], `a rejecting pass is not an approval: ${rejection}`)
  const evidence = localPrApprovalEvidence(outcome, 2)
  assert.equal(evidence.recordedApprovals, 1)
  assert.equal(evidence.approved, false, 'one real approval does not satisfy a two-pass requirement')
}

const latestRejects = extractLocalPrReviewOutcome(review('LGTM.', 'Not yet approved: please add a regression test.'))
assert.equal(latestRejects.approved, false, 'a latest "not yet approved" pass blocks the outcome')
assert.deepEqual(latestRejects.approvals.map((approval) => approval.reviewPassId), ['run-1'])

assert.equal(localPrApprovalEvidence(extractLocalPrReviewOutcome(review('LGTM.', 'APPROVED.')), 2).approved, true, 'two real passes still approve')
console.log('pr-loop negated-approval tests passed')
