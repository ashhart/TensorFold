import assert from 'node:assert/strict'
import { createMission, evaluateMissionHeartbeat, recordMissionHeartbeat, requestMissionApproval, resolveMissionApproval, startMission } from './missions'
import { isLegalMissionTransition } from './mission-invariants'

const input = { title: 'Deploy', objective: 'Ship the build.', repeatMode: 'until_condition', contextMode: 'build_on_previous', runBudgetClass: 'mission' } as const
const late = 10 * 24 * 3_600_000

let waiting = startMission(createMission(input, 1_000), 1_001)
waiting = requestMissionApproval(waiting, { callId: 'call-a', title: 'Deploy to prod', summary: 'Deploy?' }, 1_002)
assert.equal(waiting.heartbeat.required, true)
const stalled = evaluateMissionHeartbeat(waiting, late)
assert.equal(stalled.status, 'stalled', 'a missed heartbeat stalls a mission that waits for approval')

const beat = recordMissionHeartbeat(stalled, 'Agent active.', late + 1)
assert.equal(beat.status, 'waiting_approval', 'the approval is still pending, so the mission waits for it again')
assert.equal(beat.journal.at(-1)?.status, 'waiting_approval', 'the journal records the real status')
assert.ok(isLegalMissionTransition(stalled.status, beat.status))
assert.equal(resolveMissionApproval(beat, 'call-a', 'allow', late + 2).status, 'running', 'resolving it resumes the mission')

const idle = evaluateMissionHeartbeat(startMission(createMission(input, 2_000), 2_001), late)
assert.equal(idle.status, 'stalled')
assert.equal(recordMissionHeartbeat(idle, 'Agent active.', late + 1).status, 'running', 'with no approvals it runs again')
console.log('missions stalled heartbeat with pending approvals: ok')
