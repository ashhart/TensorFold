import assert from 'node:assert/strict'
import { createMission, pauseMission, requestMissionApproval, resolveMissionApproval, startMission } from './missions'
import { isLegalMissionTransition } from './mission-invariants'

const input = { title: 'Triage', objective: 'Sort the inbox.', repeatMode: 'until_condition', contextMode: 'build_on_previous' } as const
let mission = startMission(createMission(input, 1_000), 1_001)
mission = requestMissionApproval(mission, { callId: 'call-a', title: 'Send reply', summary: 'Reply to A' }, 1_002)
mission = requestMissionApproval(mission, { callId: 'call-b', title: 'Archive', summary: 'Archive B' }, 1_003)
mission = pauseMission(mission, 'User paused.', 1_004)
assert.equal(mission.status, 'paused')

const resolved = resolveMissionApproval(mission, 'call-a', 'allow', 1_005)
assert.equal(resolved.status, 'paused', 'resolving one approval keeps a paused mission paused')
assert.deepEqual(resolved.pendingApprovals.map((item) => item.callId), ['call-b'])
assert.ok(isLegalMissionTransition(mission.status, resolved.status), 'the recorded transition is legal')
assert.equal(resolved.journal.at(-1)?.status, 'paused', 'the journal records the real status')
assert.equal(resolveMissionApproval(resolved, 'call-b', 'deny', 1_006).status, 'paused', 'the last approval does not resume it')

let waiting = startMission(createMission(input, 2_000), 2_001)
waiting = requestMissionApproval(waiting, { callId: 'c1', title: 'One', summary: '' }, 2_002)
waiting = requestMissionApproval(waiting, { callId: 'c2', title: 'Two', summary: '' }, 2_003)
assert.equal(resolveMissionApproval(waiting, 'c1', 'allow', 2_004).status, 'waiting_approval', 'an active mission still waits')
console.log('missions paused-approval tests passed')
