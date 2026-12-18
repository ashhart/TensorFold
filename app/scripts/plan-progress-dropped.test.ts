import assert from 'node:assert/strict'
import { openPlanSteps, planProgress, type PlanStepLike } from '../shared/plan-progress'

const step = (text: string, status: PlanStepLike['status']): PlanStepLike => ({ text, done: status === 'done', status })

// Three finished steps and one abandoned approach: the plan is complete, with nothing left to do.
const finished = [step('Read the config', 'done'), step('Old rewrite approach', 'dropped'), step('Patch the parser', 'done'), step('Run the tests', 'done')]
assert.deepEqual(planProgress(finished), { total: 3, done: 3, open: 0, blocked: 0, inProgress: 0, fraction: 1 })
assert.equal(openPlanSteps(finished).length, 0)

// The renderer derives pending work as open - blocked - inProgress; a dropped step must not show as pending.
const mixed = [step('one', 'done'), step('two', 'in_progress'), step('three', 'blocked'), step('four', 'pending'), step('five', 'dropped')]
const progress = planProgress(mixed)
assert.deepEqual(progress, { total: 4, done: 1, open: 3, blocked: 1, inProgress: 1, fraction: 1.5 / 4 })
assert.equal(progress.open - progress.blocked - progress.inProgress, 1)

// A plan whose every step was dropped has no work and no progress, instead of reading as 0 of 2 done.
assert.deepEqual(planProgress([step('a', 'dropped'), step('b', 'dropped')]), { total: 0, done: 0, open: 0, blocked: 0, inProgress: 0, fraction: 0 })

// Legacy steps without a status still count by their done flag, and a done flag wins over a stale status.
assert.deepEqual(planProgress([{ text: 'legacy', done: true }, { text: 'todo', done: false }]), { total: 2, done: 1, open: 1, blocked: 0, inProgress: 0, fraction: 0.5 })
assert.equal(planProgress([{ text: 'stale', done: true, status: 'dropped' }]).done, 1)

// The open count agrees with the steps the stop reminder and mid-run nudge treat as open.
for (const plan of [finished, mixed, [step('x', 'dropped'), step('y', 'pending')], [step('z', 'blocked'), step('w', 'dropped')]]) {
  assert.equal(planProgress(plan).open, openPlanSteps(plan).length)
}

console.log('Plan progress excludes dropped steps from the total, open work and the progress fraction')
