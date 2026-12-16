import assert from 'node:assert/strict'
import { normalizePlanSteps, stopTodoReminder } from './todo-tracker'

const steps = normalizePlanSteps([
  { text: 'Write the parser', status: 'done' },
  { status: 'in_progress' },
  { step: 'Wire the CLI', status: 'pending' },
  { text: { nested: true } },
  'Ship it',
  7,
  null,
])
assert.deepEqual(steps.map((step) => [step.text, step.status]), [['Write the parser', 'done'], ['Ship it', 'pending'], ['7', 'pending']],
  'steps without text are dropped instead of becoming "[object Object]"')
assert.deepEqual(steps.map((step) => step.id), ['s0', 's1', 's2'])

const reminder = stopTodoReminder(normalizePlanSteps([{ text: 'Done', status: 'done' }, { status: 'pending' }]), 0, 'All finished.')
assert.equal(reminder, null, 'a step with no text never keeps a finished run open')
console.log('todo tracker step-text tests passed')
