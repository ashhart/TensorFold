import assert from 'node:assert/strict'
import { actionLabel, quickActionsFor } from './task-context'

for (const source of ['telegram', 'whatsapp', 'slack'] as const) {
  const [summary] = quickActionsFor(source)
  assert.match(summary, /^Summarize unread .* replies needed\.$/)
  assert.equal(actionLabel(summary), 'Summarize', `The ${source} summary chip is not labelled as drafting replies`)
}
const email = quickActionsFor('email')
assert.deepEqual(email.map(actionLabel), ['Draft replies', 'Summarize', 'Needs me'], 'Email chips keep their labels')
assert.equal(actionLabel('Draft a reply to the latest message.'), 'Draft replies')
assert.equal(actionLabel('Prepare a morning brief from email, messages, calendar, and documents.'), 'Summarize')
assert.equal(actionLabel('Turn the latest updates into tasks.'), 'Make tasks')
console.log('Quick-action chips that summarize are labelled Summarize even when they mention replies.')
