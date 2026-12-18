// Run: jiti src/lib/automation-intent.delivery-words.test.ts
import assert from 'node:assert/strict'
import { parseAutomationIntent } from './automation-intent'

// A delivery verb used as the task's subject stays in the saved instruction.
for (const [input, prompt] of [
  ['every hour, triage my email and flag anything urgent', 'triage my email and flag anything urgent'],
  ['daily at 9am, check my email for invoices from Acme', 'check my email for invoices from Acme'],
  ['every morning, summarize the message from my manager', 'summarize the message from my manager'],
  ['every 2 hours proofread the text of the release notes', 'proofread the text of the release notes'],
  ['every day count how many items we send per release', 'count how many items we send per release'],
] as const) {
  assert.equal(parseAutomationIntent(input, 'UTC').prompt, prompt, input)
}

// Delivery phrasing with a recipient or object is still removed.
for (const [input, prompt] of [
  ['daily at 8am summarize the news and email me', 'summarize the news'],
  ['every morning summarize alerts and send it to me', 'summarize alerts'],
  ['every hour check the build and text me', 'check the build'],
  ['every day summarize open issues and send the summary to slack', 'summarize open issues'],
  ['every morning summarize alerts and deliver to my inbox', 'summarize alerts'],
] as const) {
  assert.equal(parseAutomationIntent(input, 'UTC').prompt, prompt, input)
}

console.log('automation-intent: email, message and text stay in the instruction unless they deliver the result')
