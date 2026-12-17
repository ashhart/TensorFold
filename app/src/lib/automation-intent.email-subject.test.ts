import assert from 'node:assert/strict'
import { parseAutomationIntent } from './automation-intent'

const delivery = (text: string) => {
  const intent = parseAutomationIntent(text, 'UTC')
  return { deliverTo: intent.deliverTo, byEmail: intent.matched.includes('delivers by email'), prompt: intent.prompt }
}

// Email as the task's subject keeps Inbox delivery; email delivery without a chosen recipient refuses to save.
for (const [text, prompt] of [
  ['daily at 9am, check my email for invoices from Acme', 'check my email for invoices from Acme'],
  ['every hour, triage my email and flag anything urgent', 'triage my email and flag anything urgent'],
  ['every morning summarize the email thread about the launch', 'summarize the email thread about the launch'],
  ['daily at 5pm list unread e-mail from the support queue', 'list unread e-mail from the support queue'],
]) assert.deepEqual(delivery(text), { deliverTo: 'inbox', byEmail: false, prompt }, text)

// Email as the delivery verb, or "by email", still delivers by email.
for (const text of [
  'daily at 9am, email me a summary of my calendar',
  'every day at 8am e-mail the summary',
  'every morning summarize the news and email it to me',
  'daily at 7am send the weather by email',
  'every hour summarize alerts to my inbox by email',
  'every morning send me the outcome',
]) assert.equal(delivery(text).deliverTo, 'email', text)

assert.equal(delivery('every hour check my email and text me anything urgent').deliverTo, 'telegram')

console.log('automation-intent: email as the task subject does not set email delivery')
