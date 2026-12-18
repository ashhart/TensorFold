import assert from 'node:assert/strict'
import { parseAutomationIntent } from './automation-intent'

const delivery = (text: string) => {
  const intent = parseAutomationIntent(text, 'UTC')
  return { deliverTo: intent.deliverTo, byEmail: intent.matched.includes('delivers by email') }
}

// A word that merely ends in "me" after "send" does not name the user as an email recipient.
for (const text of [
  'every hour, send the outcome to slack',
  'daily at 9am summarize the build outcome and send it home',
  'every morning send some highlights to the team channel',
  'daily at 6pm send the release timeframe to the wiki',
]) assert.deepEqual(delivery(text), { deliverTo: 'inbox', byEmail: false }, text)

// Sending to "me", or naming email, still delivers by email.
for (const text of [
  'every morning send me the outcome',
  'daily at 9am summarize my inbox and send it to me',
  'at 6:30 pm sending me the standup notes',
  'daily at 9am, email me a summary of my calendar',
  'every day at 8am e-mail the summary',
]) assert.deepEqual(delivery(text), { deliverTo: 'email', byEmail: true }, text)

// Telegram phrasing keeps priority over a "send ... me" match.
assert.equal(parseAutomationIntent('daily at 9am send the outcome and text me', 'UTC').deliverTo, 'telegram')

console.log('automation-intent send me: ok')
