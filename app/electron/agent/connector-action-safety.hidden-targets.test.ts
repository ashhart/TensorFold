import assert from 'node:assert/strict'
import { outboundActionPreview } from './connector-action-safety'

const invitees = Array.from({ length: 8 }, (_, index) => `guest${index + 1}@example.com`)
const event = outboundActionPreview('calendar_create', { title: 'Launch review', attendees: invitees })!
assert.ok(event.target.includes('guest5@example.com'), 'the first five invitees are listed')
assert.ok(!event.target.includes('guest6@example.com'), 'the list stays bounded')
assert.ok(event.target.endsWith('(+3 more)'), 'the approver learns that three more people are invited')
assert.ok(event.text.includes('(+3 more)'), 'the headline carries the hidden invitee count too')

const longNames = Array.from({ length: 7 }, (_, index) => `${String(index).repeat(60)}@example.com`)
const crowded = outboundActionPreview('calendar_update', { title: 'Sync', attendees: longNames })!
assert.ok(crowded.target.length <= 200, 'the target stays within its bound')
assert.ok(crowded.target.endsWith('… (+2 more)'), 'a cut name list is marked and keeps its hidden invitee count')

const recipients = Array.from({ length: 12 }, (_, index) => `person${index}@example.com`).join(', ')
const email = outboundActionPreview('email_compose', { to: recipients, body: 'hi' })!
assert.equal(email.target.length, 200, 'a long recipient list is bounded')
assert.ok(email.target.endsWith('…'), 'a cut recipient list is visibly marked as incomplete')

const few = outboundActionPreview('calendar_create', { title: 'Pair', attendees: ['a@example.com', 'b@example.com'] })!
assert.equal(few.target, 'a@example.com, b@example.com', 'a short invitee list is shown unchanged')
assert.equal(outboundActionPreview('calendar_create', { title: 'Solo' })!.target, 'calendar')
assert.equal(outboundActionPreview('email_compose', { to: 'boss@example.com' })!.target, 'boss@example.com')

console.log('Outbound previews never hide that invitees or recipients were left out')
