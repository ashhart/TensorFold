import assert from 'node:assert/strict'
import { googleEventBody, validatedGoogleAction } from './action-validation'
import type { GoogleWorkspaceAction, GoogleWorkspaceEventContent } from '../../../shared/google-workspace'

const event: GoogleWorkspaceEventContent = {
  title: 'Renamed sync', start: '2026-10-16T10:00:00Z', end: '2026-10-16T11:00:00Z', timeZone: 'UTC',
  attendees: ['person@example.com'], sendUpdates: 'none',
}
const body = (input: GoogleWorkspaceEventContent, kind: 'calendar.create' | 'calendar.update' = 'calendar.update') => {
  const request: GoogleWorkspaceAction = kind === 'calendar.update'
    ? { kind, calendarId: 'primary', eventId: 'event1', etag: '"v1"', event: input }
    : { kind, calendarId: 'primary', event: input }
  const action = validatedGoogleAction(request)
  if (action.kind !== 'calendar.create' && action.kind !== 'calendar.update') throw new Error(`unexpected ${action.kind}`)
  return googleEventBody(action.event)
}

const moved = body(event)
assert.equal('description' in moved, false, 'an update that leaves out the description keeps the current one')
assert.deepEqual(moved.start, { dateTime: '2026-10-16T10:00:00Z', timeZone: 'UTC' })
assert.deepEqual(moved.attendees, [{ email: 'person@example.com' }])
assert.equal(body({ ...event, description: '' }).description, '', 'an explicit empty description still clears it')
assert.equal(body({ ...event, description: 'Agenda: review' }).description, 'Agenda: review')
assert.equal('description' in body(event, 'calendar.create'), false)
assert.equal(body({ ...event, description: 'Notes' }, 'calendar.create').description, 'Notes')
console.log('google event body: an omitted description is not sent')
