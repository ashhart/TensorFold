import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../../reading/reading-test-harness'
import * as time from './google-calendar-time'

const prepared: any[] = []
const api = { googleWorkspacePrepareAction: async (_account: string, action: unknown) => { prepared.push(action); return { id: `review-${prepared.length}` } } }
const requests = { busy: '', error: '', run: async (_name: string, work: () => Promise<unknown>, apply: (result: unknown) => void) => { apply(await work()); return true } }
const hooks = harness()
const { GoogleCalendarEditor } = load('src/components/settings/connectors/google/GoogleCalendarEditor.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../../lib/ipc': { api }, '../../../ui': { Button: 'button', Field: 'field', Input: 'input', Toggle: 'toggle' },
  './useGoogleAccountRequest': { useGoogleAccountRequest: () => requests }, './google-calendar-time': time, './GoogleDateTimeField': { GoogleDateTimeField: 'datetime' },
})
const account = { id: 'account-a', email: 'owner@example.test', capabilities: ['calendar.write'], revision: 1 }
const calendar = { id: 'primary', summary: 'Work', timeZone: 'UTC', accessRole: 'owner' }
const event = { id: 'event-1', calendarId: 'primary', title: 'Planning', start: '2026-03-02T10:00:00Z', end: '2026-03-02T11:00:00Z', timeZone: 'UTC', etag: '"v1"', attendees: ['guest@example.test'], untrustedContent: true }
const render = () => { const tree = hooks.render(() => GoogleCalendarEditor({ account, calendar, event, refresh: async () => {}, close: () => {} })); hooks.flush(); return tree }
const cancel = (tree: unknown) => find(tree, (node) => node.type === 'button' && text(node) === 'Review event cancellation')
const choose = (value: string) => find(render(), (node) => node.type === 'select').props.onChange({ target: { value } })
choose('none')
cancel(render()).props.onClick(); await settle()
assert.equal(prepared.length, 1)
assert.equal(prepared[0].sendUpdates, 'none')
assert.equal(cancel(render()).props.disabled, true, 'the same cancellation is not prepared twice')
choose('all')
assert.equal(cancel(render()).props.disabled, false, 'A cancellation that notifies guests can be prepared after one that does not')
cancel(render()).props.onClick(); await settle()
assert.deepEqual(prepared.map((action) => [action.kind, action.eventId, action.sendUpdates]), [['calendar.delete', 'event-1', 'none'], ['calendar.delete', 'event-1', 'all']])
assert.equal(cancel(render()).props.disabled, true)
console.log('PASS a cancellation can be prepared again after changing the guest update choice')
