import assert from 'node:assert/strict'
import type { GoogleWorkspaceCalendar, GoogleWorkspacePage } from '../../../../../shared/google-workspace'
import * as time from './google-calendar-time'
import { find, harness, jsx, load, settle, text } from '../../../reading/reading-test-harness'

const hook = harness()
const primary = { id: 'primary', summary: 'Personal', accessRole: 'owner' }
const team = { id: 'team', summary: 'Team', accessRole: 'writer' }
const archive = { id: 'archive', summary: 'Archive', accessRole: 'reader' }
let pages: Record<string, GoogleWorkspacePage<GoogleWorkspaceCalendar>> = { first: { items: [primary, team] } }
const calendarCalls: Array<string | undefined> = [], eventCalls: string[] = [], availabilityCalls: string[][] = []
let laterPage: (() => Promise<GoogleWorkspacePage<GoogleWorkspaceCalendar>>) | undefined
const api = {
  googleWorkspaceCalendars: async (_id: string, query: { pageToken?: string }) => {
    calendarCalls.push(query.pageToken)
    return query.pageToken && laterPage ? laterPage() : pages[query.pageToken || 'first']
  },
  googleWorkspaceEvents: async (_id: string, query: { calendarId: string }) => {
    eventCalls.push(query.calendarId); return { items: [] }
  },
  googleWorkspaceAvailability: async (_id: string, query: { calendarIds: string[] }) => {
    availabilityCalls.push(query.calendarIds); return { calendars: [] }
  },
}
const Button = (props: any) => jsx.jsx('button', props, undefined)
const imports = { react: hook.hooks, 'react/jsx-runtime': jsx, '../../../../lib/ipc': { api }, '../../../ui': { Button }, './google-calendar-time': time }
const { useGoogleAccountRequest } = load('src/components/settings/connectors/google/useGoogleAccountRequest.ts', imports)
const { GoogleCalendarReader } = load('src/components/settings/connectors/google/GoogleCalendarReader.tsx', {
  ...imports, './useGoogleAccountRequest': { useGoogleAccountRequest }, './GoogleCalendarEditor': { GoogleCalendarEditor: () => null },
  './GoogleDateTimeField': { GoogleDateTimeField: () => null },
})
let account = { id: 'account-a', email: 'person@example.com', revision: 1, capabilities: ['calendar.read', 'calendar.write'], status: 'connected', connectedAt: 0 }
const render = () => hook.render(() => GoogleCalendarReader({ account, refresh: async () => {} }))
const picker = () => find(render(), (node) => node.type === 'select' && node.props['aria-label'] === 'Google calendar')
const button = (label: string) => find(render(), (node) => node.type === Button && text(node) === label)
const reload = async () => { render(); hook.flush(); await settle() }
const refresh = async () => { calendarCalls.length = 0; button('Refresh calendars').props.onClick(); await settle() }
const choose = (id: string) => picker().props.onChange({ target: { value: id } })

await reload()
assert.equal(picker().props.value, 'primary', 'Mount chooses the first listed calendar')
choose('team')
await refresh()
assert.equal(picker().props.value, 'team', 'A first-page selection survives refresh')
account = { ...account, revision: 2 }
await reload()
assert.equal(picker().props.value, 'team', 'A first-page selection survives a revision reload')

pages = { first: { items: [primary], nextPageToken: 'two' }, two: { items: [primary, team], nextPageToken: 'three' }, three: { items: [archive] } }
await refresh()
assert.equal(picker().props.value, 'team', 'Refresh finds the selected calendar on page two')
assert.deepEqual(calendarCalls, [undefined, 'two'], 'Reload stops searching once the selection is found')
assert.equal(picker().props.children[1].length, 2, 'Overlapping pages do not duplicate calendars')
button('More calendars').props.onClick()
await settle()
assert.equal(picker().props.value, 'team', 'Manual pagination keeps the selection')
choose('archive')
await refresh()
assert.equal(picker().props.value, 'archive', 'A selection loaded manually from a later page survives refresh')
assert.deepEqual(calendarCalls, [undefined, 'two', 'three'])
choose('team')
calendarCalls.length = 0
account = { ...account, revision: 3 }
await reload()
assert.equal(picker().props.value, 'team', 'A page-two selection survives a revision reload')
assert.deepEqual(calendarCalls, [undefined, 'two'])
for (const label of ['View events', 'Check availability']) { button(label).props.onClick(); await settle() }
assert.deepEqual(eventCalls, ['team'])
assert.deepEqual(availabilityCalls, [['team']])
assert.equal(button('New event').props.disabled, false, 'The selected writable calendar remains available')

let finishPage!: (page: GoogleWorkspacePage<GoogleWorkspaceCalendar>) => void
laterPage = () => new Promise((resolve) => { finishPage = resolve })
button('Refresh calendars').props.onClick()
await settle()
assert.equal(picker().props.value, 'team', 'The selection stays put while a later page is pending')
assert.equal(button('View events').props.disabled, true, 'Actions wait for reconciliation')
finishPage(pages.two)
await settle()
assert.equal(picker().props.value, 'team')
laterPage = async () => { throw new Error('Calendar list unavailable') }
await refresh()
assert.equal(picker().props.value, 'team', 'A failed page does not confirm the selection is gone')
assert.ok(find(render(), (node) => node.props?.role === 'alert'))

laterPage = () => new Promise((resolve) => { finishPage = resolve })
button('Refresh calendars').props.onClick()
await settle()
const stalePage = finishPage
laterPage = undefined
pages.first = { items: [primary] }
account = { ...account, revision: 4 }
await reload()
assert.equal(picker().props.value, 'primary')
stalePage({ items: [team] })
await settle()
assert.equal(picker().props.value, 'primary', 'A stale paginated reload cannot replace a newer revision')
pages.first = { items: [primary], nextPageToken: 'two' }
await refresh()
button('More calendars').props.onClick()
await settle()
choose('team')
pages.two = { items: [], nextPageToken: 'three' }
await refresh()
assert.equal(picker().props.value, 'primary', 'An absent selection falls back after every page is checked')
assert.deepEqual(calendarCalls, [undefined, 'two', 'three'], 'An empty middle page is not the end of the list')
pages = { first: { items: [] } }
await refresh()
assert.equal(picker().props.value, '', 'An empty complete list clears a vanished selection')
assert.equal(button('View events').props.disabled, true)
assert.equal(button('Check availability').props.disabled, true)
assert.equal(button('New event').props.disabled, true)
hook.cleanup()
console.log('Calendar reload preserves later-page selections and falls back only after confirmed absence.')
