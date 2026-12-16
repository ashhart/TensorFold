import assert from 'node:assert/strict'
import { GoogleCalendar } from './calendar'
import { googleResourceId } from './validation'

const birthdays = 'addressbook#contacts@group.v.calendar.google.com'
const holidays = 'en.usa#holiday@group.v.calendar.google.com'
assert.equal(googleResourceId(birthdays, 'calendar ID'), 'addressbook%23contacts%40group.v.calendar.google.com')
assert.equal(googleResourceId(holidays, 'calendar ID'), 'en.usa%23holiday%40group.v.calendar.google.com')
for (const bad of ['a/b', 'a?b', 'a%23b', 'a b', '..', 'a\\b']) assert.throws(() => googleResourceId(bad, 'calendar ID'), /Invalid calendar ID/, bad)

const urls: string[] = []
const accounts = {
  withAccess: async (_id: string, _capability: string, run: (token: string, revision: number, signal?: AbortSignal) => Promise<unknown>) => run('token', 1),
  transport: { json: async (url: string) => { urls.push(url); return { items: [{ id: 'e1', summary: 'Birthday' }] } } },
}
const calendar = new GoogleCalendar(accounts as any)
const page = await calendar.listEvents('account-a', { calendarId: birthdays, timeMin: '2026-12-01T00:00:00Z', timeMax: '2026-12-31T00:00:00Z' })
assert.equal(page.items[0].calendarId, birthdays)
assert.equal(new URL(urls[0]).pathname, '/calendar/v3/calendars/addressbook%23contacts%40group.v.calendar.google.com/events')
console.log('google calendar ids with #: ok')
