import assert from 'node:assert/strict'
import { GoogleCalendar } from './calendar'
import { GoogleGmail } from './gmail'
import { googlePage } from './validation'

const urls: string[] = []
const accounts = {
  withAccess: async (_id: string, _capability: string, run: (token: string, revision: number, signal?: AbortSignal) => Promise<unknown>) => run('token', 1),
  transport: { json: async (url: string) => { urls.push(url); return { items: [], messages: [] } } },
}
await new GoogleGmail(accounts as any).listMessages('account-a', { query: 'from:team', pageToken: '' })
await new GoogleCalendar(accounts as any).listCalendars('account-a', { limit: 5, pageToken: '' })
await new GoogleCalendar(accounts as any).listEvents('account-a', { calendarId: 'primary', timeMin: '2026-12-01T00:00:00Z', timeMax: '2026-12-31T00:00:00Z', pageToken: '' })
assert.deepEqual(urls.map(url => new URL(url).searchParams.get('pageToken')), [null, null, null], 'an empty page token reads the first page')
assert.equal(new URL(urls[1]).searchParams.get('maxResults'), '5')
assert.deepEqual(googlePage(20, 'next-page-token'), { maxResults: '20', pageToken: 'next-page-token' })
for (const bad of [' ', 'a'.repeat(2049), 'a\0b']) assert.throws(() => googlePage(20, bad), /Invalid page token/)
console.log('google empty page token: first page')
