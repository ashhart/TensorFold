import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { scanCalendarEvents, summarizeCalendarDay } from './calendar-connector'
import type { CalendarConnectorSettings } from './types'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'vontra-calendar-end-'))
const file = path.join(root, 'home.ics')
const settings: CalendarConnectorSettings = {
  sources: [{ id: 'cal', label: 'Home', path: file, kind: 'ics_file', enabled: true, createdAt: 1, updatedAt: 1, lastSyncAt: null, lastError: null }],
  maxEvents: 20,
  lastSyncAt: null,
}
const event = (uid: string, ...lines: string[]) => ['BEGIN:VEVENT', `UID:${uid}`, ...lines, 'END:VEVENT']
await fs.writeFile(file, [
  'BEGIN:VCALENDAR',
  ...event('trip', 'SUMMARY:Trip', 'DTSTART;VALUE=DATE:20261215', 'DTEND;VALUE=DATE:20261216'),
  ...event('late', 'SUMMARY:Late call', 'DTSTART:20261215T230000', 'DTEND:20261216T000000'),
  ...event('overnight', 'SUMMARY:Overnight', 'DTSTART:20261215T230000', 'DTEND:20261216T010000'),
  ...event('marker', 'SUMMARY:Midnight marker', 'DTSTART:20261216T000000'),
  ...event('instant', 'SUMMARY:Instant', 'DTSTART:20261216T000000', 'DTEND:20261216T000000'),
  ...event('today', 'SUMMARY:Today', 'DTSTART;VALUE=DATE:20261216', 'DTEND;VALUE=DATE:20261217'),
  ...event('archive', 'SUMMARY:Archive noon', 'DTSTART:19691215T120000'),
  ...event('archive-day', 'SUMMARY:Archive day', 'DTSTART;VALUE=DATE:19691215', 'DTEND;VALUE=DATE:19691216'),
  ...event('untimed', 'SUMMARY:Untimed'),
  'END:VCALENDAR',
].join('\n'), 'utf8')

try {
  const titles = async (day: string) => (await scanCalendarEvents(settings, { day })).events.map((e) => e.title).sort()
  assert.deepEqual(await titles('2026-12-16'), ['Instant', 'Midnight marker', 'Overnight', 'Today'], 'events that end at midnight stay on the previous day')
  assert.deepEqual(await titles('2026-12-15'), ['Late call', 'Overnight', 'Trip'])
  const summary = await summarizeCalendarDay(settings, { day: '2026-12-16' })
  assert.ok(!summary.summary.includes('Trip'), "yesterday's all-day event is not summarized as today's")
  assert.deepEqual(await titles('1969-12-16'), [], 'an event without DTEND before 1970 is not repeated on later days')
  assert.deepEqual(await titles('1969-12-15'), ['Archive day', 'Archive noon'])
  const archive = await summarizeCalendarDay(settings, { day: '1969-12-16' })
  assert.ok(archive.summary.startsWith('No calendar events found'), archive.summary)
  const epoch = await scanCalendarEvents(settings, { from: Date.UTC(1969, 11, 31, 12), to: Date.UTC(1970, 0, 1, 12) })
  assert.deepEqual(epoch.events.map((e) => e.title), [], 'an event with no DTSTART or DTEND is not placed at the epoch')
} finally {
  await fs.rm(root, { recursive: true, force: true })
}
