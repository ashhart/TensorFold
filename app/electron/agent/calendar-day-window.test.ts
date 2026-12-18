import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { makeCalendarSource, scanCalendarEvents } from './calendar-connector'

const savedTimeZone = process.env.TZ
process.env.TZ = 'America/New_York'
const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'calendar-day-window-'))
try {
  assert.equal(new Date(2026, 2, 9).getTime() - new Date(2026, 2, 8).getTime(), 23 * 3_600_000, 'the fixture zone has a 23-hour spring day')
  const file = path.join(directory, 'day-window.ics')
  await fs.writeFile(file, [
    'BEGIN:VCALENDAR', 'VERSION:2.0',
    'BEGIN:VEVENT', 'UID:spring-last', 'SUMMARY:Spring last hour',
    'DTSTART:20260308T233000', 'DTEND:20260308T234500', 'END:VEVENT',
    'BEGIN:VEVENT', 'UID:following-day', 'SUMMARY:Following day',
    'DTSTART:20260309T003000', 'DTEND:20260309T004500', 'END:VEVENT',
    'BEGIN:VEVENT', 'UID:last-hour', 'SUMMARY:Last hour',
    'DTSTART:20261101T233000', 'DTEND:20261101T234500', 'END:VEVENT',
    'BEGIN:VEVENT', 'UID:after-autumn', 'SUMMARY:After autumn',
    'DTSTART:20261102T003000', 'DTEND:20261102T004500', 'END:VEVENT',
    'END:VCALENDAR',
  ].join('\n'), 'utf8')
  const settings = { sources: [makeCalendarSource(file)], maxEvents: 20, lastSyncAt: null }
  const titles = async (day: string) => (await scanCalendarEvents(settings, { day })).events.map(event => event.title)
  assert.deepEqual(await titles('2026-03-08'), ['Spring last hour'], 'a 23-hour day ends at the next local midnight')
  assert.deepEqual(await titles('2026-03-09'), ['Following day'])
  assert.deepEqual(await titles('2026-11-01'), ['Last hour'], 'a 25-hour day keeps its last local hour')
  assert.deepEqual(await titles('2026-11-02'), ['After autumn'])
} finally {
  await fs.rm(directory, { recursive: true, force: true })
  if (savedTimeZone === undefined) delete process.env.TZ
  else process.env.TZ = savedTimeZone
}
console.log('Calendar day queries cover exactly one local calendar day across daylight-saving changes.')
