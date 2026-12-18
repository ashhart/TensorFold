import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'

const source = readFileSync('electron/agent/token-usage.ts', 'utf8') + '\nexports.aggregateEvents = aggregateEvents;\n'
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true } }).outputText
const loaded = { exports: {} as any }
const requireNode = createRequire(import.meta.url)
new Function('require', 'module', 'exports', compiled)((id: string) => { assert.ok(id.startsWith('node:'), `Reviewed runtime import ${id}`); return requireNode(id) }, loaded, loaded.exports)
const { aggregateEvents } = loaded.exports

const previousTz = process.env.TZ
try {
  process.env.TZ = 'Asia/Jerusalem'
  const tokens = { total: 100, input: 100, output: 0, cacheCreation: 0, cacheRead: 0, cached: 0, reasoning: 0 }
  const event = (at: string) => ({ ts: Date.parse(at), account: 'codex', model: 'fixture-model', tokens: { ...tokens } })
  const events = [event('2026-03-22T23:30:00+02:00'), event('2026-03-23T00:30:00+02:00')]
  const week = (now: string) => aggregateEvents(events, new Date(now)).windows.week

  const snapshot = aggregateEvents(events, new Date('2026-03-29T12:00:00+03:00'))
  assert.equal(snapshot.windows.week.startAt, Date.parse('2026-03-23T00:00:00+02:00'), 'Week starts at local Monday midnight after a Friday DST change')
  assert.equal(snapshot.windows.week.total, 100)
  assert.equal(snapshot.windows.week.accounts[0].total, 100)
  assert.equal(snapshot.windows.week.models[0].total, 100)
  assert.equal(snapshot.windows.all.total, 200)
  assert.equal(new Date(snapshot.windows.week.startAt).getHours(), 0)

  const ordinary = week('2026-03-22T12:00:00+02:00')
  assert.equal(ordinary.startAt, Date.parse('2026-03-16T00:00:00+02:00'))
  assert.equal(new Date(ordinary.startAt).getHours(), 0)
  const monday = week('2026-03-30T12:00:00+03:00')
  assert.equal(monday.startAt, Date.parse('2026-03-30T00:00:00+03:00'))
  assert.equal(new Date(monday.startAt).getHours(), 0)
  console.log('Weekly token usage starts at local Monday midnight across a midweek DST transition')
} finally {
  if (previousTz === undefined) delete process.env.TZ
  else process.env.TZ = previousTz
}
