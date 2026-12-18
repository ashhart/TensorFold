import assert from 'node:assert/strict'
import { appendFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const home = path.join(os.tmpdir(), `vontra-audit-torn-${process.pid}-${Date.now()}`)
process.env.VONTRA_HOME = home
delete process.env.VONTRA_STRICT_AUDIT
mkdirSync(home, { recursive: true, mode: 0o700 })

const { auditEvent, getLastAuditError } = await import('./audit.ts')
const log = path.join(home, 'security-events.jsonl')
const rows = (): string[] => readFileSync(log, 'utf8').split('\n')
const last = (): any => JSON.parse(rows().at(-2)!)
const quiet = console.warn
console.warn = () => {}

try {
  await auditEvent('audit.torn.before')
  const before = last()
  const fragment = '{"kind":"audit.torn.partial","prevHash":"' + before.hash.slice(0, 12)
  appendFileSync(log, fragment)

  await auditEvent('audit.torn.after')
  assert.equal(rows().at(-1), '', 'the log still ends with a newline')
  assert.equal(rows().at(-3), fragment, 'the torn fragment keeps its own line')
  const after = last()
  assert.equal(after.kind, 'audit.torn.after', 'the first record after a torn line parses on its own')
  assert.equal(after.prevHash, `unreadable:${before.hash}`, 'it still records the unreadable tail against the anchor')

  await auditEvent('audit.torn.next')
  assert.equal(last().prevHash, after.hash, 'the chain resumes on the next record')

  const complete = rows().slice(0, -1)
  writeFileSync(log, complete.join('\n'), { mode: 0o600 })
  await auditEvent('audit.torn.no_newline')
  const resumed = last()
  assert.equal(resumed.kind, 'audit.torn.no_newline')
  assert.equal(resumed.prevHash, JSON.parse(complete.at(-1)!).hash, 'a whole record missing its newline still links')

  await auditEvent('audit.torn.plain')
  assert.equal(rows().filter((row) => !row).length, 1, 'an intact log gets no blank lines')
  assert.equal(getLastAuditError(), null)
  console.log('PASS audit: the first record after a torn last line is written on its own line and parses')
} finally {
  console.warn = quiet
  rmSync(home, { recursive: true, force: true })
}
