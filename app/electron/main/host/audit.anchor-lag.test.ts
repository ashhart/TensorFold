import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { promises as fsp, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const home = path.join(os.tmpdir(), `vontra-audit-lag-${process.pid}-${Date.now()}`)
process.env.VONTRA_HOME = home
delete process.env.VONTRA_STRICT_AUDIT
mkdirSync(home, { recursive: true, mode: 0o700 })

const { auditEvent, getLastAuditError } = await import('./audit.ts')
const log = path.join(home, 'security-events.jsonl')
const anchor = path.join(home, 'security-events.anchor.json')
const events = (): any[] => readFileSync(log, 'utf8').trimEnd().split('\n').filter(Boolean).map((line) => JSON.parse(line))
const anchored = (): string => JSON.parse(readFileSync(anchor, 'utf8')).lastHash

const realRename = fsp.rename
let failAnchorRenames = 0
fsp.rename = (async (from: any, to: any) => {
  if (String(to) === anchor && failAnchorRenames > 0) { failAnchorRenames--; throw Object.assign(new Error('synthetic anchor write failure'), { code: 'EIO' }) }
  return realRename(from, to)
}) as typeof fsp.rename
const quiet = console.warn
console.warn = () => {}

try {
  await auditEvent('audit.lag.first')
  const first = events().at(-1)
  assert.equal(anchored(), first.hash)

  failAnchorRenames = 1
  await auditEvent('audit.lag.anchor_failed')
  const appended = events().at(-1)
  assert.equal(appended.prevHash, first.hash)
  assert.match(String(getLastAuditError()), /synthetic anchor write failure/)
  assert.equal(anchored(), first.hash, 'precondition: the anchor still names the earlier record')

  await auditEvent('audit.lag.next')
  const next = events().at(-1)
  assert.equal(next.prevHash, appended.hash, 'a lagging anchor after a failed anchor write is not a rewind')
  assert.equal(anchored(), next.hash)
  assert.equal(getLastAuditError(), null)

  failAnchorRenames = 2
  await auditEvent('audit.lag.twice_one')
  await auditEvent('audit.lag.twice_two')
  const behind = events().at(-1)
  assert.equal(anchored(), next.hash, 'precondition: two failed anchor writes in a row')
  await auditEvent('audit.lag.recovered')
  assert.equal(events().at(-1).prevHash, behind.hash, 'an anchor two records behind is still an extension of the log')

  const lines = readFileSync(log, 'utf8').trimEnd().split('\n')
  const removed = JSON.parse(lines.at(-1)!).hash
  writeFileSync(log, lines.slice(0, -2).join('\n') + '\n', { mode: 0o600 })
  await auditEvent('audit.lag.after_rewind')
  assert.equal(events().at(-1).prevHash, `rewound:${removed}`, 'removing the anchored records is still a rewind')

  // Retaining the anchored record is insufficient when any later link or stored hash is damaged.
  await auditEvent('audit.suffix.anchor')
  const checkpoint = readFileSync(anchor, 'utf8')
  failAnchorRenames = 2
  await auditEvent('audit.suffix.middle')
  await auditEvent('audit.suffix.tail')
  const intact = readFileSync(log, 'utf8').trimEnd().split('\n')
  const anchorHash = JSON.parse(checkpoint).lastHash
  const rehash = (record: any) => {
    const { hash: _hash, ...body } = record
    return JSON.stringify({ ...body, hash: createHash('sha256').update(JSON.stringify(body)).digest('hex') })
  }
  const controls: Record<string, (rows: string[]) => void> = {
    missing: rows => { rows.splice(-2, 1) },
    malformed: rows => { rows[rows.length - 2] = '{' },
    blank: rows => { rows.splice(rows.length - 1, 0, '') },
    content: rows => { const record = JSON.parse(rows.at(-2)!); record.kind = 'changed'; rows[rows.length - 2] = JSON.stringify(record) },
    link: rows => { const record = JSON.parse(rows.at(-1)!); record.prevHash = 'broken-link'; rows[rows.length - 1] = rehash(record) },
    anchor: rows => { const record = JSON.parse(rows.at(-3)!); record.kind = 'changed'; rows[rows.length - 3] = JSON.stringify(record) },
    hash: rows => { const record = JSON.parse(rows.at(-1)!); record.hash = 'wrong-hash'; rows[rows.length - 1] = JSON.stringify(record) },
  }
  for (const [name, damage] of Object.entries(controls)) {
    const rows = [...intact]
    damage(rows)
    writeFileSync(log, rows.join('\n') + '\n', { mode: 0o600 })
    writeFileSync(anchor, checkpoint, { mode: 0o600 })
    await auditEvent(`audit.suffix.${name}`)
    const last = JSON.parse(readFileSync(log, 'utf8').trimEnd().split('\n').at(-1)!)
    assert.equal(last.prevHash, `rewound:${anchorHash}`, `damaged ${name} suffix retains a discontinuity signal`)
  }

  console.log('PASS audit: a lagging anchor from a failed anchor write chains to the log tail; a real rewind is still recorded')
} finally {
  fsp.rename = realRename
  console.warn = quiet
  rmSync(home, { recursive: true, force: true })
}
