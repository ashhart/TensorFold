// Run: jiti src/lib/engine-format.bytes-rollover.test.ts
import assert from 'node:assert/strict'
import { formatBytes } from './engine-format'
import { downloadEstimate } from '../components/models/download-display'
import type { PullProgress } from './types'

const MIB = 1024 ** 2
const GIB = 1024 ** 3

// Rounding up to a unit boundary is written in the next unit, never as "1024 MB" or "1024 KB".
assert.equal(formatBytes(1023.75 * MIB), '1.0 GB', 'a value just under 1 GiB reads 1.0 GB')
assert.equal(formatBytes(GIB - 1), '1.0 GB')
assert.equal(formatBytes(1023.75 * 1024), '1 MB', 'a value just under 1 MiB reads 1 MB')
assert.equal(formatBytes(MIB - 1), '1 MB')

// Controls: values away from a boundary keep their existing text.
for (const [value, text] of [[0, '0 KB'], [-5, '0 KB'], [2048, '2 KB'], [1023.4 * 1024, '1023 KB'], [MIB, '1 MB'], [512 * MIB, '512 MB'],
  [1023.4 * MIB, '1023 MB'], [GIB, '1.0 GB'], [1.6 * GIB, '1.6 GB'], [Number.NaN, '?']] as const) {
  assert.equal(formatBytes(value), text, String(value))
}

// A measured download rate just under 1 MiB/s is shown as 1 MB/s.
const pull = { repo: 'Org/A', revision: null, state: 'running', phase: '', receivedBytes: GIB, totalBytes: 4 * GIB, lastLine: null, message: null,
  startedAt: 0, finishedAt: null, updatedAt: 1_000, bytesPerSecond: 1023.8 * 1024, etaSeconds: null } as PullProgress
assert.equal(downloadEstimate(pull, 1_000), '1 MB/s')

console.log('engine-format: byte sizes roll over to the next unit when rounding reaches it')
