import assert from 'node:assert/strict'
import type { PullProgress } from '../../lib/types'
import { downloadEstimate } from './download-display'

const base: PullProgress = { repo: 'Org/Example', revision: null, state: 'running', phase: 'Downloading Org/Example', receivedBytes: 1024 ** 3, totalBytes: 4 * 1024 ** 3, lastLine: null, message: null, startedAt: 0, finishedAt: null, updatedAt: 5000, bytesPerSecond: 1024 ** 2, etaSeconds: 3020 }
const left = (etaSeconds: number) => downloadEstimate({ ...base, etaSeconds }, 5000)?.replace('1 MB/s · about ', '').replace(' left', '')

assert.equal(left(7170), '2 hr 0 min', 'Just under two hours never reads as 1 hr 60 min')
assert.equal(left(3590), '1 hr 0 min', 'Just under an hour moves to hours instead of reading 60 min')
assert.equal(left(55), '1 min', 'Just under a minute moves to minutes instead of reading 60 sec')
for (const [seconds, expected] of [[1, '10 sec'], [19, '20 sec'], [50, '50 sec'], [51, '1 min'], [61, '2 min'], [3020, '51 min'], [3540, '59 min'], [3600, '1 hr 0 min'], [3601, '1 hr 1 min'], [5400, '1 hr 30 min'], [7200, '2 hr 0 min'], [7201, '2 hr 1 min']] as const) {
  assert.equal(left(seconds), expected, `${seconds} s`)
}
for (let seconds = 1; seconds <= 4 * 3600; seconds++) {
  const text = left(seconds)!
  const parts = /^(?:(\d+) hr )?(\d+) (min|sec)$/.exec(text)
  assert.ok(parts, `${seconds} s gives a readable estimate: ${text}`)
  assert.ok(Number(parts[2]) < 60, `${seconds} s never shows 60 or more of the smaller unit: ${text}`)
}
console.log('Download estimates carry rounded minutes and seconds into the next unit instead of showing 60.')
