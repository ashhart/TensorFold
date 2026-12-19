import assert from 'node:assert/strict'
import { pullPercent } from './engine-format'
import type { PullProgress } from './types'

const GB = 1_000_000_000
function pull(receivedBytes: number, totalBytes: number | null, state: PullProgress['state'] = 'running'): PullProgress {
  return {
    repo: 'Fixture/Model', revision: null, state, phase: '', receivedBytes, totalBytes, lastLine: null, message: null, startedAt: 0, finishedAt: null,
  }
}

// pull_percent_never_reports_100_before_the_last_byte: 200 MB of a 40 GB download are still missing.
{
  assert.equal(pullPercent(pull(39.8 * GB, 40 * GB)), 99)
  assert.equal(pullPercent(pull(40 * GB - 1, 40 * GB)), 99)
  assert.equal(pullPercent(pull(995, 1_000)), 99)
  assert.equal(pullPercent(pull(39.9 * GB, 40 * GB, 'failed')), 99, 'a failed download is not shown as complete')
  assert.equal(pullPercent(pull(39.9 * GB, 40 * GB, 'cancelled')), 99)
  assert.equal(pullPercent(pull(39.9 * GB, 40 * GB, 'queued')), 99)
}

// Every byte count short of the total stays below 100, and the percent never decreases as bytes arrive.
{
  let previous = 0
  for (let received = 0; received < 10_000; received++) {
    const percent = pullPercent(pull(received, 10_000))!
    assert.ok(percent < 100 && percent >= previous, `${received} bytes -> ${percent}%`)
    previous = percent
  }
  assert.equal(pullPercent(pull(10_000, 10_000)), 100)
}

// Controls: complete, over-reported, verifying and done pulls show 100; ordinary progress is unchanged.
{
  assert.equal(pullPercent(pull(40 * GB, 40 * GB)), 100)
  assert.equal(pullPercent(pull(41 * GB, 40 * GB)), 100)
  assert.equal(pullPercent(pull(39.9 * GB, 40 * GB, 'verifying')), 100)
  assert.equal(pullPercent(pull(39.9 * GB, 40 * GB, 'done')), 100)
  assert.equal(pullPercent(pull(10 * GB, 40 * GB)), 25)
  assert.equal(pullPercent(pull(0, 40 * GB)), 0)
  assert.equal(pullPercent(pull(5 * GB, null)), null)
  assert.equal(pullPercent(pull(5 * GB, 0)), null)
}

console.log('pull percent: a download shows 100% only once every byte has arrived')
