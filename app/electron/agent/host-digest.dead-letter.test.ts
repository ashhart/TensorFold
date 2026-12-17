import assert from 'node:assert/strict'
import { buildHostDigest } from './host-digest.ts'

const NOW = 1_000_000_000_000
const recent = NOW - 3_600_000

// A dead-lettered job failed for good, so the brief lists it under "Needs attention" like a failed one.
const md = buildHostDigest({
  now: NOW,
  dateLabel: 'Wed',
  jobs: [
    { kind: 'automation', status: 'dead_letter', label: 'Nightly sync', updatedAt: recent },
    { kind: 'agent', status: 'failed', label: 'Build check', finishedAt: recent },
    { kind: 'agent', status: 'cancelled', label: 'Stopped run', finishedAt: recent },
  ],
})
assert.doesNotMatch(md, /No activity to report/)
assert.match(md, /^2 need you$/m)
assert.match(md, /- \[automation\] Nightly sync — dead letter/)
assert.match(md, /- \[agent\] Build check — failed/)
assert.doesNotMatch(md, /Stopped run/)
console.log('host-digest: dead-lettered jobs need attention')
