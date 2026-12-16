import assert from 'node:assert/strict'
import { liveJobIsActive } from './model'

for (const status of ['failed', 'dead letter', 'paused']) {
  assert.equal(liveJobIsActive(status), false, `${status} is not active`)
  assert.equal(liveJobIsActive(`${status} · unverifiable`), false, `${status} stays inactive when remote execution cannot be verified`)
}
for (const status of ['running', 'queued', 'stalled', 'waiting approval']) {
  assert.equal(liveJobIsActive(status), true, `${status} is active`)
  assert.equal(liveJobIsActive(`${status} · unverifiable`), true, `${status} stays active when remote execution cannot be verified`)
}
const rows = ['running', 'failed · unverifiable', 'paused · unverifiable', 'queued · unverifiable', 'dead letter · unverifiable']
assert.equal(rows.filter(liveJobIsActive).length, 2, 'The Live Jobs header counts only the running and queued rows as active')
console.log('Live jobs marked unverifiable keep the active state of their own status.')
