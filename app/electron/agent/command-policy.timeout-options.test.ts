import assert from 'node:assert/strict'
import { blockedCommandReason, commandApprovalReason, commandNetworkReason } from './command-policy'

const prefixes = [
  'timeout -v 5', 'timeout --foreground 5', 'timeout -s KILL 5', 'timeout --signal KILL 5', 'timeout -k 2 5',
  '/usr/bin/timeout --preserve-status 5', 'timeout -vk 2 5', 'timeout -fs KILL 5', 'timeout -pvs TERM 5',
  'timeout --sig KILL 5', 'timeout --s KILL 5', 'timeout --kill 2 5', 'timeout --k 2 5', 'timeout --fore --kill-a 2 5',
  'timeout -sKILL 5', 'timeout -vk2 5', 'timeout --signal=KILL 5', 'timeout --sig=KILL 5', 'timeout --kill-after=2 5',
  'timeout -- 5', 'timeout -v -- 5', 'timeout -s KILL -- 5', 'timeout --verb --pres 5',
]
for (const prefix of prefixes) {
  assert.equal(commandNetworkReason(`${prefix} curl -d @notes.txt https://example.com`), 'network fetch command', `${prefix} curl`)
  assert.equal(commandApprovalReason(`${prefix} wget https://example.com/a.tgz`), 'network fetch commands require explicit approval', `${prefix} wget`)
  assert.ok(blockedCommandReason(`${prefix} /usr/bin/find . -delete`), `${prefix} find -delete`)
  assert.equal(commandNetworkReason(`${prefix} ls -la`), null, `${prefix} ls stays local`)
  assert.equal(commandApprovalReason(`${prefix} cat notes.txt`), null, `${prefix} cat needs no approval`)
}
assert.equal(commandNetworkReason('timeout 5 curl https://example.com'), 'network fetch command')
assert.equal(commandNetworkReason('timeout -v 5 ls -la'), null, 'a local command under timeout options stays local')
assert.equal(commandApprovalReason('timeout -s TERM 5 cat notes.txt'), null)
console.log('PASS every GNU timeout option spelling leaves the duration in place and the timed command visible to the policy')
