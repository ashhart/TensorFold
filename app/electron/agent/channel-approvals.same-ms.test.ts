import assert from 'node:assert/strict'
import { createChannelApprovalRegistry } from './channel-approvals'

const realNow = Date.now
let clock = 1_700_000_000_000
Date.now = () => clock
try {
  const registry = createChannelApprovalRegistry(0)
  const older = registry.create('slack', 'slack:sl_1:C42')
  const newer = registry.create('slack', 'slack:sl_1:C42')
  const other = registry.create('slack', 'slack:sl_1:C99')
  const decisions: string[] = []
  void older.promise.then((d) => decisions.push(`older:${d}`))
  void newer.promise.then((d) => decisions.push(`newer:${d}`))
  assert.equal(registry.resolveByThreadKey('slack:sl_1:C42', 'approve'), true)
  await Promise.resolve()
  assert.deepEqual(decisions, ['newer:approve'], 'a plain /approve answers the newest prompt created in the same millisecond')
  assert.equal(registry.resolveByThreadKey('slack:sl_1:C42', 'deny'), true)
  await Promise.resolve()
  assert.deepEqual(decisions, ['newer:approve', 'older:deny'])
  assert.equal(registry.resolveByThreadKey('slack:sl_1:C42', 'deny'), false)
  assert.equal(registry.size(), 1)
  assert.equal(registry.resolve(other.token, 'deny'), true)

  clock -= 5_000
  const afterClockStep = createChannelApprovalRegistry(0)
  const first = afterClockStep.create('discord', 'discord:d1:c1')
  clock -= 1_000
  const second = afterClockStep.create('discord', 'discord:d1:c1')
  afterClockStep.resolveByThreadKey('discord:d1:c1', 'approve')
  assert.equal(await second.promise, 'approve', 'a backwards clock step does not hand the reply to the older prompt')
  afterClockStep.resolve(first.token, 'deny')
} finally {
  Date.now = realNow
}
