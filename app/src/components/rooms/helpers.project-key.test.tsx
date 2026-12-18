import assert from 'node:assert/strict'
import { jsx, load } from '../reading/reading-test-harness'
import * as policy from '../../lib/policy'
import * as providerAccounts from '../../lib/provider-accounts'

const helpers = load('src/components/rooms/helpers.tsx', {
  'react/jsx-runtime': jsx, '../../lib/format': { relativeTime: () => 'recent' }, '../../lib/policy': policy, '../../lib/provider-accounts': providerAccounts,
  '../../lib/room-modes': { ROOM_MODE_OPTIONS: [], roomModeDefaultEffort: () => 'normal' },
})
const cloud: any = { id: 'cloud-a', name: 'Cloud A', kind: 'cloud', models: ['key-model'], defaultAccountId: 'work',
  accounts: [{ id: 'work', name: 'Work', enabled: true, models: ['work-model'] }] }
const local: any = { id: 'local-a', name: 'Local A', kind: 'local', models: ['local-model'] }
const pinned: any = { id: 'project-a', name: 'Project A', defaultProviderId: cloud.id, defaultProviderAccountId: null, defaultModel: 'key-model' }

assert.deepEqual(policy.projectDefaultModel(pinned, [cloud, local]), { providerId: cloud.id, providerAccountId: null, model: 'key-model' })
const seats = helpers.presetSeats([cloud, local], pinned).map(({ name, providerId, providerAccountId, model }: any) => ({ name, providerId, providerAccountId, model }))
assert.deepEqual(seats, [
  { name: 'Planner', providerId: cloud.id, providerAccountId: null, model: 'key-model' },
  { name: 'Builder', providerId: local.id, providerAccountId: null, model: 'local-model' },
  { name: 'Reviewer', providerId: cloud.id, providerAccountId: null, model: 'key-model' },
], 'Preset seats keep the provider key and model the project chose instead of the default named account')
const reviewer = helpers.seatForRole('reviewer', [], [cloud, local], pinned)
assert.deepEqual([reviewer?.providerAccountId, reviewer?.model], [null, 'key-model'], 'A role seat added later keeps the project provider key too')

const unpinned = { ...pinned, defaultProviderAccountId: undefined, defaultModel: 'work-model' }
assert.deepEqual(helpers.pickProvider([cloud, local], 'cloud', policy.projectDefaultModel(unpinned, [cloud, local])), { provider: cloud, providerAccountId: 'work', model: 'work-model' },
  'A project without an account choice still uses the default named account')
assert.deepEqual(helpers.pickProvider([cloud, local], 'cloud', { providerId: cloud.id, model: null }), { provider: cloud, providerAccountId: 'work', model: 'work-model' },
  'An omitted account still falls back to the default named account')
const named = { ...pinned, defaultProviderAccountId: 'work', defaultModel: 'work-model' }
assert.deepEqual(helpers.pickProvider([cloud, local], 'cloud', policy.projectDefaultModel(named, [cloud, local])), { provider: cloud, providerAccountId: 'work', model: 'work-model' })
console.log('PASS room seats keep the provider key a project chose')
