import assert from 'node:assert/strict'
import { GoogleAccounts } from './accounts'
import { GoogleDrafts } from './drafts'
import { GoogleState, type GoogleWorkspacePrivateState } from './private-state'
import type { GoogleTransport } from './transport'

let saved: GoogleWorkspacePrivateState = { version: 1, drafts: [], actions: [], accounts: [{ id: 'account-a', subject: 'synthetic_subject_a',
  email: 'person-a@example.com', revision: 1, status: 'connected', capabilities: ['gmail.read'], connectedAt: 1,
  tokens: { accessToken: 'synthetic-access', refreshToken: 'synthetic-refresh', expiresAt: 3_600_000, scopes: ['synthetic-scope'] } }] }
const state = new GoogleState({ read: async () => structuredClone(saved), write: async (next) => { saved = structuredClone(next) } })
const drafts = new GoogleDrafts(new GoogleAccounts(state, {} as unknown as GoogleTransport, () => 1), () => 2)

const first = await drafts.save('account-a', { to: ['person-b@example.com'], cc: ['person-c@example.com'], bcc: ['person-d@example.com'], subject: 'Plan', text: 'Draft' })
const second = await drafts.save('account-a', { to: ['person-b@example.com'], cc: [], bcc: [], subject: 'Plan', text: 'Draft without copies' }, first.id)
const stored = await drafts.list('account-a')
assert.equal(stored.length, 1)
assert.deepEqual(stored[0], second, 'the stored draft matches what the save returned')
assert.equal(stored[0].cc, undefined, 'a cleared CC list is not kept from the earlier save')
assert.equal(stored[0].bcc, undefined, 'a cleared BCC list is not kept from the earlier save')
await drafts.save('account-a', { to: ['person-b@example.com'], cc: ['person-e@example.com'], subject: 'Plan', text: 'Draft' }, first.id)
assert.deepEqual((await drafts.list('account-a'))[0].cc, ['person-e@example.com'], 'a new CC list still replaces the old one')
console.log('google drafts cleared recipients: ok')
