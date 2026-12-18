// Run: node electron/store/seeded-cli-accounts.default-scope.test.ts
import assert from 'node:assert/strict'
import { dropUnusedSeededCliAccounts } from './seeded-cli-accounts.ts'
import type { Provider } from '../agent/types'

type Account = NonNullable<Provider['accounts']>[number]
const account = (id: string, cliHome: string): Account => ({ id, name: id, kind: 'subscription', enabled: true, cliHome, models: [], createdAt: 1, updatedAt: 1 })
const codex = (id: string, accounts: Account[], defaultAccountId: string): Provider =>
  ({ id, name: id, transport: 'codex-cli', baseUrl: '', apiKey: '', models: [], accounts, defaultAccountId })

// The first provider holds an unused seed named codex-work; the second has its own authorized codex-work.
const first = codex('codex-cli', [account('codex-work', '~/.codex-work')], 'codex-work')
const second = codex('codex-cli-2', [account('codex-personal', '~/.codex-personal'), account('team', '/synthetic-root/.codex-team'), account('codex-work', '/synthetic-root/.codex-second')], 'codex-work')
const { providers, removedIds } = dropUnusedSeededCliAccounts([first, second], () => false, '/synthetic-root')

assert.deepEqual(removedIds, ['codex-work', 'codex-personal'])
assert.equal(providers[0].defaultAccountId, null)
assert.deepEqual(providers[1].accounts?.map(item => item.id), ['team', 'codex-work'])
assert.equal(providers[1].defaultAccountId, 'codex-work', 'a kept default is not replaced because another provider dropped the same id')
console.log('PASS seeded CLI accounts: a provider keeps its default when only another provider removed that account id')
