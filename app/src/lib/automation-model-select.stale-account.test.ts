import assert from 'node:assert/strict'
import type { Provider } from './types'
import { modelChoiceValue, resolveModelSelect } from './automation-model-select'

const provider = (accounts: any[]): Provider => ({
  id: 'openai', name: 'OpenAI', kind: 'cloud', baseUrl: 'https://api.openai.com/v1', apiKey: 'sk', models: ['gpt-5.5'], accounts,
}) as Provider
const work = { id: 'acct-work', name: 'Work', enabled: true, models: ['gpt-5.5'] }

// Deleting or disabling an account leaves automations pinned to it; they must not show under another account.
for (const accounts of [[work], [{ ...work, id: 'acct-old', name: 'Old', enabled: false }, work]]) {
  const pinned = accounts[0].enabled ? 'acct-gone' : 'acct-old'
  const s = resolveModelSelect([provider(accounts)], { providerId: 'openai', providerAccountId: pinned, model: 'gpt-5.5' })
  assert.equal(s.selectedGroup, null, `${pinned} is not shown as the Work account`)
  assert.equal(s.orphanModelValue, modelChoiceValue('openai', pinned, 'gpt-5.5'), 'the stale pin is kept as its own option')
  assert.equal(s.selectedModelValue, s.orphanModelValue)
}

// The default login, dropped once named accounts exist, still binds to a group that lists the model.
{
  const s = resolveModelSelect([provider([work])], { providerId: 'openai', providerAccountId: null, model: 'gpt-5.5' })
  assert.equal(s.selectedGroup?.group.accountId, 'acct-work')
  assert.equal(s.orphanModelValue, '')
}

// A live named account still binds exactly.
{
  const s = resolveModelSelect([provider([work])], { providerId: 'openai', providerAccountId: 'acct-work', model: 'gpt-5.5' })
  assert.equal(s.selectedModelValue, modelChoiceValue('openai', 'acct-work', 'gpt-5.5'))
  assert.equal(s.orphanModelValue, '')
}

console.log('automation-model-select: a removed or disabled account stays pinned instead of showing another account')
