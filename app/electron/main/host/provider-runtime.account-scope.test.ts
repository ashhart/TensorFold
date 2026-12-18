import assert from 'node:assert/strict'
import { resolveProjectProvider, runtimeProvider, selectedProviderAccountId } from './provider-runtime'
import { store } from '../state'
import type { Project, Provider, ProviderAccountProfile } from '../../agent/types'

const account = (id: string, apiKey: string): ProviderAccountProfile => ({
  id, name: id, kind: 'api-key', enabled: true, apiKey, models: ['example-model'], createdAt: 1_700_000_000_000, updatedAt: 1_700_000_000_000,
})
const alpha: Provider = { id: 'alpha', name: 'Alpha', kind: 'cloud', transport: 'chat-completions', baseUrl: 'https://alpha.example.invalid/v1', apiKey: '', models: ['example-model'], accounts: [account('alpha-main', 'alpha-key')] }
const bravo: Provider = { id: 'bravo', name: 'Bravo', kind: 'cloud', transport: 'chat-completions', baseUrl: 'https://bravo.example.invalid/v1', apiKey: '', models: ['example-model'], accounts: [account('bravo-personal', 'bravo-personal-key'), account('bravo-work', 'bravo-work-key')], defaultAccountId: 'bravo-work' }
const oldSettings = store.settings
store.settings = { ...oldSettings, providers: [alpha, bravo], activeProviderId: 'alpha', activeProviderAccountId: 'alpha-main', activeModel: 'example-model' }
try {
  assert.equal(selectedProviderAccountId(alpha, undefined), 'alpha-main', 'the active provider uses the selected account')
  assert.equal(selectedProviderAccountId(bravo, undefined), 'bravo-work', 'another provider keeps its own default account')
  assert.equal(runtimeProvider(bravo).apiKey, 'bravo-work-key')
  assert.equal(selectedProviderAccountId(bravo, null), null, 'an explicit no-account choice is kept')
  assert.equal(selectedProviderAccountId(bravo, 'bravo-personal'), 'bravo-personal', 'an explicit account is kept')
  const project = { id: 'example-project', defaultProviderId: 'bravo' } as unknown as Project
  assert.equal(resolveProjectProvider(project).providerAccountId, 'bravo-work', 'a project on another provider keeps its default')
  store.settings = { ...store.settings, activeProviderAccountId: null }
  assert.equal(selectedProviderAccountId(alpha, undefined), null, 'the active provider without a selection has no account')
} finally {
  store.settings = oldSettings
}
console.log('PASS provider-runtime: the selected account applies only to the active provider')
