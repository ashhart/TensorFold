import assert from 'node:assert/strict'
import { resolveProjectProvider } from './provider-runtime'
import { store } from '../state'
import type { Project, Provider, ProviderAccountProfile } from '../../agent/types'

const account = (id: string, apiKey: string): ProviderAccountProfile => ({
  id, name: id, kind: 'api-key', enabled: true, apiKey, models: ['example-model'], createdAt: 1_700_000_000_000, updatedAt: 1_700_000_000_000,
})
const provider = (id: string, accounts: ProviderAccountProfile[], defaultAccountId?: string): Provider => ({
  id, name: id, kind: 'cloud', transport: 'chat-completions', baseUrl: `https://${id}.example.invalid/v1`, apiKey: '', models: ['example-model'], accounts, defaultAccountId,
})
const alpha = provider('alpha', [account('alpha-main', 'alpha-key')])
const bravo = provider('bravo', [account('bravo-personal', 'bravo-personal-key'), account('bravo-work', 'bravo-work-key')], 'bravo-work')
const oldSettings = store.settings
store.settings = { ...oldSettings, providers: [alpha, bravo], activeProviderId: 'alpha', activeProviderAccountId: 'alpha-main', activeModel: 'example-model' }
try {
  // The project's provider was removed after it was saved, so the run falls back to the active provider.
  const orphaned = { id: 'p1', defaultProviderId: 'gone', defaultProviderAccountId: 'gone-account' } as unknown as Project
  const fallback = resolveProjectProvider(orphaned)
  assert.equal(fallback.baseProvider.id, 'alpha')
  assert.equal(fallback.providerAccountId, 'alpha-main', 'the fallback provider runs on its own selected account')
  assert.equal(fallback.provider.apiKey, 'alpha-key')

  // An explicit route to another provider without an account uses its default, not the project's account.
  const onBravo = { id: 'p2', defaultProviderId: 'alpha', defaultProviderAccountId: 'alpha-main' } as unknown as Project
  assert.equal(resolveProjectProvider(onBravo, undefined, null, 'bravo').providerAccountId, 'bravo-work')

  // Controls: the project's own provider keeps the project's account, and an explicit account still wins.
  const pinned = { id: 'p3', defaultProviderId: 'bravo', defaultProviderAccountId: 'bravo-personal' } as unknown as Project
  assert.equal(resolveProjectProvider(pinned).providerAccountId, 'bravo-personal')
  assert.equal(resolveProjectProvider(pinned).provider.apiKey, 'bravo-personal-key')
  assert.equal(resolveProjectProvider(pinned, 'bravo-work').providerAccountId, 'bravo-work')
  assert.equal(resolveProjectProvider(pinned, null).providerAccountId, null)
  const projectDefault = { id: 'p4', defaultProviderId: 'bravo', defaultProviderAccountId: null } as unknown as Project
  assert.equal(resolveProjectProvider(projectDefault).providerAccountId, 'bravo-work')
} finally {
  store.settings = oldSettings
}
console.log('PASS provider-runtime: a project whose provider is gone runs on the fallback provider\'s own account')
