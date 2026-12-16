import assert from 'node:assert/strict'
import * as crypto from 'node:crypto'
import { fileURLToPath } from 'node:url'
import { load } from '../../../src/components/reading/reading-test-harness'
import * as automationTime from '../../../shared/automation-time'
import { buildPersonalRoutine } from '../../../shared/personal-routines'
import { sanitizeAutomationCreateInput, validateAutomationProviderRoute } from './automation-patch-policy'
import type { Automation, Provider, Settings } from '../../agent/types'

const settings = Object.freeze({
  activeProviderId: 'provider-a',
  activeProviderAccountId: 'account-a',
  activeModel: 'model-a',
  defaultCwd: '/fixture/workspace',
}) as unknown as Settings
const before = structuredClone(settings)
const providers = [
  { id: 'provider-a', name: 'Provider A', apiKey: '', models: ['model-a'], accounts: [{ id: 'account-a', name: 'Account A', kind: 'api', enabled: true, apiKey: '' }] },
  { id: 'provider-b', name: 'Provider B', apiKey: '', models: ['model-b'], accounts: [] },
] as unknown as Provider[]

// Fresh module state per load; only the in-memory store and the real pure time helpers are supplied.
const { mkAutomation } = load(fileURLToPath(new URL('./automation-definition.ts', import.meta.url)), {
  'node:crypto': crypto,
  '../state': { store: { settings } },
  '../../../shared/automation-time': automationTime,
}) as { mkAutomation: (p: Partial<Automation>) => Automation }

const route = (a: Automation) => ({ providerId: a.providerId, providerAccountId: a.providerAccountId, model: a.model })

// new_automation_preserves_default_account_for_selected_provider: an explicit default account for B stays null.
const pinned = mkAutomation({ providerId: 'provider-b', providerAccountId: null, model: 'model-b' })
assert.deepEqual(route(pinned), { providerId: 'provider-b', providerAccountId: null, model: 'model-b' })
assert.doesNotThrow(() => validateAutomationProviderRoute(pinned, providers))

// The bot routine setup path: real recipe, real create-input sanitizer, then the definition builder.
const routine = buildPersonalRoutine({ kind: 'morning-brief', botId: 'bot-b', providerId: 'provider-b', providerAccountId: null, model: 'model-b', sourceScope: [], timeZone: 'UTC' })
const created = mkAutomation(sanitizeAutomationCreateInput(routine))
assert.deepEqual(route(created), { providerId: 'provider-b', providerAccountId: null, model: 'model-b' })
assert.equal(created.botId, 'bot-b')
assert.deepEqual(created.sourceScope, [])
assert.doesNotThrow(() => validateAutomationProviderRoute(created, providers), 'the bot route is valid for its own provider')

// Controls: explicit pairs survive, and only an omitted account for the active provider inherits the active account.
const cases: Array<[Partial<Automation>, Pick<Automation, 'providerId' | 'providerAccountId'>]> = [
  [{ providerId: 'provider-b', providerAccountId: 'account-b' }, { providerId: 'provider-b', providerAccountId: 'account-b' }],
  [{}, { providerId: 'provider-a', providerAccountId: 'account-a' }],
  [{ providerId: 'provider-a' }, { providerId: 'provider-a', providerAccountId: 'account-a' }],
  [{ providerId: 'provider-b' }, { providerId: 'provider-b', providerAccountId: null }],
  [{ providerId: 'provider-a', providerAccountId: null }, { providerId: 'provider-a', providerAccountId: null }],
]
for (const [input, expected] of cases) {
  const a = mkAutomation({ ...input })
  assert.deepEqual({ providerId: a.providerId, providerAccountId: a.providerAccountId }, expected, JSON.stringify(input))
}
assert.equal(mkAutomation({}).model, 'model-a', 'an omitted model keeps its existing default')
assert.equal(mkAutomation({}).cwd, '/fixture/workspace', 'an omitted cwd keeps its existing default')
assert.doesNotThrow(() => validateAutomationProviderRoute(mkAutomation({}), providers))
assert.deepEqual(settings, before, 'building automations never changes the source settings')

console.log('automation definition: a selected provider keeps its own default account')
