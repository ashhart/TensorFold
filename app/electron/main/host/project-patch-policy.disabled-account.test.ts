import assert from 'node:assert/strict'
import { validateProjectProviderDefaults } from './project-patch-policy'

const project = { id: 'p', defaultProviderId: null, defaultProviderAccountId: null, defaultModel: null, localOnly: false } as any
const providers = [{
  id: 'local', kind: 'local', models: ['m'],
  accounts: [{ id: 'on', enabled: true, models: ['m'] }, { id: 'off', enabled: false, models: ['m', 'off-only'] }, { id: 'legacy', models: ['m'] }],
}] as any

// The runtime (selectProviderAccount) drops a disabled account, so saving it as the project default is refused.
assert.throws(() => validateProjectProviderDefaults(project, { defaultProviderId: 'local', defaultProviderAccountId: 'off', defaultModel: 'm' }, providers), /enabled account that belongs to the project provider/)
assert.throws(() => validateProjectProviderDefaults(project, { defaultProviderId: 'local', defaultProviderAccountId: 'off', defaultModel: 'off-only' }, providers), /enabled account/)
for (const field of ['single', 'draft', 'build'] as const) {
  assert.throws(() => validateProjectProviderDefaults(project, { kanban: { modelMode: 'single', [field]: { providerId: 'local', providerAccountId: 'off', model: 'm' } } }, providers), new RegExp(`enabled account that belongs to the project kanban ${field} provider`))
}

// Enabled accounts, and older records saved before accounts carried the flag, are still accepted.
for (const id of ['on', 'legacy']) {
  assert.doesNotThrow(() => validateProjectProviderDefaults(project, { defaultProviderId: 'local', defaultProviderAccountId: id, defaultModel: 'm' }, providers))
  assert.doesNotThrow(() => validateProjectProviderDefaults(project, { kanban: { modelMode: 'single', single: { providerId: 'local', providerAccountId: id, model: 'm' } } }, providers))
}
assert.doesNotThrow(() => validateProjectProviderDefaults({ ...project, defaultProviderId: 'local', defaultProviderAccountId: 'off' }, { name: 'Renamed' } as any, providers))
console.log('PASS project provider defaults and kanban routes refuse a disabled provider account')
