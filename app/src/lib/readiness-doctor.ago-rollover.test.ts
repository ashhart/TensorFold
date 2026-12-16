import assert from 'node:assert/strict'
import { pairedSettingsDefaults } from './paired-settings'
import { buildReadinessDoctor } from './readiness-doctor'
import type { ConnectorDefinition, Settings } from './types'

const now = 1_800_000_000_000
const minute = 60_000, hour = 60 * minute
const slackSource = { id: 'src', label: 'Source', enabled: true, createdAt: now, updatedAt: now, lastSyncAt: null, lastError: null, kind: 'api', token: 'xoxb-token' }
const settings: Settings = { ...pairedSettingsDefaults(), slack: { sources: [slackSource], maxMessages: 50, lastSyncAt: null } as unknown as Settings['slack'] }
const slack = (lastSyncAt: number): ConnectorDefinition => ({
  id: 'slack', name: 'slack', kind: 'communication', status: 'connected', description: '', transport: null, tools: [], unread: 0,
  pendingApprovals: 0, lastSyncAt, lastEventAt: null, permissionStatus: 'granted', permissionDetail: '',
})
const syncText = (age: number) => {
  const detail = buildReadinessDoctor({ settings, connectors: { status: 'ok', value: [slack(now - age)] }, now }).find((row) => row.id === 'connector:slack')?.detail ?? ''
  return /last sync ([^,·.]+ ago|just now)/.exec(detail)?.[1]
}

// Ages that round up to the next unit read in that unit instead of "60m ago" or "48h ago".
assert.equal(syncText(59 * minute + 30_000), '1h ago')
assert.equal(syncText(59 * minute + 59_000), '1h ago')
assert.equal(syncText(47 * hour + 30 * minute), '2d ago')
assert.equal(syncText(47 * hour + 59 * minute), '2d ago')

// Every other age keeps its label.
assert.equal(syncText(30_000), 'just now')
assert.equal(syncText(80_000), '1m ago')
assert.equal(syncText(3 * minute), '3m ago')
assert.equal(syncText(59 * minute + 29_000), '59m ago')
assert.equal(syncText(hour), '1h ago')
assert.equal(syncText(47 * hour + 29 * minute), '47h ago')
assert.equal(syncText(48 * hour), '2d ago')
for (let age = 90_000; age < 72 * hour; age += 15_000) assert.doesNotMatch(syncText(age) ?? '', /^(?:60m|48h) ago$/, String(age))

console.log('readiness doctor relative-age rollover tests passed')
