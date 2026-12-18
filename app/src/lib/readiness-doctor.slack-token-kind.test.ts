import assert from 'node:assert/strict'
import { pairedSettingsDefaults } from './paired-settings'
import { buildReadinessDoctor } from './readiness-doctor'
import type { Settings, SlackSourceConfig } from './types'

const now = 1_800_000_000_000
const source = (patch: Partial<SlackSourceConfig>): SlackSourceConfig => ({
  id: 'slack_a', label: 'Slack workspace', path: '', kind: 'api_token', token: '', channels: 'C1', enabled: true,
  createdAt: now, updatedAt: now, lastSyncAt: null, lastError: null, ...patch,
})
const slackRow = (sources: SlackSourceConfig[]) => {
  const settings: Settings = { ...pairedSettingsDefaults(), slack: { sources, maxMessages: 50, lastSyncAt: null } as Settings['slack'] }
  const row = buildReadinessDoctor({ settings, connectors: { status: 'ok', value: [] }, now }).find((item) => item.id === 'connector:slack')
  return { status: row?.status, detail: row?.detail, action: row?.action }
}

// The Slack settings card saves live workspaces as 'api_token'; one whose token the app cannot read arrives empty.
assert.deepEqual(slackRow([source({})]), { status: 'error', detail: 'Slack workspace needs a bot token.', action: 'Fix' })

// A saved token reaches the window masked and still counts; an export folder needs no token.
assert.equal(slackRow([source({ token: '••••••••' })]).status, 'warning')
assert.equal(slackRow([source({ kind: 'export_dir', path: '/exports/slack', label: 'Slack export' })]).status, 'warning')
assert.equal(slackRow([source({ enabled: false })]).detail, 'Slack has sources, but none are enabled.')

console.log('readiness doctor Slack token check covers live api_token sources')
