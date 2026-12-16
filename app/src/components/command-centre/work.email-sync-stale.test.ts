import assert from 'node:assert/strict'
import type { AssistantControlSnapshot, Settings } from '../../lib/types'
import { connectorHealthSignal } from './work'

const now = Date.UTC(2026, 5, 10, 12)
const hour = 60 * 60_000
type Connector = AssistantControlSnapshot['connectors'][number]
const connector = (id: string, lastEventAt: number) => ({ id, kind: 'communication', status: 'connected', pendingApprovals: 0, lastEventAt, description: id }) as unknown as Connector
const settings = (lastSyncAt: number) => ({ email: { sources: [{ id: 'inbox', enabled: true }], lastSyncAt } }) as unknown as Settings
const quiet = connectorHealthSignal(connector('email', now - 72 * hour), settings(now - hour), now)
assert.notEqual(quiet.label, 'Stale', 'An inbox synced an hour ago is not stale because its newest message is three days old')
assert.equal(quiet.label, 'Healthy')
const unsynced = connectorHealthSignal(connector('email', now - hour), settings(now - 72 * hour), now)
assert.deepEqual([unsynced.label, unsynced.action], ['Stale', 'sync-email'], 'an email sync older than a day is still stale')
const slack = connectorHealthSignal(connector('slack', now - 72 * hour), null, now)
assert.deepEqual([slack.label, slack.action], ['Stale', 'open-sources'], 'other connectors still go stale on old activity')
console.log('PASS email connector staleness follows the last sync, not the date of the newest message')
