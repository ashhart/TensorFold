import assert from 'node:assert/strict'
import type { Settings } from '../../lib/types'
import { connectedSources, sourceDetail } from './source-detail'

const source = (id: string, patch: Record<string, unknown> = {}) => ({ id, label: id, enabled: true, lastSyncAt: null, lastError: null, ...patch })
const settings = (patch: Record<string, unknown>) => ({
  email: { sources: [], lastSyncAt: null }, slack: { sources: [] }, discord: { sources: [] }, mattermost: { sources: [] }, matrix: { sources: [] },
  googlechat: { sources: [] }, whatsapp: { sources: [] }, imessage: { enabled: false, lastSyncAt: null, lastError: null }, ...patch,
}) as unknown as Settings

const failedSync = settings({ email: { sources: [source('mail', { lastError: 'Invalid credentials (Failure)' })], lastSyncAt: 2_000 } })
assert.equal(sourceDetail(failedSync, 'email'), 'Error: Invalid credentials (Failure)', 'an email source whose sync failed does not read as synced')
assert.deepEqual(connectedSources(failedSync), ['email'], 'a failing source stays listed so its error can be seen')

const long = 'x'.repeat(60)
const partial = settings({ slack: { sources: [source('work', { lastSyncAt: 2_000 }), source('team', { lastError: long })], lastSyncAt: 2_000 } })
assert.equal(sourceDetail(partial, 'slack'), `Error: ${'x'.repeat(40)}`, 'one failing workspace is reported, trimmed like iMessage errors')

const disabledFailure = settings({ email: { sources: [source('old', { enabled: false, lastError: 'Gone' }), source('mail', { lastSyncAt: 2_000 })], lastSyncAt: 2_000 } })
assert.equal(sourceDetail(disabledFailure, 'email'), '1 source · synced', 'an error on a switched-off source is ignored')
assert.equal(sourceDetail(settings({ email: { sources: [source('mail')], lastSyncAt: null } }), 'email'), '1 source')
assert.equal(sourceDetail(settings({}), 'email'), 'Not configured')
console.log('Assistant source rows report a failed sync instead of reading as synced')
