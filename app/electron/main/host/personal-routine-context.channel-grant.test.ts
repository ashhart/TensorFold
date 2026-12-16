// Run: node electron/main/host/personal-routine-context.channel-grant.test.ts
import assert from 'node:assert/strict'
import type { ConnectorEvent, Settings } from '../../agent/types'
import { isRoutineEventInCurrentSourceScope } from './personal-routine-context'

const cases = [
  { connectorId: 'slack', field: 'channels', source: { id: 'slack-1', enabled: true, kind: 'api_token' }, threadKey: 'slack:slack-1:C100:1700000000.000100', payload: { channel: 'C100' } },
  { connectorId: 'discord', field: 'allowedChannels', source: { id: 'discord-1', enabled: true }, threadKey: 'discord:discord-1:C100', payload: { channel: 'C100', thread: null } },
] as const

for (const item of cases) {
  const inScope = (grant: unknown) => {
    const settings = { [item.connectorId]: { enabled: true, sources: [{ ...item.source, [item.field]: grant }] } } as unknown as Settings
    const event = { id: `event-${item.connectorId}`, connectorId: item.connectorId, threadKey: item.threadKey, payload: item.payload } as unknown as ConnectorEvent
    return isRoutineEventInCurrentSourceScope(event, { connectorId: item.connectorId, sourceId: item.source.id }, settings)
  }
  assert.equal(inScope(''), false, `a blank ${item.connectorId} grant allows no channel, as the connector reads it`)
  assert.equal(inScope('  '), false, `a whitespace-only ${item.connectorId} grant allows no channel`)
  assert.equal(inScope('*'), true, `a standalone * ${item.connectorId} grant allows every channel`)
  assert.equal(inScope('C100, C200'), true, `a listed ${item.connectorId} channel id stays in scope`)
  assert.equal(inScope('#c100'), true, `a listed ${item.connectorId} id matches without case or a leading #`)
  assert.equal(inScope('C200'), false, `an unlisted ${item.connectorId} channel stays out of scope`)
  assert.equal(inScope(null), false, `a malformed ${item.connectorId} grant stays closed`)
}

const exportSettings = { slack: { enabled: true, sources: [{ id: 'slack-export', enabled: true, kind: 'export_dir' }] } } as unknown as Settings
const exportEvent = { id: 'event-export', connectorId: 'slack', threadKey: 'slack:slack-export:C100:1700000000.000100', payload: { channel: 'C100' } } as unknown as ConnectorEvent
assert.equal(isRoutineEventInCurrentSourceScope(exportEvent, { connectorId: 'slack', sourceId: 'slack-export' }, exportSettings), true, 'a Slack export has no channel grant')

console.log('PASS personal routine scope: Slack and Discord channel grants match the connectors for blank and * grants')
