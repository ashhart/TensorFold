import assert from 'node:assert/strict'
import { connectorAttentionItems } from '../../../electron/agent/connector-feed'
import { combineItemsByThread } from './conversation'
import { itemFromAttention } from './mappings'
import type { ConnectorEvent } from '../../lib/types'

const event = (id: string, threadKey: string, createdAt: number, over: Partial<ConnectorEvent> = {}): ConnectorEvent => ({
  id, connectorId: 'slack', pluginName: 'Messages', action: 'message_received', direction: 'inbound',
  classification: 'communication', priority: 'normal', trustLevel: 'suggest', requiresApproval: false, approvalId: null,
  approvalStatus: null, resolvedAt: null, resolvedBy: null, title: `Message ${id}`, summary: `Message ${id}`, actor: 'Ana',
  threadKey, payloadKeys: [], createdAt, ...over,
}) as ConnectorEvent

const now = Date.now()
const events = [
  event('a1', 'slack:team:C1', now - 3000), event('a2', 'slack:team:C1', now - 2000), event('a3', 'slack:team:C1', now - 1000),
  event('b1', 'slack:team:C2', now - 500),
]
const attention = connectorAttentionItems(events)
assert.deepEqual(attention.map((item) => item.count), [1, 3], 'the host folds one conversation into a single counted attention item')

const rows = combineItemsByThread(attention.map(itemFromAttention))
const counts = Object.fromEntries(rows.map((row) => [row.threadKey, row.count]))
assert.equal(counts['slack:team:C1'], 3, 'A conversation with three messages keeps its message count on the attention path')
assert.equal(counts['slack:team:C2'], 1, 'A single-message conversation still shows a count of one')
assert.equal(itemFromAttention({ ...attention[0], count: undefined }).count, undefined, 'An item without a count stays uncounted')
console.log('Assistant attention rows keep the message count the host coalesced for each conversation')
