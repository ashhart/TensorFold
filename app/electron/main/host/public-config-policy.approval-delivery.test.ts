import assert from 'node:assert/strict'
import type { WebhookDeliveryRecord, WebhookEndpoint } from '../../agent/types'
import { assertWebhookApprovalCurrent, captureWebhookApproval } from './public-config-policy'

const endpoint: WebhookEndpoint = {
  id: 'wh_pending', name: 'Pending destination', direction: 'outbound', enabled: true, scope: {}, url: 'https://example.com/hook',
  secretRef: 'synthetic-secret', signatureMode: 'hmac-sha256', replayWindowSeconds: 300, capturePolicy: 'redacted_payload', triggerPolicy: 'notify',
  eventKinds: [], approvalRequired: true, approvedAt: null, deliveries: [], createdAt: 1, updatedAt: 2,
}
const expected = captureWebhookApproval(endpoint)

// An enabled pending destination records a "needs approval" delivery per agent event during the DNS check.
const record: WebhookDeliveryRecord = { id: 'whd_1', direction: 'outbound', eventKind: 'agent', urlOrPath: endpoint.url!, status: 'failed', attempts: 0, httpStatus: null,
  error: 'Destination needs approval before outbound delivery.', idempotencyKey: 'whdel_1', payloadPreview: '', createdAt: 3, finishedAt: 3 }
const delivered: WebhookEndpoint = { ...endpoint, deliveries: [record], updatedAt: 3 }
assert.doesNotThrow(() => assertWebhookApprovalCurrent(delivered, expected), 'delivery evidence does not change the destination being approved')

for (const changed of [{ url: 'https://example.com/raced' }, { direction: 'inbound' as const }, { approvalRequired: false }, { id: 'wh_other' }]) {
  assert.throws(() => assertWebhookApprovalCurrent({ ...delivered, ...changed }, expected), /changed while approval/, JSON.stringify(changed))
}

console.log('webhook approval: delivery records during the destination check keep the approval current')
