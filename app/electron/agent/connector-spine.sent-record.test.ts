import assert from 'node:assert/strict'
import { buildAssistantControlSnapshot, recordConnectorInteraction } from './connector-spine'

// The host logs each delivered Slack/Discord/Matrix/Mattermost/Google Chat message as message_sent.
const sent = recordConnectorInteraction({
  connectorId: 'discord',
  pluginName: 'Discord',
  action: 'message_sent',
  direction: 'outbound',
  target: 'c1',
  output: { title: 'Sent a Discord message', summary: 'on my way -> c1', threadKey: 'discord:src:c1' },
})
assert.equal(sent.requiresApproval, false)
assert.equal(sent.approvalStatus, null)
assert.equal(sent.approvalId, null)
assert.equal(sent.trustLevel, 'notify')
assert.equal(buildAssistantControlSnapshot([sent]).pendingApprovals, 0)

// An outbound request that has not been sent yet still waits for approval.
const request = recordConnectorInteraction({ connectorId: 'email', action: 'send_request', direction: 'outbound', target: 'client@example.com' })
assert.equal(request.requiresApproval, true)
assert.equal(request.approvalStatus, 'pending')
assert.equal(buildAssistantControlSnapshot([request]).pendingApprovals, 1)
console.log('connector-spine sent records need no approval')
