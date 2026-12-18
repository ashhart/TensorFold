import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

const draftEvent = { id: 'draft-1', connectorId: 'email', requiresApproval: true, threadKey: 'email:thread-1', title: 'Reply', summary: 'Draft reply', createdAt: 1 }
let loads = 0, snapshotFails = false, approval: () => Promise<unknown> = async () => ({})
const api = {
  getAssistantSnapshot: async () => { loads++; if (snapshotFails) throw new Error('Snapshot unavailable'); return { connectors: [], attention: [], events: [draftEvent], briefing: '' } },
  resolveConnectorApproval: () => approval(), onWhatsAppQr: () => () => {}, onWhatsAppStatus: () => () => {},
}
const same = (value: unknown) => value
const hooks = harness()
const { Assistant } = load('src/components/Assistant.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../lib/ipc': { api }, '../lib/draft-approval': { discardPendingDraft: async () => {} },
  '../lib/assistant-model': { resolveAssistantModel: () => null }, './assistant/MessageCard': { MessageCardView: 'cards', bubbleToCard: same },
  './assistant/conversation': { eventToBubble: same, mergeBubbles: same, groupEventsIntoThreads: () => [], combineItemsByThread: same },
  './assistant/PendingApprovalsBar': { PendingApprovalsBar: 'approvals' }, './assistant/OutboundApprovalDialog': { OutboundApprovalDialog: 'review' },
  './assistant/mappings': { itemFromAttention: same, itemFromEvent: same, mergeSourceRows: same, sourceFromConnector: same, sourceName: same },
  './assistant/task-context': { assistantTaskContext: () => '', emailThreadContext: () => '', quickActionsFor: () => [] },
  './assistant/AssistantHeader': { AssistantHeader: 'header' }, './assistant/Banners': { ImessageFdaBanner: 'fda', WhatsappQrBanner: 'qr' },
  './assistant/TriageRail': { TriageRail: 'rail' }, './assistant/Composer': { Composer: 'composer' },
  '../../shared/assistant-drafts': { assistantDraftScope: () => ({ surface: 'assistant', conversationId: 'synthetic', hostId: null, incognito: false }) },
  '../lib/use-conversation-draft': { useConversationDraft: () => ({ ready: true, text: '', setText: () => {}, scopeKey: 'synthetic', retry: async () => {} }) },
  '../lib/desktop-drafts': { desktopDraftPort: null }, '../lib/textarea-editing': { insertTextareaText: same },
})
const render = () => { const tree = hooks.render(() => Assistant()); hooks.flush(); return tree }
const dialog = (tree: unknown) => find(tree, (node) => node.type === 'review')
async function review(result: () => Promise<unknown>, failReload = false) {
  approval = result; snapshotFails = false; loads = 0
  find(render(), (node) => node.type === 'cards').props.onApprove(draftEvent.id)
  snapshotFails = failReload
  dialog(render()).props.onConfirm('digest-1'); await settle(); await settle()
  return render()
}
render(); await settle()
let tree = await review(async () => { throw new Error('The reviewed recipient/account does not match the selected conversation.') })
assert.equal(loads, 1, 'a refused approval reloads the snapshot')
assert.equal(dialog(tree)?.props.error, 'The reviewed recipient/account does not match the selected conversation.', 'A refused approval still tells the open review dialog why')
dialog(tree).props.onClose()
tree = await review(async () => { throw new Error('Connector approval not found.') }, true)
assert.equal(dialog(tree)?.props.error, 'Connector approval not found.', 'a failed reload does not replace why the approval was refused')
dialog(tree).props.onClose()
tree = await review(async () => ({ delivery: { status: 'delivered' } }))
assert.equal(dialog(tree), undefined, 'an approved draft closes the review dialog')
assert.equal(find(tree, (node) => typeof node.props?.className === 'string' && node.props.className.includes('text-danger')), undefined)
console.log('PASS a refused draft approval still shows why it was not sent after the Assistant reloads')
