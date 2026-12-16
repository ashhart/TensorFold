import assert from 'node:assert/strict'
import type { BackupRecord, WorkspaceBackupData } from '../../shared/workspace-backup'
import { buildBackupArchive, encodeArchive, parseArchive } from './archive'
import { portableBot } from './portable-records'

const bot = { presetId: 'synthetic_bot', name: 'Synthetic bot', role: 'Summarize', instructions: 'Be brief.', providerId: 'local', providerAccountId: null,
  model: 'synthetic', reasoningEffort: 'high', approvalScope: 'readonly', executionTarget: 'workspace', toolScope: { mode: 'selected', names: [] }, capturedAt: 1 }
const chat = (captured: Record<string, unknown>): BackupRecord => ({ id: 'bot-chat', kind: 'chat', title: 'Synthetic bot chat', createdAt: 1, updatedAt: 2,
  apiMessages: [{ role: 'user', content: 'Hello.' }, { role: 'assistant', content: 'Hi.' }],
  timeline: [{ id: 'user', kind: 'user', text: 'Hello.' }, { id: 'answer', kind: 'assistant', text: 'Hi.' }], bot: captured })
const roundTrip = (captured: Record<string, unknown>) => {
  const data: WorkspaceBackupData = { settings: {}, conversations: [chat(captured)], projects: [], bots: [], drafts: [], attachments: [] }
  const archive = buildBackupArchive({ revision: 'synthetic', data, blobs: new Map() }, { conversationIds: ['bot-chat'] }, 4)
  return { exported: archive.data.conversations[0].bot as BackupRecord, restored: parseArchive(encodeArchive(archive)).archive.data.conversations[0].bot as BackupRecord }
}

// Runs of a bot chat use its captured effort, so export and restore keep it with the rest of the captured bot.
assert.equal(portableBot(bot, true).reasoningEffort, 'high')
const { exported, restored } = roundTrip(bot)
assert.equal(exported.reasoningEffort, 'high')
assert.equal(restored.reasoningEffort, 'high')
assert.equal(restored.approvalScope, 'readonly')
assert.deepEqual(restored.toolScope, { mode: 'selected', names: [] })

const { reasoningEffort: _effort, ...withoutEffort } = bot
assert.ok(!('reasoningEffort' in roundTrip(withoutEffort).restored), 'a bot chat captured without an effort gets none')
assert.ok(!('reasoningEffort' in portableBot({ id: 'synthetic_bot', name: 'Synthetic bot', role: '', instructions: '', providerId: 'local', model: 'synthetic' })), 'saved bots are unchanged')
console.log('PASS backup bot chats keep their captured reasoning effort through export and restore')
