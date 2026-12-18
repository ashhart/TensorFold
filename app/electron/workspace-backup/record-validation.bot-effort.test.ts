import assert from 'node:assert/strict'
import type { BackupRecord, WorkspaceBackupData } from '../../shared/workspace-backup'
import { buildBackupArchive, encodeArchive, parseArchive } from './archive'

const bot = { presetId: 'synthetic_bot', name: 'Synthetic bot', role: 'Summarize', instructions: 'Be brief.', providerId: 'local', providerAccountId: null,
  model: 'synthetic', reasoningEffort: 'medium', approvalScope: 'readonly', executionTarget: 'workspace', toolScope: { mode: 'selected', names: [] }, capturedAt: 1 }
const chat = (captured: Record<string, unknown>): BackupRecord => ({ id: 'bot-chat', kind: 'chat', title: 'Synthetic bot chat', createdAt: 1, updatedAt: 2,
  apiMessages: [{ role: 'user', content: 'Hello.' }, { role: 'assistant', content: 'Hi.' }],
  timeline: [{ id: 'user', kind: 'user', text: 'Hello.' }, { id: 'answer', kind: 'assistant', text: 'Hi.' }], bot: captured })
const data = (captured: Record<string, unknown>): WorkspaceBackupData => ({ settings: {}, conversations: [chat(captured)], projects: [], bots: [], drafts: [], attachments: [] })
const exportChat = (captured: Record<string, unknown>) => buildBackupArchive({ revision: 'synthetic', data: data(captured), blobs: new Map() }, { conversationIds: ['bot-chat'] }, 4)

const restored = parseArchive(encodeArchive(exportChat(bot))).archive.data.conversations[0]
assert.equal((restored.bot as BackupRecord).presetId, 'synthetic_bot', 'a bot chat captured with a reasoning effort can be exported and restored')
assert.equal((restored.bot as BackupRecord).approvalScope, 'readonly')
assert.throws(() => exportChat({ ...bot, reasoningEffort: 'extreme' }), /Invalid or unsupported nested workspace backup record/)
assert.throws(() => exportChat({ ...bot, unknownField: true }), /Invalid or unsupported nested workspace backup record/)
console.log('PASS backup bot records: a captured reasoning effort is accepted when valid and refused when unknown')
