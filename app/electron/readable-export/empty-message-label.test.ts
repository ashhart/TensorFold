import assert from 'node:assert/strict'
import { buildReadableExport } from './format'
import type { Thread } from '../agent/types'
import type { ReadableExportRequest } from '../../shared/readable-export'

// A tool-only engine turn leaves an assistant item with no text and no attachments.
const thread = { id: 'empty-labels', title: 'Synthetic empty turns', updatedAt: 1, timeline: [
  { id: 'u1', kind: 'user', text: 'List the files.' },
  { id: 'a1', kind: 'assistant', text: '' },
  { id: 'u2', kind: 'user', text: '', attachments: [{ id: 'img', name: 'photo.png' }] },
] } as unknown as Thread
const request: ReadableExportRequest = { threadId: thread.id, format: 'text', scope: 'conversation', branch: 'active' }
for (const format of ['text', 'markdown', 'html'] as const) {
  const preview = buildReadableExport(thread, { ...request, format })
  assert.equal(preview.messages[1].text, '[Message has no text.]', `${format}: a message without attachments does not point to omitted attachments`)
  assert.equal(preview.messages[2].text, '[Message has no text. See omitted attachments.]', `${format}: an attachment-only message still names them`)
  assert.equal(preview.omissions.find((item) => item.kind === 'attachments')?.count, 1)
}
const selected = buildReadableExport(thread, { ...request, scope: 'selected', itemIds: ['a1'] })
assert.doesNotMatch(selected.body, /See omitted attachments/)
assert.equal(selected.omissions.some((item) => item.kind === 'attachments'), false)
console.log('Readable exports label empty messages by whether attachments were actually omitted')
