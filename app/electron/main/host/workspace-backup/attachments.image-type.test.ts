import assert from 'node:assert/strict'
import type { Thread } from '../../../agent/types'
import { captureManagedAttachments, hydrateManagedAttachments } from './attachments'

const jpeg = 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=='
const png = 'data:image/png;base64,iVBORw0KGgo='
const thread = (): Thread => ({
  id: 'synthetic-thread', title: 'Synthetic', kind: 'chat', cwd: '', providerId: null, model: '', status: 'idle', createdAt: 1, updatedAt: 2,
  timeline: [{ id: 'user', kind: 'user', text: 'Two images.', attachments: [
    { id: 'large', kind: 'image', name: 'Large.png', mime: 'image/png', dataUrl: jpeg },
    { id: 'small', kind: 'image', name: 'Small.png', mime: 'image/png', dataUrl: png },
  ] }],
  apiMessages: [{ role: 'user', content: [{ type: 'text', text: 'Two images.' }, { type: 'image_url', image_url: { url: jpeg } }, { type: 'image_url', image_url: { url: png } }] }],
} as unknown as Thread)

const saved = [thread()]
const first = captureManagedAttachments(saved, { attachments: [], blobs: new Map() })
const snapshot = captureManagedAttachments(saved, first)
assert.deepEqual(snapshot.attachments.map(item => item.mediaType).sort(), ['image/jpeg', 'image/png'], 'a later capture keeps the stored type')
hydrateManagedAttachments(saved, snapshot)
const [large, small] = saved[0].timeline[0].attachments!
assert.equal(large.dataUrl, jpeg, 'a picked PNG re-encoded as JPEG keeps its JPEG data URL after restore')
assert.equal(small.dataUrl, png, 'an image sent unchanged keeps its own type')
const blocks = saved[0].apiMessages[0].content as Array<{ type: string; image_url?: { url: string } }>
assert.deepEqual(blocks.filter(block => block.type === 'image_url').map(block => block.image_url!.url), [jpeg, png])
console.log('PASS managed attachments: restored images keep the type of their stored data URL, not the picked file type')
