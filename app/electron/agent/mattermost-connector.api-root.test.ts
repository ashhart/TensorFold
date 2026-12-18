import assert from 'node:assert/strict'
import { extractMattermostMediaUrls } from './mattermost-connector'

const post = { file_ids: ['file1'] }
// A server URL pasted with the API path must not get a second /api/v4.
for (const baseUrl of ['https://mm.example.com/api/v4', 'https://mm.example.com/api/v4/', 'https://mm.example.com/API/V4']) {
  assert.deepEqual(extractMattermostMediaUrls(post, baseUrl), ['https://mm.example.com/api/v4/files/file1'], baseUrl)
}
assert.deepEqual(extractMattermostMediaUrls(post, 'https://example.com/chat/api/v4'), ['https://example.com/chat/api/v4/files/file1'])
assert.deepEqual(extractMattermostMediaUrls(post, 'https://example.com/chat'), ['https://example.com/chat/api/v4/files/file1'])
assert.deepEqual(extractMattermostMediaUrls(post, 'https://mm.example.com'), ['https://mm.example.com/api/v4/files/file1'])
assert.deepEqual(extractMattermostMediaUrls(post, 'https://mm.example.com/api/v4x'), ['https://mm.example.com/api/v4x/api/v4/files/file1'])
assert.deepEqual(extractMattermostMediaUrls(post, 'ftp://mm.example.com/api/v4'), [])
console.log('mattermost-connector: a server URL ending in /api/v4 is not doubled')
