import assert from 'node:assert/strict'
import { matrixEventFromMessage } from './matrix-connector'
import type { MatrixReadResult } from './types'

const message = (text: string): MatrixReadResult => ({
  id: '$evt1', sourceId: 'matrix_1', sourceLabel: 'Account',
  roomId: '!room:hs.example', roomName: 'Ops', roomAlias: '#ops:hs.example',
  senderId: '@sam:hs.example', senderName: 'Sam', isSelf: false,
  date: 2000, text, snippet: text, threadRootId: null, replyTo: null, replyToAuthor: null, replyToText: null,
  threadKey: 'matrix:matrix_1:!room:hs.example', raw: {},
})
const lone = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/

const split = matrixEventFromMessage(message(`${'a'.repeat(219)}\u{1F680} shipped`), 2000).summary
assert.doesNotMatch(split, lone)
assert.equal(split, 'a'.repeat(219))
const fits = matrixEventFromMessage(message(`${'a'.repeat(218)}\u{1F680} shipped`), 2000).summary
assert.equal(fits, `${'a'.repeat(218)}\u{1F680}`)
const reply = matrixEventFromMessage({ ...message(`${'b'.repeat(219)}\u{1F680}`), replyTo: '$parent5', replyToAuthor: 'Maya', replyToText: 'ok' }, 2000)
assert.doesNotMatch(reply.summary, lone)
assert.match(reply.summary, /^In reply to Maya: "ok"\nb{219}$/)
console.log('matrix-connector: the event summary cut keeps emoji whole')
