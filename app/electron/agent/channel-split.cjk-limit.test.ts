import assert from 'node:assert/strict'
import { splitMessage } from './channel-split.ts'

// A CJK full stop in the last unit under the cap ends the chunk there instead of at an earlier sentence.
assert.deepEqual(splitMessage('あいうえ。かきくけ。さしすせ', { maxUnits: 10 }), ['あいうえ。かきくけ。', 'さしすせ'])
assert.deepEqual(splitMessage('你好吗？我很好！谢谢你的关心', { maxUnits: 8 }), ['你好吗？我很好！', '谢谢你的关心'])

// ASCII sentences still break after the space that follows the stop.
assert.deepEqual(splitMessage('One two. Three four five six', { maxUnits: 20 }), ['One two.', 'Three four five six'])
console.log('channel-split: a CJK sentence end at the cap closes the chunk')
