import assert from 'node:assert/strict'
import { gateAction } from './room-protocol'

const final = gateAction('Checked both paths.\nACTION: FINAL: Ship the patch.')
assert.deepEqual([final.verb, final.text, final.prose], ['FINAL', 'Ship the patch.', 'Checked both paths.'], 'a colon after the verb still ends the room')
const ask = gateAction('ACTION: ask: Maya Can you confirm pricing?')
assert.deepEqual([ask.verb, ask.text], ['ASK', 'Maya Can you confirm pricing?'])
const tool = gateAction('ACTION: TOOL: read_file {"path":"src/x.ts"}')
assert.deepEqual([tool.verb, tool.text], ['TOOL', 'read_file {"path":"src/x.ts"}'])
assert.deepEqual([gateAction('ACTION: YIELD:').verb, gateAction('ACTION: FINAL:').verb], ['YIELD', 'YIELD'])
const plain = gateAction('Done.\nACTION: FINAL Ship the patch.')
assert.deepEqual([plain.verb, plain.text], ['FINAL', 'Ship the patch.'], 'the documented form is unchanged')
const unknown = gateAction('Thinking.\nACTION: DANCE: now')
assert.deepEqual([unknown.verb, unknown.text], ['SPEAK', 'Thinking.'], 'an unknown verb still falls back to speech')
console.log('room protocol verb colon: ok')
