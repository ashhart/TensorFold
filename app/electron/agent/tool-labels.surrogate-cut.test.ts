import assert from 'node:assert/strict'
import { personalMessageDraftEvent, toolLabel } from './tool-labels'

const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const emoji = '\u{1F680}'
const draft = (body: string) => personalMessageDraftEvent({ connectorId: 'telegram', target: 'Sam', body }).summary

const split = draft(`${'a'.repeat(216)}${emoji} and the rest of a long automation report`)
assert.ok(!loneSurrogate.test(split), 'the approval card summary keeps no half emoji')
assert.ok(split.includes(`Sam: ${'a'.repeat(216)}...`), split.slice(0, 40))
const whole = draft(`${'a'.repeat(215)}${emoji} and the rest of a long automation report`)
assert.ok(whole.includes(`Sam: ${'a'.repeat(215)}${emoji}...`), 'an emoji that fits stays whole')

const note = toolLabel('phone_control', { action: 'tap', note: `${'n'.repeat(99)}${emoji} then continue` }).target
assert.equal(note, `tap · ${'n'.repeat(99)}`, 'the phone note label keeps no half emoji')
console.log('tool label surrogate cuts: ok')
