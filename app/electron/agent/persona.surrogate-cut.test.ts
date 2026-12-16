import assert from 'node:assert/strict'
import { personaSystemBlock, type PersonaProfile } from './persona.ts'

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const profile = (body: string): PersonaProfile => ({ id: 'global', scope: 'global', name: 'Voice', body, enabled: true, updatedAt: 0 })
const between = (block: string, tag: string) => block.split(`<${tag}>\n`)[1].split(`\n</${tag}>`)[0]
const now = new Date(Date.UTC(2026, 0, 2, 12))

// The persona and user-profile caps land inside an emoji; the system prompt must not get half of it.
const split = personaSystemBlock(profile(`${'a'.repeat(3999)}😀 cheerful`), { userProfile: `${'b'.repeat(1999)}🎉 likes parties`, now })
assert.doesNotMatch(split, LONE_SURROGATE)
assert.equal(between(split, 'persona'), 'a'.repeat(3999))
assert.equal(between(split, 'user_profile'), 'b'.repeat(1999))

// An emoji that fits whole is kept.
const whole = personaSystemBlock(profile(`${'a'.repeat(3998)}😀 cheerful`), { userProfile: `${'b'.repeat(1998)}🎉 likes parties`, now })
assert.equal(between(whole, 'persona'), `${'a'.repeat(3998)}😀`)
assert.equal(between(whole, 'user_profile'), `${'b'.repeat(1998)}🎉`)
console.log('persona: capped persona and user profile never end in half an emoji')
