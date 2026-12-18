import assert from 'node:assert/strict'
import { latestPlanText, runPlanPrompt } from './planning-guard'

const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const planned = (plan: string) => {
  const prompt = runPlanPrompt('Remote planner', plan)
  const match = /<plan>\n([\s\S]*)\n<\/plan>$/.exec(prompt)
  assert.ok(match, 'the plan stays inside its tags')
  return match[1]
}

// The emoji starts at unit 19,999 of the plan, so a plain 20,000-unit cut keeps only its high surrogate.
const plan = latestPlanText([
  { role: 'user', content: 'plan the release' },
  { role: 'assistant', content: `${'a'.repeat(19_999)}🚀 then tag the release` },
])
const split = planned(plan)
assert.doesNotMatch(split, loneSurrogate, 'the handed-off plan does not end in half an emoji')
assert.equal(split, 'a'.repeat(19_999))
assert.doesNotMatch(runPlanPrompt('Remote planner', plan), loneSurrogate)

assert.equal(planned(`${'a'.repeat(19_998)}🚀 then tag`), `${'a'.repeat(19_998)}🚀`, 'an emoji that fits whole is kept')
assert.equal(planned('1. Ship 🚀'), '1. Ship 🚀', 'a short plan is unchanged')
console.log('PASS planning-guard: handed-off plans are cut off a surrogate pair')
