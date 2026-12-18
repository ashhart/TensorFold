import assert from 'node:assert/strict'
import { parseSkillReview, reviewSkillsAfterRun } from './skill-self-improvement'

const body = 'Run the checks first:\n```bash\nnpm test -- --grep "{unit}"\n```\nThen close the guard with `}` before `if (ok) {`.'
const verdict = JSON.stringify({ action: 'improve', body, rationale: 'adds the test step' })

for (const reply of [verdict, `\`\`\`json\n${verdict}\n\`\`\``, `Here is the verdict {see below}:\n\`\`\`json\n${verdict}\n\`\`\`\nDone.`]) {
  const parsed = parseSkillReview(reply)
  assert.equal(parsed.improve, true, `a body with code fences and braces is kept: ${reply.slice(0, 30)}`)
  assert.equal(parsed.body, body)
  assert.equal(parsed.rationale, 'adds the test step')
}
assert.equal(parseSkillReview('```json\n{"action":"keep"}\n```').improve, false)
assert.equal(parseSkillReview('{"action":"improve","body":"cut off').improve, false, 'a truncated reply is not an improvement')
assert.equal(parseSkillReview('{"action":"improve","body":"a \\"{quoted}\\" brace"}').body, 'a "{quoted}" brace')
const nested = JSON.stringify({ action: 'improve', body: 'example only' })
const malformed = [
  `{"action":"keep","example":${nested}`,
  `{"action":"keep","example":${nested},}`,
  `{"action":"keep" "example":${nested}}`,
]
const skill = { id: 'reviewed', name: 'Checks', description: 'Run checks', body: 'original', enabled: true, createdAt: 1, updatedAt: 1 }
for (const reply of malformed) {
  assert.equal(parseSkillReview(reply).improve, false, 'A nested example is not a top-level review verdict')
  const suggestions = await reviewSkillsAfterRun({
    skills: [skill], viewedNames: [skill.name], digest: 'A completed run', complete: async () => reply,
  })
  assert.deepEqual(suggestions, [], 'Malformed enclosing JSON emits no suggestion')
}
const recovered = parseSkillReview(`${malformed[1]}\n${verdict}`)
assert.equal(recovered.body, body, 'Recovery resumes after the entire invalid candidate, outside its nested example')
const suggestions = await reviewSkillsAfterRun({
  skills: [skill], viewedNames: [skill.name], digest: 'A completed run', complete: async () => verdict,
})
assert.equal(suggestions.length, 1)
assert.equal(suggestions[0].body, body)
console.log('skill self-improvement code-body tests passed')
