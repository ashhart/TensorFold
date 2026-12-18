import assert from 'node:assert/strict'
import { parseSkillReview, reviewSkillsAfterRun } from './skill-self-improvement.ts'
import { acceptSuggestion, createSkillSuggestion } from './suggestions.ts'

const skill = { id: 'deploy', name: 'Deploy', description: 'Ship the TFQ app to staging', body: 'old body', enabled: true, createdAt: 1, updatedAt: 1 }

for (const description of ['', '   ']) {
  const reply = JSON.stringify({ action: 'improve', body: 'new body with the smoke test', description, rationale: 'adds the smoke test' })
  assert.equal(parseSkillReview(reply).description, undefined, `description ${JSON.stringify(description)} is treated as omitted`)
  const [input] = await reviewSkillsAfterRun({ skills: [skill], viewedNames: ['Deploy'], digest: 'run digest', complete: async () => reply })
  assert.equal(input.description, 'Ship the TFQ app to staging', 'an empty optional description keeps the current one')
  const suggestion = createSkillSuggestion(input, 10, 'sg_1')
  const accepted = acceptSuggestion([suggestion], 'sg_1', 20, 'sg_1_accepted', new Set(['deploy']))
  assert.equal(accepted.skill?.id, 'deploy')
  assert.equal(accepted.skill?.description, 'Ship the TFQ app to staging', 'accepting the improvement keeps the description')
  assert.equal(accepted.skill?.body, 'new body with the smoke test')
}

const revised = await reviewSkillsAfterRun({
  skills: [skill], viewedNames: ['Deploy'], digest: 'run digest',
  complete: async () => JSON.stringify({ action: 'improve', body: 'new body', description: '  Ship and smoke-test staging  ' }),
})
assert.equal(revised[0].description, 'Ship and smoke-test staging', 'a real revised description still applies')
console.log('PASS an empty optional description from the skill review no longer wipes the skill description')
