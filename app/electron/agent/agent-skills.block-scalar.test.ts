import assert from 'node:assert/strict'
import { parseAgentSkillDocument } from './agent-skills'

const doc = (header: string, field = 'description') => [
  '---',
  'name: Release Notes',
  `${field}: ${header}`,
  '  Drafts release notes from merged pull requests',
  '  and groups them by area.',
  'license: MIT',
  '---',
  '# Body title',
].join('\n')

for (const header of ['>', '>-', '>+', '|', '|-', '|+', '>2', '|2-', '>-2']) {
  assert.equal(parseAgentSkillDocument(doc(header)).description, 'Drafts release notes from merged pull requests and groups them by area.', `"${header}" is a block scalar header`)
}
assert.equal(parseAgentSkillDocument(doc('>-', 'name')).name, 'Drafts release notes from merged pull requests and groups them by area.')
assert.equal(parseAgentSkillDocument(['---', 'name: Compare', 'description: >= 2 inputs required', '---'].join('\n')).description, '>= 2 inputs required')
assert.equal(parseAgentSkillDocument(['---', 'name: Quote', 'description: "|-"', '---'].join('\n')).description, '|-')
