import assert from 'node:assert/strict'
import { parseAgentSkillDocument } from './agent-skills'

const body = ['# Release Notes', '', 'Drafts release notes from merged pull requests.'].join('\n')

const blank = parseAgentSkillDocument(['---', 'name:', 'description:', '---', body].join('\n'), 'release-notes')
assert.equal(blank.name, 'Release Notes', 'an empty name falls back to the first heading')
assert.equal(blank.description, 'Drafts release notes from merged pull requests.', 'an empty description falls back to the body')

const quoted = parseAgentSkillDocument(['---', 'name: ""', "description: ''", '---', 'Plain body only.'].join('\n'), 'weekly_digest')
assert.equal(quoted.name, 'Weekly Digest', 'with no heading, an empty quoted name falls back to the folder name')
assert.equal(quoted.description, 'Plain body only.')

const set = parseAgentSkillDocument(['---', 'name: Notes', 'description: Short summary', '---', body].join('\n'), 'release-notes')
assert.deepEqual(set, { name: 'Notes', description: 'Short summary' }, 'filled fields still win')
console.log('agent-skills empty front-matter fields: ok')
