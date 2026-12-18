import assert from 'node:assert/strict'
import { addSuggestion, isDuplicateSuggestion } from './suggestions.ts'

// Underscores and a `$` skill prefix name the same artifact, as in the skill curator's duplicate check.
const corpus = { skills: [{ name: 'deploy_app' }], commands: [{ name: 'release_notes' }] }
assert.equal(isDuplicateSuggestion({ kind: 'skill', name: 'Deploy app', body: 'steps' }, corpus), true)
assert.equal(isDuplicateSuggestion({ kind: 'skill', name: '$deploy-app', body: 'steps' }, corpus), true)
assert.equal(isDuplicateSuggestion({ kind: 'command', name: '/release-notes', body: 'write notes' }, corpus), true)
const pending = addSuggestion([], { kind: 'command', name: 'ship_it', body: 'run release.sh' }, {}, 1, 'sg1').list
assert.equal(addSuggestion(pending, { kind: 'command', name: 'Ship it', body: 'run release.sh' }, {}, 2, 'sg2').added, null)

// Different names are still filed.
assert.equal(isDuplicateSuggestion({ kind: 'skill', name: 'deploy apps', body: 'steps' }, corpus), false)
console.log('suggestions: names that differ only by _ or a $ prefix are duplicates')
