import assert from 'node:assert/strict'
import type { EngineModelProfileSet, Settings } from '../agent/types'
import { loadEngineModelProfiles, updateEngineModelProfiles, validateEngineModelProfileSets } from '../../shared/model-profiles'

const rows: EngineModelProfileSet[] = Array.from({ length: 256 }, (_, index) => ({
  model: `fixture/model-${index}`, revision: 1, activeProfileId: null, profiles: [],
}))
const settings = { engineModelProfiles: rows } as Settings
const before = JSON.stringify(settings)
assert.throws(() => updateEngineModelProfiles(settings, {
  model: 'fixture/model-overflow', expectedRevision: 0, activeProfileId: null, profiles: [],
}), /storage|256|at most/i, 'a new model must be refused before it makes saved profile storage unreadable')
assert.equal(JSON.stringify(settings), before, 'refusal preserves every saved model profile')
assert.equal(loadEngineModelProfiles(settings.engineModelProfiles).engineModelProfilesProblem, undefined)

const edited = updateEngineModelProfiles(settings, {
  model: 'fixture/model-0', expectedRevision: 1, activeProfileId: null, profiles: [],
})
assert.equal(edited.engineModelProfiles?.length, 256, 'editing an existing model at capacity remains allowed')
assert.equal(edited.engineModelProfiles?.find(row => row.model === 'fixture/model-0')?.revision, 2)
assert.equal(validateEngineModelProfileSets(edited.engineModelProfiles).length, 256)
assert.equal(JSON.stringify(settings), before, 'successful updates also leave the input untouched')

const almost = { engineModelProfiles: rows.slice(0, 255) } as Settings
const filled = updateEngineModelProfiles(almost, {
  model: 'fixture/model-new', expectedRevision: 0, activeProfileId: null, profiles: [],
})
assert.equal(validateEngineModelProfileSets(filled.engineModelProfiles).length, 256)
assert.equal(loadEngineModelProfiles(filled.engineModelProfiles).engineModelProfilesProblem, undefined)
console.log('PASS model profile saves preserve the storage capacity invariant and allow edits at capacity')
