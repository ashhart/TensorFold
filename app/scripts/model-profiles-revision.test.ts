import assert from 'node:assert/strict'
import { defaultEngineModelProfile, updateEngineModelProfiles } from '../shared/model-profiles'
import { defaultSettings } from '../electron/store/defaults'

const generation = { ...defaultEngineModelProfile(8192), temperature: 0.7 }
const row = { model: 'example/model-a', activeProfileId: 'warm', profiles: [{ id: 'warm', name: 'Warm', ...generation }] }
let settings = updateEngineModelProfiles(defaultSettings(), { ...row, expectedRevision: 0 })
settings = updateEngineModelProfiles(settings, { ...row, expectedRevision: 1 })
settings = updateEngineModelProfiles(settings, { ...row, profiles: [...row.profiles, { id: 'cool', name: 'Cool', ...generation, temperature: 0.2 }], expectedRevision: 2 })
assert.equal(settings.engineModelProfiles?.[0].revision, 3)

// A stale editor that sends the same model with surrounding spaces is still checked against the stored revision.
for (const model of [' example/model-a', 'example/model-a ', '  example/model-a  ']) {
  assert.throws(() => updateEngineModelProfiles(settings, { ...row, model, expectedRevision: 0 }), /changed elsewhere/, JSON.stringify(model))
  assert.throws(() => updateEngineModelProfiles(settings, { ...row, model, expectedRevision: 2 }), /changed elsewhere/)
}
assert.deepEqual(settings.engineModelProfiles?.[0].profiles.map((profile) => profile.id), ['warm', 'cool'], 'the saved profiles survive')

// With the current revision a padded save edits the stored set in place and advances its revision.
const edited = updateEngineModelProfiles(settings, { ...row, model: ' example/model-a ', expectedRevision: 3 })
assert.equal(edited.engineModelProfiles?.length, 1)
assert.deepEqual(edited.engineModelProfiles?.[0], { ...row, revision: 4 })

// A new model still starts at revision 1, and a blank or invalid model is still refused before anything is stored.
const added = updateEngineModelProfiles(settings, { ...row, model: ' example/model-b ', expectedRevision: 0 })
assert.deepEqual(added.engineModelProfiles?.map((entry) => [entry.model, entry.revision]), [['example/model-a', 3], ['example/model-b', 1]])
assert.throws(() => updateEngineModelProfiles(settings, { ...row, model: '   ', expectedRevision: 0 }), /Model must contain/)
assert.throws(() => updateEngineModelProfiles(settings, { ...row, model: 'bad\nmodel', expectedRevision: 0 }), /Model must contain/)

console.log('Model profile saves check the revision of the trimmed model they store, so padding cannot overwrite newer edits')
