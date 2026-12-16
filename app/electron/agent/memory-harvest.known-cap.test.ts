import assert from 'node:assert/strict'
import { harvestPostRunMemoryCandidates } from './memory-harvest'

const said = (...lines: string[]) => lines.map((content) => ({ role: 'user', content }))
const known = ['We always use pnpm.', 'Never edit generated files.', 'Prefer tabs over spaces.']
const thread = said(...known, 'Always run lint before a commit.')

assert.deepEqual(harvestPostRunMemoryCandidates(thread, { existingTexts: known, cap: 3 }), ['Always run lint before a commit.'],
  'facts already remembered do not use up the cap and hide a new one')
assert.deepEqual(harvestPostRunMemoryCandidates(said('Always run lint.', 'Never push on Fridays.', 'Prefer small commits.'), { cap: 2 }),
  ['Always run lint.', 'Never push on Fridays.'], 'the cap still bounds new candidates')
assert.deepEqual(harvestPostRunMemoryCandidates(thread, { existingTexts: [...known, 'always run lint before a commit'], cap: 3 }), [],
  'nothing new is proposed when every fact is known')
console.log('memory-harvest known-cap tests passed')
