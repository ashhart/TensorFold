import assert from 'node:assert/strict'
import { harvestPostRunMemoryCandidates } from './memory-harvest'

const said = (content: string) => [{ role: 'user', content }]

assert.deepEqual(harvestPostRunMemoryCandidates(said('I always trust the CI results.'), { existingTexts: ['Rust'] }),
  ['I always trust the CI results.'], 'a memory about Rust does not hide one about trusting CI')
assert.deepEqual(harvestPostRunMemoryCandidates(said('I prefer Google Docs for specs.'), { existingTexts: ['Prefer Go'] }),
  ['I prefer Google Docs for specs.'], 'a memory about Go does not hide one about Google Docs')
assert.deepEqual(harvestPostRunMemoryCandidates(said('We always use pnpm workspaces.'), { existingTexts: ['always use pnpm'] }), [],
  'a candidate that contains a known memory word for word is still a duplicate')
assert.deepEqual(harvestPostRunMemoryCandidates(said('Always use pnpm.'), { existingTexts: ['We always use pnpm for installs'] }), [],
  'a candidate contained in a known memory is still a duplicate')
console.log('memory-harvest word dedup tests passed')
