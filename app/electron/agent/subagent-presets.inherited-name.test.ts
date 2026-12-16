import assert from 'node:assert/strict'
import { applySubAgentPreset, normalizeSubAgentPreset } from './subagent-presets'

for (const name of ['constructor', 'toString', '__proto__', 'hasOwnProperty', 'valueOf']) {
  assert.equal(normalizeSubAgentPreset(name), null, `"${name}" is not a preset`)
}
assert.equal(applySubAgentPreset(normalizeSubAgentPreset('constructor'), 'Fix the build'), 'Fix the build', 'an unknown name leaves the task alone')
assert.equal(normalizeSubAgentPreset('reviewer')?.role, 'reviewer')
assert.ok(applySubAgentPreset(normalizeSubAgentPreset('scout'), 'Map the repo').startsWith('You are a read-only research scout.'))
console.log('subagent preset inherited-name tests passed')
