import assert from 'node:assert/strict'
import { approvalPolicyScope } from './approval-policy'

const patch = (...headers: string[]) => ['*** Begin Patch', ...headers, '@@', '-a', '+b', '*** End Patch'].join('\n')
const inPlace = approvalPolicyScope('tool', 'apply_patch', { patch: patch('*** Update File: src/safe.ts') })
const moved = approvalPolicyScope('tool', 'apply_patch', { patch: patch('*** Update File: src/safe.ts', '*** Move to: .github/workflows/deploy.yml') })

assert.notEqual(moved.key, inPlace.key, 'an Always rule for editing src/safe.ts must not approve moving it over a CI workflow')
assert.match(moved.label, /\.github\/workflows\/deploy\.yml/, 'the approval prompt names the file the patch writes')
assert.match(moved.label, /src\/safe\.ts/, 'the source file stays in the label')

const movedElsewhere = approvalPolicyScope('tool', 'apply_patch', { patch: patch('*** Update File: src/safe.ts', '*** Move to: src/renamed.ts') })
assert.notEqual(movedElsewhere.key, moved.key, 'each move destination gets its own key')
assert.equal(approvalPolicyScope('tool', 'apply_patch', { patch: patch('*** Update File: src/safe.ts') }).key, inPlace.key, 'plain edits keep a stable key')
console.log('approval-policy patch move tests passed')
