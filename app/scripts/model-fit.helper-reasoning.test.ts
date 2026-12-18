import assert from 'node:assert/strict'
import { MODEL_PROBE_REVISION, eligibleHelperRoute, emptyModelChecks, modelQualificationKey } from '../shared/model-fit'
import type { ModelCheckState, ModelQualificationReport } from '../shared/model-fit'

const route = { providerId: 'local', accountId: null, model: 'fixture' }
const checks = emptyModelChecks()
checks.text = { state: 'observed', message: 'Text observed.' }
const report: ModelQualificationReport = {
  ...route, key: modelQualificationKey(route), identity: 'a'.repeat(64), requestId: 'fixture',
  requestedChecks: ['text', 'reasoning'], probeRevision: MODEL_PROBE_REVISION,
  revision: 1, checkedAt: 1, state: 'complete', checks,
}
const choose = (reasoning: boolean, qualification = report) => eligibleHelperRoute({
  role: 'search', preferred: route,
  candidates: [{ route, local: true, available: true, report: qualification }],
  requirements: { localOnly: true, reasoning },
})

for (const state of ['unknown', 'requested', 'cancelled', 'failed', 'unsupported'] as ModelCheckState[]) {
  checks.reasoning = { state, message: state }
  const result = choose(true)
  assert.equal(result.route, null, `reasoning ${state} must not qualify a reasoning helper`)
  assert.ok(result.reason)
}
checks.reasoning = { state: 'observed', message: 'Reasoning observed.' }
assert.deepEqual(choose(true).route, route)
checks.reasoning = { state: 'unknown', message: 'Not checked.' }
assert.deepEqual(choose(false).route, route)
checks.reasoning = { state: 'observed', message: 'Reasoning observed.' }
assert.equal(choose(true, { ...report, probeRevision: MODEL_PROBE_REVISION - 1 }).route, null)
checks.text = { state: 'unknown', message: 'Not checked.' }
assert.equal(choose(true).route, null)
console.log('PASS helper reasoning requirements need current observed reasoning and text checks')
