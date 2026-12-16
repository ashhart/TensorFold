import assert from 'node:assert/strict'
import { ModelComparisons } from './model-comparison'
import type { EngineModelPreviewResult } from '../types/model-preview'

let finishRestore!: () => void
let restoring!: () => void
const restoreStarted = new Promise<void>((resolve) => { restoring = resolve })
const released: string[] = []
const comparisons = new ModelComparisons({
  assertAllowed: () => {},
  reserve: async () => ({
    owner: Symbol('comparison'),
    previousModel: 'Fixture/Previous',
    restore: () => new Promise<void>((resolve) => { finishRestore = resolve; restoring() }),
    release: () => { released.push('released') },
  }),
  validateModels: async () => {},
  measure: async (model) => ({ model } as unknown as EngineModelPreviewResult),
})

const id = 'comparison_restore_cancel'
const pending = comparisons.start({ id, models: ['Fixture/CompareA', 'Fixture/CompareB'], prompt: 'Synthetic prompt.' })
await restoreStarted
assert.equal(comparisons.snapshot(id)?.state, 'restoring')
assert.equal(comparisons.cancel(id), false, 'a comparison whose rows all finished can no longer be cancelled')
finishRestore()
const result = await pending
assert.equal(result.state, 'complete', 'a cancel sent while the previous model is restored does not discard the results')
assert.deepEqual(result.rows.map((row) => row.state), ['complete', 'complete'])
assert.equal(result.restored, true)
assert.deepEqual(released, ['released'])
assert.equal(comparisons.busy, false)
