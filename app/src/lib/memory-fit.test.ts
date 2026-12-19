import assert from 'node:assert/strict'
import {
  EXACTNESS_BADGE_LABEL,
  MAX_MEMORY_BYTES,
  MEMORY_FIT_LABELS,
  MEMORY_FIT_TIGHT_RATIO,
  memoryFitStatus,
  resolveAvailableMemoryBytes,
} from './memory-fit'
import { modelPickerChoices } from './model-picker'
import type { EngineSnapshot, Provider } from './types'

const GIB = 1024 ** 3

// Fits VRAM/Unified when footprint is at or below the tight threshold with KV headroom.
{
  const comfortable = memoryFitStatus(8 * GIB, 24 * GIB, true)
  assert.equal(comfortable.tier, 'fits')
  assert.equal(comfortable.label, 'Fits VRAM/Unified')
  assert.equal(comfortable.tone, 'ok')
  assert.equal(comfortable.usagePercent, 33)
  assert.equal(comfortable.headroomBytes, 16 * GIB)
  assert.equal(comfortable.exactnessLabel, '100% Exact (FP16/BF16 KV)')
  assert.equal(comfortable.kvExact, true)

  const exactBoundary = memoryFitStatus(85 * GIB, 100 * GIB, true)
  assert.equal(exactBoundary.tier, 'fits')
  assert.equal(exactBoundary.label, MEMORY_FIT_LABELS.fits)
  assert.equal(exactBoundary.ratio, MEMORY_FIT_TIGHT_RATIO)
  assert.equal(exactBoundary.usagePercent, 85)

  const omittedHeadroom = memoryFitStatus(10 * GIB, 32 * GIB)
  assert.equal(omittedHeadroom.tier, 'fits')
  assert.equal(omittedHeadroom.label, 'Fits VRAM/Unified')

  const nullHeadroom = memoryFitStatus(10 * GIB, 32 * GIB, null)
  assert.equal(nullHeadroom.tier, 'fits')
}

// Tight — Reduce Context when utilization exceeds 85% or KV headroom is unavailable.
{
  const aboveTight = memoryFitStatus(86 * GIB, 100 * GIB, true)
  assert.equal(aboveTight.tier, 'tight')
  assert.equal(aboveTight.label, 'Tight — Reduce Context')
  assert.equal(aboveTight.tone, 'warn')
  assert.equal(aboveTight.usagePercent, 86)
  assert.equal(aboveTight.headroomBytes, 14 * GIB)
  assert.equal(aboveTight.exactnessLabel, EXACTNESS_BADGE_LABEL)

  const exactCapacity = memoryFitStatus(24 * GIB, 24 * GIB, true)
  assert.equal(exactCapacity.tier, 'tight')
  assert.equal(exactCapacity.label, 'Tight — Reduce Context')
  assert.equal(exactCapacity.usagePercent, 100)
  assert.equal(exactCapacity.headroomBytes, 0)

  const noKvHeadroom = memoryFitStatus(4 * GIB, 32 * GIB, false)
  assert.equal(noKvHeadroom.tier, 'tight')
  assert.equal(noKvHeadroom.label, 'Tight — Reduce Context')
  assert.equal(noKvHeadroom.tone, 'warn')
  assert.equal(noKvHeadroom.usagePercent, 13)
}

// Spills to SSD Tier whenever model footprint exceeds available VRAM/Unified memory.
{
  const spills = memoryFitStatus(30 * GIB, 24 * GIB, true)
  assert.equal(spills.tier, 'spills')
  assert.equal(spills.label, 'Spills to SSD Tier')
  assert.equal(spills.tone, 'bad')
  assert.equal(spills.usagePercent, 125)
  assert.equal(spills.headroomBytes, -6 * GIB)
  assert.equal(spills.exactnessLabel, EXACTNESS_BADGE_LABEL)

  const spillsNoKv = memoryFitStatus(30 * GIB, 24 * GIB, false)
  assert.equal(spillsNoKv.tier, 'spills')
  assert.equal(spillsNoKv.label, 'Spills to SSD Tier')

  const extremeRatio = memoryFitStatus(MAX_MEMORY_BYTES, 1, true)
  assert.equal(extremeRatio.tier, 'spills')
  assert.equal(extremeRatio.usagePercent, MAX_MEMORY_BYTES)
  assert.equal(Number.isFinite(extremeRatio.ratio!), true)
  assert.equal(Number.isFinite(extremeRatio.headroomBytes!), true)
}

// Missing, zero, negative, non-finite, and overflow byte inputs return unknown gracefully.
{
  const invalidCases: Array<[number | null | undefined, number | null | undefined]> = [
    [null, 16 * GIB],
    [undefined, 16 * GIB],
    [8 * GIB, null],
    [8 * GIB, undefined],
    [0, 16 * GIB],
    [-0, 16 * GIB],
    [8 * GIB, 0],
    [-8 * GIB, 16 * GIB],
    [8 * GIB, -16 * GIB],
    [Number.NaN, 16 * GIB],
    [8 * GIB, Number.NaN],
    [Number.POSITIVE_INFINITY, 16 * GIB],
    [8 * GIB, Number.POSITIVE_INFINITY],
    [Number.NEGATIVE_INFINITY, 16 * GIB],
    [Number.MAX_VALUE, 16 * GIB],
    [16 * GIB, Number.MAX_VALUE],
    [MAX_MEMORY_BYTES + 2, 16 * GIB],
    [16 * GIB, MAX_MEMORY_BYTES + 2],
    [MAX_MEMORY_BYTES, Number.MIN_VALUE],
  ]
  for (const [modelBytes, availableBytes] of invalidCases) {
    const result = memoryFitStatus(modelBytes, availableBytes, true)
    assert.equal(result.tier, 'unknown', `expected unknown for (${String(modelBytes)}, ${String(availableBytes)})`)
    assert.equal(result.label, 'Memory Fit Unverified')
    assert.equal(result.tone, 'muted')
    assert.equal(result.ratio, null)
    assert.equal(result.usagePercent, null)
    assert.equal(result.headroomBytes, null)
    assert.equal(result.exactnessLabel, EXACTNESS_BADGE_LABEL)
    assert.equal(result.kvExact, true)
  }
}

// Identical inputs always yield identical deterministic outputs.
{
  const first = memoryFitStatus(18 * GIB, 20 * GIB, true)
  const second = memoryFitStatus(18 * GIB, 20 * GIB, true)
  assert.deepEqual(first, second)
}

// resolveAvailableMemoryBytes prefers memoryLimitBytes and falls back to totalMemoryBytes.
{
  assert.equal(resolveAvailableMemoryBytes({ memoryLimitBytes: 22 * GIB, totalMemoryBytes: 32 * GIB }), 22 * GIB)
  assert.equal(resolveAvailableMemoryBytes({ memoryLimitBytes: 0, totalMemoryBytes: 32 * GIB }), 32 * GIB)
  assert.equal(resolveAvailableMemoryBytes({ memoryLimitBytes: Number.NaN, totalMemoryBytes: 32 * GIB }), 32 * GIB)
  assert.equal(resolveAvailableMemoryBytes({ memoryLimitBytes: 0, totalMemoryBytes: 0 }), null)
  assert.equal(resolveAvailableMemoryBytes(null), null)
}

// modelPickerChoices computes fit tiers for built-in local checkpoints and omits them for cloud models.
{
  const local = {
    id: 'tensorfold', name: 'TensorFold', source: 'tensorfold', kind: 'local', baseUrl: '',
    models: ['tfq/fits', 'tfq/tight', 'tfq/spills'],
  } as Provider
  const cloud = {
    id: 'cloud', name: 'Cloud', kind: 'cloud', baseUrl: 'https://models.example.test/v1', models: ['remote-a'],
  } as Provider
  const engine = {
    status: { available: true, state: 'ready', model: 'tfq/fits', contextTokens: 16384, totalMemoryBytes: 32 * GIB, memoryLimitBytes: 24 * GIB },
    installed: [
      { repo: 'tfq/fits', title: 'TFQ Fits', format: 'TFQ4', memoryFloorBytes: 12 * GIB, fitsMemory: true },
      { repo: 'tfq/tight', title: 'TFQ Tight', format: 'TFQ4', memoryFloorBytes: 22 * GIB, fitsMemory: true },
      { repo: 'tfq/spills', title: 'TFQ Spills', format: 'TFQ6', memoryFloorBytes: 30 * GIB, fitsMemory: false },
    ],
    suggestions: [], performance: null, pulls: [], hubCache: '',
  } as unknown as EngineSnapshot

  const choices = modelPickerChoices([local, cloud], engine)
  assert.equal(choices.find((entry) => entry.model === 'tfq/fits')?.memoryFit?.label, 'Fits VRAM/Unified')
  assert.equal(choices.find((entry) => entry.model === 'tfq/tight')?.memoryFit?.label, 'Tight — Reduce Context')
  assert.equal(choices.find((entry) => entry.model === 'tfq/spills')?.memoryFit?.label, 'Spills to SSD Tier')
  assert.equal(choices.find((entry) => entry.model === 'tfq/fits')?.memoryFit?.exactnessLabel, EXACTNESS_BADGE_LABEL)
  assert.equal(choices.find((entry) => entry.model === 'remote-a')?.memoryFit, null)
}

console.log('memoryFitStatus: deterministic tiers, KV headroom, edge guards and picker integration passed')
