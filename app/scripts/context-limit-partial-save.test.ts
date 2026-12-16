import assert from 'node:assert/strict'
import { test } from 'node:test'
import { normalizeContextLimitChoices } from '../shared/context-limit-choices'
import { clearHostedContexts, hostedContextIdentity, recordHostedContext } from '../electron/agent/hosted-context'
import { computeContextLimit } from '../electron/main/host/context-limit'
import { recommendedCompactionThreshold } from '../electron/agent/model-context-windows'
import type { Provider } from '../electron/agent/types'

const automatic = {
  contextLimit: 128_000, localContextLimit: 24_000,
  contextLimitExplicit: false, localContextLimitExplicit: false,
}

test('an omitted context limit retains automatic sizing on a partial save', () => {
  assert.deepEqual(normalizeContextLimitChoices({}, automatic), {
    contextLimitExplicit: false, localContextLimitExplicit: false,
  })
  assert.deepEqual(normalizeContextLimitChoices({ contextLimit: 64_000 }, automatic), {
    contextLimitExplicit: true, localContextLimitExplicit: false,
  })
  assert.deepEqual(normalizeContextLimitChoices({ localContextLimit: 8_000 }, automatic), {
    contextLimitExplicit: false, localContextLimitExplicit: true,
  })
})

test('omitted values preserve prior explicit choices and legacy numeric choices', () => {
  assert.deepEqual(normalizeContextLimitChoices({}, {
    ...automatic, contextLimitExplicit: true, localContextLimitExplicit: true,
  }), { contextLimitExplicit: true, localContextLimitExplicit: true })
  assert.deepEqual(normalizeContextLimitChoices({ contextLimit: 128_000, localContextLimit: 24_000 }), {
    contextLimitExplicit: true, localContextLimitExplicit: true,
  })
  assert.deepEqual(normalizeContextLimitChoices(automatic), {
    contextLimitExplicit: false, localContextLimitExplicit: false,
  })
  assert.deepEqual(normalizeContextLimitChoices({ contextLimitExplicit: true }, automatic), {
    contextLimitExplicit: true, localContextLimitExplicit: false,
  })
})

test('a partial save keeps the reported model capacity instead of forcing the default cap', () => {
  const provider: Provider = {
    id: 'fixture', name: 'Fixture', kind: 'local', baseUrl: 'http://127.0.0.1:8000/v1',
    apiKey: '', models: ['fixture-model'],
  }
  clearHostedContexts()
  try {
    recordHostedContext(hostedContextIdentity(provider), 'fixture-model', 262_144)
    const saved = { ...automatic, ...normalizeContextLimitChoices({}, automatic) }
    assert.equal(computeContextLimit(provider, 'fixture-model', {
      cloudLimit: saved.contextLimit, localLimit: saved.localContextLimit,
      contextLimitExplicit: saved.contextLimitExplicit, localContextLimitExplicit: saved.localContextLimitExplicit,
    }), recommendedCompactionThreshold(262_144))
  } finally {
    clearHostedContexts()
  }
})
