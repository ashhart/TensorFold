import assert from 'node:assert/strict'
import { test } from 'node:test'
import { DEFAULT_BUDGET, thinkingFields } from '../src/chatBudget.ts'

test('new chat uses the server budget even when the model supports explicit limits', () => {
  for (const supported of [false, true]) {
    assert.deepEqual(thinkingFields('default', DEFAULT_BUDGET, supported), {})
  }
})

test('supported explicit budgets reach the request while unsupported and disabled budgets are omitted', () => {
  const thinkingOn = { chat_template_kwargs: { enable_thinking: true } }
  assert.deepEqual(thinkingFields('on', 2048, false), thinkingOn) // saved setting on Ripple
  assert.deepEqual(thinkingFields('on', 2048, true), { ...thinkingOn, thinking_budget: 2048 })
  assert.deepEqual(thinkingFields('default', 1024, true), { thinking_budget: 1024 })
  assert.deepEqual(thinkingFields('off', 2048, true), { chat_template_kwargs: { enable_thinking: false } })
})
