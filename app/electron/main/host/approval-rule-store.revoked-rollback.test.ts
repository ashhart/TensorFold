import assert from 'node:assert/strict'
import type { ApprovalRule } from '../../agent/types'
import { createDurableApprovalRuleStore } from './approval-rule-store'

const now = 10_000
const rule = (id: string, overrides: Partial<ApprovalRule> = {}): ApprovalRule => ({
  id, scope: 'tool', key: `run:${id}`, decision: 'allow', duration: 'always', projectId: 'project-1', workspace: null,
  expiresAt: now + 60_000, maxUses: 5, useCount: 1, createdAt: now - 1_000, updatedAt: now - 1_000, lastUsedAt: null, ...overrides,
})

// A consume write fails after the user revoked that rule (a settings transaction) while the write was in flight.
{
  let rules = [rule('revoked'), rule('kept')]
  const store = createDurableApprovalRuleStore({
    getRules: () => rules,
    setRules: (next) => { rules = next },
    persist: async () => { rules = rules.filter((item) => item.id !== 'revoked'); throw new Error('Synthetic disk failure') },
    now: () => now,
    newId: () => 'unused',
  })
  assert.equal(await store.find('tool', 'run:revoked', { projectId: 'project-1' }), null, 'a use that was not saved grants nothing')
  assert.deepEqual(rules.map((item) => item.id), ['kept'], 'the revoked rule does not come back')
}

// Without a concurrent change, a failed consume still restores the rule's earlier use count.
{
  let rules = [rule('rule-1'), rule('rule-2')]
  const store = createDurableApprovalRuleStore({
    getRules: () => rules,
    setRules: (next) => { rules = next },
    persist: async () => { throw new Error('Synthetic disk failure') },
    now: () => now,
    newId: () => 'unused',
  })
  assert.equal(await store.find('tool', 'run:rule-1', { projectId: 'project-1' }), null)
  assert.deepEqual(rules, [rule('rule-1'), rule('rule-2')])
}

// A remember write fails after another rule was revoked during it.
{
  let rules = [rule('other'), rule('updated', { decision: 'deny' })]
  const store = createDurableApprovalRuleStore({
    getRules: () => rules,
    setRules: (next) => { rules = next },
    persist: async () => { rules = rules.filter((item) => item.id !== 'other'); throw new Error('Synthetic disk failure') },
    now: () => now,
    newId: () => 'unused',
  })
  await assert.rejects(store.remember('tool', 'run:updated', 'allow', 'always', { projectId: 'project-1' }), /disk failure/)
  assert.deepEqual(rules, [rule('updated', { decision: 'deny' })], 'the failed update is undone and the revoked rule stays revoked')
}

// A failed remember of a new rule removes only that rule.
{
  let rules = [rule('other')]
  const store = createDurableApprovalRuleStore({
    getRules: () => rules,
    setRules: (next) => { rules = next },
    persist: async () => { rules = [...rules, rule('added-meanwhile')]; throw new Error('Synthetic disk failure') },
    now: () => now,
    newId: () => 'new-rule',
  })
  await assert.rejects(store.remember('tool', 'run:new', 'allow', 'always', { projectId: 'project-1' }), /disk failure/)
  assert.deepEqual(rules.map((item) => item.id), ['other', 'added-meanwhile'])
}
console.log('PASS a failed approval-rule write undoes only its own change and never restores a revoked rule')
