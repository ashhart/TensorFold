import assert from 'node:assert/strict'
import { parseBotRecipe, recipeForBot } from '../shared/bot-recipe'
import type { AgentPreset } from '../src/lib/types'

const preset: AgentPreset = { id: 'fixture-preset', name: 'Research partner', role: 'Check evidence', lane: 'research', instructions: 'Cite sources.', providerId: 'fixture-local', providerAccountId: null, model: 'fixture-model', approvalScope: 'review', executionTarget: 'vm', paused: false, createdAt: 1, updatedAt: 2 }
const recipe = (name: string) => JSON.stringify({ format: 'tensorfold.bot-recipe', version: 1, bot: { name, role: '', instructions: '', lane: 'research' } })

// The Bots editor saves these names; dots inside a name are not a path segment.
for (const name of ['Thinking...', 'v2..final', '..hidden notes', 'Wait..']) {
  const preview = recipeForBot({ ...preset, name })
  assert.equal(preview.recipe.bot.name, name, name)
  assert.equal(parseBotRecipe(preview.text).bot.name, name, name)
  assert.equal(parseBotRecipe(recipe(name)).bot.name, name, name)
}
for (const name of ['..', ' .. ', '../escape', 'folder/escape', 'folder\\escape', '..\\escape']) {
  assert.throws(() => parseBotRecipe(recipe(name)), /path separators or traversal/, name)
  assert.throws(() => recipeForBot({ ...preset, name }), /path separators or traversal/, name)
}
console.log('PASS bot recipes keep names with dots and still refuse separators and a bare .. name')
