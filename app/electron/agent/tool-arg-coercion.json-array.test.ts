import assert from 'node:assert/strict'
import { normalizePlanSteps } from './todo-tracker'
import { coerceToolArgs } from './tool-arg-coercion'
import { TOOL_SCHEMAS } from './tool-schemas'

const schema = { type: 'object', properties: { paths: { type: 'array' }, ids: { type: 'array' } } }
assert.deepEqual(coerceToolArgs({ paths: ' ["src/a.ts", "src/b.ts"] ', ids: '[1, 2]' }, schema), { paths: ['src/a.ts', 'src/b.ts'], ids: [1, 2] },
  'an array sent as its JSON text is decoded, not wrapped')
assert.deepEqual(coerceToolArgs({ paths: '[]' }, schema), { paths: [] })

for (const text of ['src/a.ts', '[draft] notes.md', '[1, 2', '{"a": 1}', '"[1]"']) {
  assert.deepEqual(coerceToolArgs({ paths: text }, schema), { paths: [text] }, `a plain string is still wrapped: ${text}`)
}

const updatePlan = TOOL_SCHEMAS.find((tool) => tool.function.name === 'update_plan')!.function.parameters as Record<string, unknown>
const args = coerceToolArgs({ steps: JSON.stringify([{ text: 'Read the code', status: 'done' }, { text: 'Fix the bug' }]) }, updatePlan)
assert.deepEqual(normalizePlanSteps(args.steps).map((step) => [step.text, step.status]), [['Read the code', 'done'], ['Fix the bug', 'pending']],
  'a stringified update_plan list becomes two steps, not one step holding the JSON text')
console.log('tool arg coercion JSON-array tests passed')
