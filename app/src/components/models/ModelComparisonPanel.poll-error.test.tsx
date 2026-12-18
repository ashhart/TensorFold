import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

let finish: (value: unknown) => void = () => {}
let fail: (error: Error) => void = () => {}
let tick: () => void = () => {}
const pollError = new Error('The built-in engine is not running in this process.')
Object.defineProperty(globalThis, 'window', { configurable: true, value: { setInterval: (callback: () => void) => { tick = callback; return 1 }, clearInterval() {} } })
const hooks = harness()
const { ModelComparisonPanel } = load('src/components/models/ModelComparisonPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, './ModelsDrawer': { ModelsDrawer: 'drawer' }, '../../lib/turn-stats-line': { repoDisplayName: (repo: string) => repo },
  '../../lib/ipc': { api: { onEngineEvent: () => () => {}, engineCancelComparison: async () => true, engineComparisonStatus: async () => { throw pollError },
    engineCompareModels: () => new Promise((resolve, reject) => { finish = resolve; fail = reject }) } },
})
const models = [{ repo: 'Fixture/A', title: 'Model A', fitsMemory: true }, { repo: 'Fixture/B', title: 'Model B', fitsMemory: true }]
const render = () => { const tree = hooks.render(() => ModelComparisonPanel({ models, activeModel: 'Fixture/A', locked: false, onClose() {} })); hooks.flush(); return tree }
const shown = (tree: any, role: string) => { const node = find(tree, (item) => item.type === 'p' && item.props.role === role); return node ? text(node) : null }
const run = async () => {
  const start = find(render().props.footer, (item) => item.type === 'button' && item.props.children === 'Compare models')
  assert.ok(start, 'the Compare models button renders')
  void start.props.onClick()
  await settle()
  render()
  tick()
  await settle()
  assert.equal(shown(render(), 'alert'), pollError.message, 'a failed status check is reported while the comparison runs')
}
await run()
finish({ id: 'fixture', revision: 5, state: 'complete', previousModel: 'Fixture/Prior', restored: true, restoreError: null, rows: [] })
await settle()
const done = render()
assert.equal(shown(done, 'status'), 'Comparison complete.', 'the finished comparison is shown')
assert.equal(shown(done, 'alert'), null, 'A finished comparison no longer shows the error of a status check made while it ran')
await run()
fail(new Error('Synthetic busy request refused'))
await settle()
assert.equal(shown(render(), 'alert'), 'Synthetic busy request refused', 'a comparison that fails still shows its own error')
console.log('PASS a finished model comparison clears the error left by a failed status check')
