import assert from 'node:assert/strict'
import * as format from '../../lib/engine-format'
import * as memoryFit from '../../lib/memory-fit'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const hooks = harness()
let deletes = 0
const { MemoryFitBadge } = load('src/components/models/MemoryFitBadge.tsx', {
  'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  '../../lib/engine-format': format, '../../lib/memory-fit': memoryFit,
})
const { InstalledRow } = load('src/components/models/ModelRows.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '), '../../lib/icons': { Icon: 'icon' }, '../ui': { Button: 'button' },
  '../../lib/engine': { VERDICT_BADGES: {}, canDownload: () => true, formatBytes: (value: number) => `${value} B`, pullPercent: () => 0 },
  '../../lib/turn-stats-line': { repoDisplayName: (repo: string) => repo }, './download-display': {},
  './MemoryFitBadge': { MemoryFitBadge }, '../../lib/memory-fit': memoryFit,
})
const props = {
  model: { repo: 'fixture/Model', title: 'Friendly model', source: 'download', fitsMemory: true, weightsBytes: 1024 }, status: { state: 'idle', model: null },
  hubCache: 'the Hugging Face cache', onLoad() {}, onUnload() {}, onTask() {}, onChat() {}, onDelete: async () => { deletes++; throw new Error('The model is still loading in another window') },
}
const render = () => hooks.render(() => InstalledRow(props))
const button = (label: string) => find(render(), (node) => node.type === 'button' && (node.props['aria-label'] === label || text(node) === label))
const alert = () => find(render(), (node) => node.props?.role === 'alert')
const confirmDelete = () => { button('More actions for Friendly model').props.onClick(); button('Delete download…').props.onClick() }
confirmDelete()
assert.equal(alert(), undefined, 'a fresh confirmation shows no error')
button('Delete').props.onClick(); await settle()
assert.equal(deletes, 1)
assert.match(text(alert()), /still loading in another window/, 'the failed delete is reported in the confirmation')
button('Cancel').props.onClick()
assert.equal(button('Delete'), undefined, 'Cancel closes the confirmation')
confirmDelete()
assert.equal(alert(), undefined, 'Reopening the confirmation after Cancel does not show the earlier delete error')
assert.equal(deletes, 1, 'nothing was deleted or retried on reopening')
console.log('PASS a cancelled delete confirmation does not reopen with the previous delete error')
