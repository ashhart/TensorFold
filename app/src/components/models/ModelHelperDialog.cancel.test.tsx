import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

if (!('document' in globalThis)) Object.defineProperty(globalThis, 'document', { configurable: true, value: { body: {} } })
const hooks = harness(), runs: Array<{ input: any; reject(error: Error): void }> = [], cancelled: string[] = []
const route = { providerId: 'local', accountId: null, model: 'synthetic-helper' }
const state: any = { settings: { modelHelperDefaults: { document_extraction: route } } }
const api: any = {
  modelHelperRun: (input: any) => new Promise((_resolve, reject) => { runs.push({ input, reject }) }),
  modelHelperCancel: async (id: string) => { cancelled.push(id) },
}
const { ModelHelperDialog } = load('src/components/models/ModelHelperDialog.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node }, '../../lib/ipc': { api },
  '../../lib/store': { useStore: (select: any) => select(state) }, '../navigation/useAccessibleDialog': { useAccessibleDialog() {} },
  '../documents/DocumentEvidenceButtons': { DocumentEvidenceButtons: 'sources-fixture' },
})
const render = () => hooks.render(() => ModelHelperDialog({ thread: { id: 'synthetic-thread' }, onClose() {} }))
const button = (label: string) => find(render(), (node) => node.type === 'button' && text(node) === label)
const alert = () => find(render(), (node) => node.props?.role === 'alert')
render(); hooks.flush()
find(render(), (node) => node.type === 'textarea').props.onChange({ target: { value: 'Supplied source text.' } })
button('Run local helper').props.onClick()
assert.ok(button('Cancel helper'), 'a running helper can be cancelled')
button('Cancel helper').props.onClick()
assert.deepEqual(cancelled, [runs[0].input.requestId], 'Cancel asks the host to stop the running request')
runs[0].reject(new Error('Helper job cancelled.')); await settle()
assert.equal(alert(), undefined, 'A helper the user cancelled is not reported as a failed helper or model')
assert.ok(button('Run local helper'), 'the dialog is ready to run again')
button('Run local helper').props.onClick()
runs[1].reject(new Error('The helper response ended without a complete finish')); await settle()
assert.match(text(alert()), /The selected helper could not finish/, 'a helper that fails on its own is still reported')
console.log('PASS cancelling a local helper job does not report it as a helper or model failure')
