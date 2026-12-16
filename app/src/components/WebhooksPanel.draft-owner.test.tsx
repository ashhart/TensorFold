import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

type Deferred = { promise: Promise<any>; resolve(value: unknown): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: (value: unknown) => void, reject!: (error: unknown) => void
  const promise = new Promise<any>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const endpoint = (id: string, name: string, path: string) => ({ id, name, direction: 'inbound', enabled: false, scope: 'global', path, replayWindowSeconds: 300, capturePolicy: 'metadata', triggerPolicy: 'notify', eventKinds: [], approvalRequired: false, deliveries: [] })
const snapshot = (nameA = 'Endpoint A') => ({ endpoints: [endpoint('endpoint-a', nameA, '/hooks/a'), endpoint('endpoint-b', 'Endpoint B', '/hooks/b')], listener: { listening: false, port: 0, routes: 0 } })

function mount() {
  const hooks = harness(), saves: { input: any; result: Deferred }[] = []
  const api = {
    getWebhooks: async () => snapshot(),
    saveWebhook: (input: unknown) => { const result = deferred(); saves.push({ input, result }); return result.promise },
  }
  const { WebhooksPanel } = load('src/components/WebhooksPanel.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' }, './ui': { Button: 'ui-button', Input: 'ui-input', Toggle: 'ui-toggle' },
  })
  const render = () => { const tree = hooks.render(() => WebhooksPanel()); hooks.flush(); return tree }
  const pencil = (id: string) => find(find(render(), (node) => node.props?.['data-testid'] === `webhook-${id}`), (node) => node.type === 'button' && !!find(node, (icon) => icon.type === 'icon' && icon.props.name === 'pencil'))
  const nameField = () => find(render(), (node) => node.type === 'ui-input' && node.props.placeholder === 'Name (e.g. GitHub CI)')
  const pathField = () => find(render(), (node) => node.type === 'ui-input' && node.props.placeholder === '/hooks/github')
  const type = (value: string) => { nameField().props.onChange({ target: { value } }); render() }
  const save = () => { const pending = find(render(), (node) => node.type === 'ui-button' && text(node) === 'Save').props.onClick(); render(); return pending }
  const open = async (id: string) => { pencil(id).props.onClick(); render(); await settle() }
  return { hooks, saves, render, nameField, pathField, type, save, open }
}

const edited = mount()
edited.render(); await settle()
await edited.open('endpoint-a')
edited.type('Submitted A')
const editedSave = edited.save()
assert.equal(edited.saves.length, 1)
assert.equal(edited.saves[0].input.id, 'endpoint-a')
assert.equal(edited.saves[0].input.name, 'Submitted A')
edited.type('Newer A')
edited.saves[0].result.resolve(snapshot('Submitted A')); await editedSave; await settle()
assert.ok(edited.nameField(), 'A completed save keeps an editor that changed after submission')
assert.equal(edited.nameField().props.value, 'Newer A')
assert.equal(edited.pathField().props.value, '/hooks/a')
assert.match(text(find(edited.render(), (node) => node.props?.['data-testid'] === 'webhook-endpoint-a')), /Submitted A/, 'The saved snapshot is still published')
edited.hooks.cleanup()

const switched = mount()
switched.render(); await settle()
await switched.open('endpoint-a')
switched.type('Submitted A')
const switchedSave = switched.save()
await switched.open('endpoint-b')
switched.type('Unsent B')
switched.saves[0].result.resolve(snapshot('Submitted A')); await switchedSave; await settle()
assert.equal(switched.nameField()?.props.value, 'Unsent B', 'Another endpoint opened during the save keeps its unsent draft')
assert.equal(switched.pathField().props.value, '/hooks/b')
assert.equal(switched.saves.length, 1, 'Nothing else is saved automatically')
switched.hooks.cleanup()

const unchanged = mount()
unchanged.render(); await settle()
await unchanged.open('endpoint-a')
unchanged.type('Submitted A')
const unchangedSave = unchanged.save()
unchanged.saves[0].result.resolve(snapshot('Submitted A')); await unchangedSave; await settle()
assert.equal(unchanged.nameField(), undefined, 'An unchanged submitted draft still closes after a successful save')
unchanged.hooks.cleanup()

const rejected = mount()
rejected.render(); await settle()
await rejected.open('endpoint-a')
const rejectedSave = rejected.save()
await rejected.open('endpoint-b')
rejected.type('Unsent B')
rejected.saves[0].result.reject(new Error('Synthetic save failure'))
await assert.rejects(rejectedSave, /Synthetic save failure/)
await settle()
assert.equal(rejected.nameField()?.props.value, 'Unsent B', 'A failed save leaves the current editor in place')
rejected.hooks.cleanup()
console.log('A late webhook save closes only the draft it submitted')
