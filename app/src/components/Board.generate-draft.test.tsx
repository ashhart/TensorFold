import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

type Deferred = { promise: Promise<void>; resolve(): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: () => void, reject!: (error: unknown) => void
  const promise = new Promise<void>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}

function mount() {
  const hooks = harness(), generated: { text: string; result: Deferred }[] = [], created: any[] = []
  const state: any = {
    tickets: [], rooms: [], projects: [{ id: 'project', name: 'Synthetic' }], settings: { providers: [] },
    generateTickets: (_projectId: string, text: string) => { const result = deferred(); generated.push({ text, result }); return result.promise },
    createTicket: (ticket: unknown) => created.push(ticket),
  }
  const useStore = Object.assign((select: (value: any) => unknown) => select(state), { getState: () => state })
  const { Board } = load('src/components/Board.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/store': { useStore }, '../lib/icons': { Icon: 'icon' }, './ui': { Button: 'ui-button', Menu: 'ui-menu', MenuItem: 'ui-menu-item' },
    '../lib/policy': { allowedProviders: () => [], projectDefaultModel: () => ({}) },
    '../lib/provider-accounts': { modelDisplayName: (_provider: unknown, value: string) => value, providerModelGroups: () => [] },
    '../../shared/ticket-dependencies': { resolveTicketDependencies: () => ({ state: 'ready' }) },
    './board/TicketDetails': { TicketDetailsButton: 'ticket-details', TicketArchiveButton: 'ticket-archive' },
  })
  const render = () => { const tree = hooks.render(() => Board({ projectId: 'project' })); hooks.flush(); return tree }
  const field = () => find(render(), (node) => node.type === 'input' && typeof node.props.onKeyDown === 'function')
  const type = (value: string) => { field().props.onChange({ target: { value } }); render() }
  const generate = () => { const pending = find(render(), (node) => node.type === 'ui-button' && node.props.icon === 'spark').props.onClick(); render(); return pending }
  const enter = () => { field().props.onKeyDown({ key: 'Enter', keyCode: 13, nativeEvent: { isComposing: false, keyCode: 13 }, preventDefault() {} }); render() }
  return { hooks, generated, created, field, type, generate, enter }
}

const typedOn = mount()
typedOn.type('Ship the importer')
const typedOnRun = typedOn.generate()
assert.deepEqual(typedOn.generated.map((entry) => entry.text), ['Ship the importer'])
typedOn.type('Next idea while generating')
typedOn.generated[0].result.resolve(); await typedOnRun; await settle()
assert.equal(typedOn.field().props.value, 'Next idea while generating', 'Text typed during generation survives it')
typedOn.hooks.cleanup()

const added = mount()
added.type('Epic one')
const addedRun = added.generate()
added.type('Quick ticket')
added.enter()
assert.equal(added.created.length, 1, 'Enter still adds the newer idea as a ticket')
added.type('Third idea')
added.generated[0].result.resolve(); await addedRun; await settle()
assert.equal(added.field().props.value, 'Third idea', 'A later idea is kept when generation finishes')
added.hooks.cleanup()

const unchanged = mount()
unchanged.type('  Untouched idea  ')
const unchangedRun = unchanged.generate()
unchanged.generated[0].result.resolve(); await unchangedRun; await settle()
assert.equal(unchanged.field().props.value, '', 'The submitted idea is still cleared after a successful generation')
unchanged.hooks.cleanup()

const failed = mount()
failed.type('Failing idea')
const failedRun = failed.generate()
failed.generated[0].result.reject(new Error('Synthetic generation failure'))
await assert.rejects(failedRun, /Synthetic generation failure/)
await settle()
assert.equal(failed.field().props.value, 'Failing idea', 'A failed generation keeps the idea for a retry')
failed.hooks.cleanup()
console.log('Generating tickets clears only the idea it submitted')
