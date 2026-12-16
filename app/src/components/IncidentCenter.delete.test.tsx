import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

type Deferred = { promise: Promise<void>; resolve(): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: () => void, reject!: (error: unknown) => void
  const promise = new Promise<void>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const incident = (id: string, title: string) => ({ id, title, severity: 'sev3', status: 'open', summary: '', createdAt: 1, updatedAt: 1, scan: { status: 'idle' }, mitigations: [], timeline: [] })
const listeners = new Map<string, () => void>()
Object.assign(globalThis, { window: { addEventListener: (name: string, callback: () => void) => listeners.set(name, callback), removeEventListener: (name: string) => listeners.delete(name) } })

function mount() {
  const center = harness(), detail = harness(), deletes: { id: string; result: Deferred }[] = []
  let persisted = [incident('incident-a', 'Checkout errors'), incident('incident-b', 'Slow search')]
  const api = {
    getIncidents: async () => persisted,
    onIncident: () => () => {},
    deleteIncident: (id: string) => {
      const result = deferred(); deletes.push({ id, result })
      return result.promise.then(() => { persisted = persisted.filter((item) => item.id !== id) })
    },
  }
  let active = center
  const react = new Proxy({}, { get: (_target, name) => active.hooks[name] })
  const { IncidentCenter } = load('src/components/IncidentCenter.tsx', {
    react, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '), '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' },
  })
  const renderCenter = () => { active = center; const tree = center.render(() => IncidentCenter()); center.flush(); return tree }
  const rail = () => find(renderCenter(), (node) => node.props?.className?.includes('w-[260px]'))
  const row = (title: string) => find(rail(), (node) => node.type === 'button' && text(node).includes(title))
  const pane = () => find(renderCenter(), (node) => typeof node.type === 'function' && node.type.name === 'IncidentDetail')
  const renderDetail = () => { const element = pane(); active = detail; const tree = detail.render(() => element.type(element.props)); detail.flush(); active = center; return tree }
  const trash = () => find(renderDetail(), (node) => node.type === 'button' && node.props.title === 'Delete incident')
  const open = async () => { renderCenter(); listeners.get('vontra:incidents')!(); renderCenter(); await settle() }
  const select = (title: string) => { row(title).props.onClick(); renderCenter() }
  return { center, detail, deletes, open, row, pane, renderDetail, trash, select }
}

const removed = mount()
await removed.open()
removed.select('Checkout errors')
removed.trash().props.onClick()
assert.deepEqual(removed.deletes.map((entry) => entry.id), ['incident-a'], 'Delete asks the host to remove the incident')
assert.equal(removed.trash().props.disabled, true, 'Delete is disabled while the host removes the incident')
assert.ok(removed.row('Checkout errors'), 'The incident stays listed until the host confirms the deletion')
removed.deletes[0].result.resolve(); await settle()
assert.equal(removed.row('Checkout errors'), undefined, 'A confirmed deletion leaves the list')
assert.equal(removed.pane(), undefined, 'A confirmed deletion closes its detail pane')
assert.ok(removed.row('Slow search'))
await removed.open()
assert.equal(removed.row('Checkout errors'), undefined, 'A deleted incident stays gone after the panel reopens')
assert.ok(removed.row('Slow search'))
removed.center.cleanup()

const refused = mount()
await refused.open()
refused.select('Checkout errors')
refused.trash().props.onClick()
refused.deletes[0].result.reject(new Error('Synthetic role refusal')); await settle()
assert.ok(refused.row('Checkout errors'), 'A refused deletion keeps the incident listed')
assert.ok(refused.pane(), 'A refused deletion keeps the incident open')
assert.match(text(refused.renderDetail()), /Synthetic role refusal/, 'A refused deletion explains why')
assert.equal(refused.trash().props.disabled, false, 'Delete can be retried after a refusal')
await refused.open()
assert.ok(refused.row('Checkout errors'), 'The host still lists a refused deletion')
refused.center.cleanup()

// The host may confirm A's deletion after the user has moved on to B: B must stay selected and open.
const switched = mount()
await switched.open()
switched.select('Checkout errors')
switched.trash().props.onClick()
switched.select('Slow search')
assert.equal(switched.pane()?.props.incident.id, 'incident-b', 'B opens while A is still being deleted')
switched.deletes[0].result.resolve(); await settle()
assert.deepEqual(switched.deletes.map((entry) => entry.id), ['incident-a'], 'Only A was deleted on the host')
assert.equal(switched.row('Checkout errors'), undefined, 'The confirmed deletion of A leaves the list')
assert.ok(switched.row('Slow search'), 'B stays listed')
assert.equal(switched.pane()?.props.incident.id, 'incident-b', 'B stays selected and its detail stays open')
assert.match(switched.row('Slow search').props.className, /border-ink-3/, 'B stays highlighted in the list')
assert.match(text(switched.renderDetail()), /Slow search/, 'The open detail pane still shows B')
switched.center.cleanup()
console.log('Deleting an incident removes it on the host before it leaves the list')
