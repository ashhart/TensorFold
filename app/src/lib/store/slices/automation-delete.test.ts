import assert from 'node:assert/strict'
const globals = globalThis as Record<string, unknown>
globals.localStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} }
globals.matchMedia = () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} })
globals.addEventListener = () => {}
globals.removeEventListener = () => {}
globals.window = globals
await (await import('../../browser-demo-bootstrap')).prepareBrowserDemo()
const { api } = await import('../../ipc')
const { useStore } = await import('../index')
const row = { id: 'delete-fixture', name: 'Still enabled', enabled: true } as any
const other = { id: 'keep-fixture', name: 'Unrelated', enabled: false } as any
const later = { id: 'later-fixture', name: 'Arrived during delete', enabled: true } as any
const originalDelete = api.deleteAutomation
try {
  useStore.setState({ automations: [row, other] })
  api.deleteAutomation = async () => { throw new Error('Synthetic delete refusal') }
  await assert.rejects(() => useStore.getState().deleteAutomation(row.id), /Synthetic delete refusal/)
  assert.deepEqual(useStore.getState().automations, [row, other], 'A refused delete keeps the still-live automation visible')

  let release!: () => void
  const pending = new Promise<void>(resolve => { release = resolve })
  api.deleteAutomation = async () => { await pending }
  const deleting = useStore.getState().deleteAutomation(row.id)
  assert.deepEqual(useStore.getState().automations, [row, other], 'The row stays until the host acknowledges the delete')
  useStore.setState({ automations: [later, ...useStore.getState().automations] })
  release()
  await deleting
  assert.deepEqual(useStore.getState().automations, [later, other], 'An acknowledged delete removes only its row from the latest list')
} finally { api.deleteAutomation = originalDelete }
console.log('Automation deletion removes a row only after the host acknowledges it and keeps it after a refusal.')
