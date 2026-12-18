import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const changes: [string, string][] = []
const state = { setThreadEngine: async (id: string, engine: string) => { changes.push([id, engine]) } }
const mount = async (thread: Record<string, unknown>) => {
  const hooks = harness()
  const { EngineSection } = load('src/components/thread-panel/EngineSection.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
    '../OriginalDiagnostic': { OriginalDiagnostic: 'diagnostic' },
    '../../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string) => source },
    '../../lib/store': { useStore: (selector: (value: typeof state) => unknown) => selector(state) },
    '../../lib/ipc': { api: { ompStatus: async () => ({ available: true, version: '1.0.0' }) } },
  })
  const render = () => { const tree = hooks.render(() => EngineSection({ thread })); hooks.flush(); return tree }
  render()
  await settle()
  const omp = find(render(), (node) => node.type === 'button' && text(node).startsWith('OMP agent'))
  assert.ok(omp, 'the engine selector shows the OMP agent option')
  return { omp, cleanup: () => hooks.cleanup() }
}
const bot = {
  presetId: 'preset-one', name: 'Reviewer', role: 'review', instructions: 'Review the change.', providerId: 'provider-one',
  providerAccountId: null, model: 'model-one', approvalScope: 'readonly', executionTarget: 'workspace', capturedAt: 1,
}

const botChat = await mount({ id: 'bot-chat', kind: 'chat', engine: 'native', bot })
assert.equal(botChat.omp.props.disabled, true, 'A bot chat, which the host keeps on the native loop, cannot pick the OMP agent')
botChat.cleanup()

const task = await mount({ id: 'task-one', kind: 'task', engine: 'native' })
assert.equal(task.omp.props.disabled, false, 'an ordinary thread can still switch to the installed OMP agent')
task.omp.props.onClick()
await settle()
assert.deepEqual(changes, [['task-one', 'omp']])
task.cleanup()
console.log('The OMP agent option stays available for ordinary threads and is disabled for bot chats')
