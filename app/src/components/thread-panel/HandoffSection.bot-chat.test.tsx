import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const handoffs: [string, string][] = []
const state = {
  settings: { providers: [{ id: 'provider-one', name: 'Provider one' }, { id: 'provider-two', name: 'Provider two' }] },
  handoffThread: async (threadId: string, providerId: string) => { handoffs.push([threadId, providerId]); return { ok: true } },
}
const mount = (thread: Record<string, unknown>) => {
  const hooks = harness()
  const { HandoffSection } = load('src/components/thread-panel/HandoffSection.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx,
    '../OriginalDiagnostic': { OriginalDiagnostic: 'diagnostic' },
    '../../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string) => source },
    '../../lib/store': { useStore: (selector: (value: typeof state) => unknown) => selector(state) },
    './primitives': { PanelSection: 'panel-section' },
  })
  return () => hooks.render(() => HandoffSection({ thread, busy: false }))
}
const bot = {
  presetId: 'preset-one', name: 'Reviewer', role: 'review', instructions: 'Review the change.', providerId: 'provider-one',
  providerAccountId: null, model: 'model-one', approvalScope: 'readonly', executionTarget: 'workspace', capturedAt: 1,
}

const botChat = mount({ id: 'bot-chat', kind: 'chat', providerId: 'provider-one', bot })
assert.equal(botChat(), null, 'A bot chat, which the host never hands off, does not offer Hand off')

const render = mount({ id: 'plain-chat', kind: 'chat', providerId: 'provider-one' })
find(render(), (node) => node.type === 'select').props.onChange({ target: { value: 'provider-two' } })
const button = find(render(), (node) => node.type === 'button' && text(node) === 'Hand off')
assert.equal(button.props.disabled, false, 'an ordinary chat still offers Hand off to another engine')
await button.props.onClick()
await settle()
assert.deepEqual(handoffs, [['plain-chat', 'provider-two']])
console.log('Hand off is offered for ordinary threads and hidden for bot chats the host refuses to hand off')
