import assert from 'node:assert/strict'
import { assertThreadMessageEditable, prepareThreadMessageEdit } from '../../electron/agent/message-edit'
import type { Thread } from '../lib/types'
import { find, harness, jsx, load, settle, text } from './reading/reading-test-harness'

const providers = [{ id: 'api', transport: 'chat-completions' }, { id: 'cli', transport: 'claude-cli' }]
const state = { threads: [] as Thread[], settings: { activeProviderId: 'api', providers } }
let prepared = 0
const hostProvider = (thread: Thread) => providers.find((provider) => provider.id === (thread.providerId ?? state.settings.activeProviderId)) as any
const chat = (patch: Partial<Thread> = {}): Thread => ({
  id: 'chat-one', title: 'Chat', kind: 'chat', cwd: '', providerId: 'api', model: 'model-one', status: 'idle', createdAt: 1, updatedAt: 1,
  apiMessages: [{ role: 'user', content: 'First question' }, { role: 'assistant', content: 'First answer' }],
  timeline: [{ id: 'user-one', kind: 'user', text: 'First question' }, { id: 'assistant-one', kind: 'assistant', text: 'First answer' }], ...patch,
} as Thread)
const mount = async (thread: Thread) => {
  const hooks = harness()
  prepared = 0
  const { SentUserMessage } = load('src/components/SentUserMessage.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../lib/icons': { Icon: 'icon' }, './timeline': { UserBubble: 'user-bubble' },
    './composer/MessageQuotes': { MessageQuoteAction: 'quote-action', SentMessageQuotes: 'sent-quotes' },
    '../lib/store': { useStore: Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state }) },
    '../lib/ipc': { api: { prepareMessageEdit: async ({ itemId }: { itemId: string }) => {
      prepared++
      assertThreadMessageEditable(thread, hostProvider(thread))
      return prepareThreadMessageEdit(thread, itemId)
    } } },
  })
  const render = () => hooks.render(() => SentUserMessage({ thread, item: thread.timeline[0], busy: false }))
  const edit = find(render(), (node) => node.type === 'button' && node.props['aria-label'] === 'Edit user message')
  assert.ok(edit, 'the sent message offers Edit')
  edit.props.onClick()
  await settle()
  const tree = render()
  return { title: edit.props.title, alert: text(find(tree, (node) => node.props?.role === 'alert')), editing: !!find(tree, (node) => node.type === 'textarea') }
}

const refused: [string, Thread, string][] = [
  ['an SSH workspace chat', chat({ workspace: { kind: 'ssh', hostId: 'host-one', path: '/srv/project' } as Thread['workspace'] }), 'Edit this conversation on its owning host.'],
  ['an OMP engine chat', chat({ engine: 'omp' }), 'This provider owns a separate session history.'],
  ['a CLI provider chat', chat({ providerId: 'cli' }), 'This provider owns a separate session history.'],
  ['a chat with an imported session', chat({ codexResumeCursor: { threadId: 'session-one' } }), 'This provider owns a separate session history.'],
]
for (const [name, thread, reason] of refused) {
  assert.throws(() => assertThreadMessageEditable(thread, hostProvider(thread)), (error: Error) => error.message.startsWith(reason), `the host refuses edits in ${name}`)
  const result = await mount(thread)
  assert.equal(prepared, 0, `Edit in ${name} does not ask the host for an edit it always refuses`)
  assert.ok(result.title.startsWith(reason), `Edit in ${name} explains why before it is clicked`)
  assert.ok(result.alert.startsWith(reason), `Edit in ${name} shows the host's reason`)
  assert.equal(result.editing, false)
}

const local = await mount(chat({ providerId: null }))
assert.equal(prepared, 1, 'an ordinary chat on an API model still prepares the edit')
assert.equal(local.alert, '')
assert.equal(local.editing, true, 'an ordinary chat opens the editor')
console.log('Edit is refused up front where the host always refuses it, and still opens for ordinary API chats')
