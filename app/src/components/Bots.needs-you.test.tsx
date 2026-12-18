import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, text } from './reading/reading-test-harness'

const bot = { id: 'bot-1', name: 'Inbox helper', role: 'Sort the inbox', providerId: 'local-provider', model: 'local-model', executionTarget: 'workspace', approvalScope: 'review' }
const settings = { uiPreferences: { locale: 'en' }, agentPresets: [bot], providers: [{ id: 'local-provider', kind: 'local', source: 'tensorfold', models: ['local-model'] }] }
const thread = (id: string, updatedAt: number) => ({ id, title: `Chat ${id}`, updatedAt, status: 'idle', bot: { presetId: 'bot-1' } })
const state: any = { settings, threads: [thread('newer', 20), thread('older', 10)], status: {} }
const useStore = Object.assign((selector: (input: any) => unknown) => selector(state), { getState: () => state })
const hooks = harness()
const { Bots } = load('src/components/Bots.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '), '../lib/store': { useStore },
  '../../shared/bot-policy': { botProviderSupported: () => true, captureBotConfig() {} }, '../../shared/provider-trust': { isExternalProvider: () => false },
  '../lib/ipc': { api: { platform: 'linux' } }, '../lib/bot-labels': { botVmSupported: () => false, localExecutionSource: () => 'This computer' },
  '../lib/icons': { Icon: 'icon' }, '../lib/provider-accounts': { modelDisplayName: (_provider: unknown, model: string) => model, providerModelGroups: () => [] },
  '../lib/bot-chats': { mostRecentCompatibleBotChat: () => null }, './ui': { Button: 'button', Input: 'input' },
  './bots/BotVmControls': { BotVmControls: 'vm-controls' }, './bots/BotRecipes': { BotRecipes: 'recipes' }, './bots/BotToolScopeEditor': { BotToolScopeEditor: 'tool-scope' },
  './bots/BotRoutineSetup': { BotRoutineSetup: 'routine' }, './bots/BotReasoningEffort': { BotReasoningEffort: 'effort', effortForBotModel: () => undefined },
  '../../shared/bot-tool-policy': { inspectBotToolScope: () => ({ names: [], error: null }) },
})
const badge = (status: Record<string, string>) => {
  state.status = status
  const card = find(hooks.render(() => Bots()), (node) => node.type === 'article')
  assert.ok(card, 'bot card is rendered')
  const node = nodes(card).find((entry) => entry.type === 'span' && String(entry.props.className).includes('rounded-full'))
  assert.ok(node, 'bot status badge is rendered')
  return { label: text(node), accent: String(node.props.className).includes('text-accent') }
}
assert.deepEqual(badge({ newer: 'streaming', older: 'awaiting' }), { label: 'Needs you', accent: true }, 'An older chat awaiting approval is not hidden behind a newer working chat')
assert.deepEqual(badge({ newer: 'awaiting', older: 'streaming' }), { label: 'Needs you', accent: true })
assert.deepEqual(badge({ newer: 'streaming', older: 'tool' }), { label: 'Working', accent: false })
assert.deepEqual(badge({}), { label: 'Ready', accent: false })
console.log('PASS a bot card says Needs you when any of its chats awaits approval')
