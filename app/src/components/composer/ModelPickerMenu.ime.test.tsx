import assert from 'node:assert/strict'
import clsx from 'clsx'
import * as providerAccounts from '../../lib/provider-accounts'
import * as turnStats from '../../lib/turn-stats-line'
import * as modelPicker from '../../lib/model-picker'
import * as favorites from '../../lib/favorite-models'
import * as format from '../../lib/engine-format'
import * as memoryFit from '../../lib/memory-fit'
import { isExternalProvider } from '../../../shared/provider-trust'
import { find, harness, jsx, load } from '../reading/reading-test-harness'

const local = { id: 'tensorfold', name: 'TensorFold', kind: 'local', source: 'tensorfold', models: ['small'], baseUrl: '' }
const cloud = { id: 'cloud-fixture', name: '社内モデル', kind: 'cloud', models: ['default'], baseUrl: 'https://models.example.test/v1' }
const engine = { status: { available: true, state: 'ready', model: 'small', contextTokens: 8192 }, installed: [{ repo: 'small', title: 'Small local', fitsMemory: true }], suggestions: [] }
const originalFrame = Object.getOwnPropertyDescriptor(globalThis, 'requestAnimationFrame')
Object.defineProperty(globalThis, 'requestAnimationFrame', { configurable: true, value: () => 1 })

try {
  const hooks = harness()
  const { MemoryFitBadge } = load('src/components/models/MemoryFitBadge.tsx', {
    'react/jsx-runtime': jsx, clsx, '../../lib/engine-format': format, '../../lib/memory-fit': memoryFit,
  })
  const { ModelPickerMenu } = load('src/components/composer/ModelPickerMenu.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx, '../../lib/icons': { Icon: 'icon' }, '../../../shared/provider-trust': { isExternalProvider },
    '../../lib/ipc': { api: { platform: 'darwin' } }, '../ui': { Menu: 'menu-fixture' }, '../../lib/provider-accounts': providerAccounts,
    '../../lib/provider-usage': { modelUsageLabel: () => null }, '../../lib/provider-model-metadata': { effortDisplayLabel: () => '', providerEffortOptions: () => [], providerIconName: () => 'cpu' },
    './UsagePill': { UsagePill: 'usage-pill' }, './RateLimitBar': { RateLimitBar: 'rate-limit-bar' }, '../models/EngineStatus': { EngineDot: 'engine-dot' }, '../models/MemoryFitBadge': { MemoryFitBadge },
    '../../lib/store': { useStore: (selector: any) => selector({ setView() {} }) }, '../../lib/learning': { useLearning: () => ({ snapshot: null }), learningBusy: () => false },
    '../../lib/engine': { useEngine: () => ({ snapshot: engine }) }, '../../lib/turn-stats-line': turnStats, '../../lib/model-picker': modelPicker,
    '../../lib/favorite-models': { ...favorites, useFavoriteModels: () => ({ favorites: [], ready: true, error: null, isFavorite: () => false, toggle() {} }) },
    '../bots/BotComposerSettings': { useBotComposerSettings: () => undefined },
  })
  const picked: string[] = []
  let closes = 0
  const props = {
    provider: local, model: 'small', providerAccountId: null, localOnly: false, policyProject: null, pickerProviders: [local, cloud], recentModels: [],
    usageSnapshot: null, usageSummary: null, rateLimitStatus: null, onPickModel: (provider: any, model: string) => { picked.push(`${provider.id}/${model}`) },
  }
  const render = () => hooks.render(() => {
    const menu = ModelPickerMenu(props)
    assert.equal(typeof menu.props.children, 'function', 'The picker body is rendered by its menu')
    const body = menu.props.children(() => { closes++ })
    return body.type(body.props)
  })
  const search = { focus() {} }
  const searchField = () => {
    const input = find(render(), (node) => node.type === 'input' && node.props['aria-label'] === 'Search models')
    assert.ok(input, 'The model search field is rendered')
    assert.ok(input.ref, 'The model search field has its ref')
    input.ref.current = search
    return input
  }
  const key = (name: string, ime: { isComposing?: boolean; keyCode?: number } = {}) => {
    searchField()
    const dialog = find(render(), (node) => node.props?.role === 'dialog')
    assert.ok(dialog, 'The picker body is a labelled dialog')
    const handled = { prevented: false, stopped: false }
    const keyCode = ime.keyCode ?? 0
    dialog.props.onKeyDown({ key: name, keyCode, target: search, nativeEvent: { isComposing: ime.isComposing ?? false, keyCode },
      preventDefault() { handled.prevented = true }, stopPropagation() { handled.stopped = true } })
    return handled
  }
  const settle = async () => { for (let i = 0; i < 8; i++) await Promise.resolve() }

  searchField().props.onChange({ target: { value: '社内' } })
  assert.equal(searchField().props.value, '社内')
  assert.deepEqual(key('Enter', { isComposing: true, keyCode: 229 }), { prevented: false, stopped: false }, 'A composing Enter is left to the input method')
  assert.deepEqual(key('Enter', { keyCode: 229 }), { prevented: false, stopped: false }, 'The WebKit Enter that commits an IME candidate is left to the input method')
  await settle()
  assert.deepEqual(picked, [], 'Committing an IME candidate does not switch to the first matching model')
  assert.equal(closes, 0, 'Committing an IME candidate does not close the picker')
  assert.deepEqual(key('Escape', { keyCode: 229 }), { prevented: false, stopped: false }, 'An Escape that cancels an IME candidate is left to the input method')
  assert.equal(closes, 0, 'Cancelling an IME candidate does not close the picker')
  assert.equal(searchField().props.value, '社内', 'The composed search is kept')

  assert.deepEqual(key('Enter'), { prevented: true, stopped: false }, 'Ordinary Enter is still handled')
  await settle()
  assert.deepEqual(picked, ['cloud-fixture/default'], 'Ordinary Enter still picks the first matching model')
  assert.equal(closes, 1, 'Picking a model closes the picker')
  assert.deepEqual(key('Escape'), { prevented: true, stopped: true }, 'Ordinary Escape is still handled')
  assert.equal(closes, 2, 'Ordinary Escape still closes the picker')
  hooks.cleanup()
} finally {
  if (originalFrame) Object.defineProperty(globalThis, 'requestAnimationFrame', originalFrame)
  else delete (globalThis as any).requestAnimationFrame
}
console.log('The model picker leaves IME-settling Enter and Escape to the input method and still handles ordinary keys.')
