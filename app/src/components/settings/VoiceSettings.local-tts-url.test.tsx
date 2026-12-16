import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'

const hooks = harness()
const checks: { url: string | undefined; settle: (voices: string[] | null) => void }[] = []
const discoverLocalTts = (url?: string) => new Promise((resolve, reject) => {
  checks.push({ url, settle: (voices) => voices ? resolve({ found: true, baseUrl: url, voices, message: `Engine at ${url} reachable` }) : reject(new Error(`Nothing listening at ${url}`)) })
})
const { VoiceSettings } = load('src/components/settings/VoiceSettings.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/icons': { Icon: 'icon' }, '../../lib/ipc': { api: { discoverLocalTts } },
  '../ui': { Field: 'ui-field', Input: 'ui-input', Toggle: 'ui-toggle' }, './shared': { AdvancedSection: 'advanced', Section: 'section', SettingsPane: 'pane' },
  './KokoroVoiceCard': { KokoroVoiceCard: 'kokoro-card' },
})
let draft: any = { voice: { enabled: true, ttsEnabled: true, ttsProvider: 'local', sttProvider: 'browser', localTtsBaseUrl: 'http://127.0.0.1:8080', localTtsVoice: '', localTtsEmotion: '', volume: 1, rate: 1, voiceName: '', briefLength: 'short' } }
const ctx: any = { setDraft: (next: any) => { draft = typeof next === 'function' ? next(draft) : next }, commit() {}, voiceNames: [], commitVoice: (voice: any) => { draft = { ...draft, voice } } }
const render = () => { const tree = hooks.render(() => VoiceSettings({ ctx: { ...ctx, draft } })); hooks.flush(); return tree }
const status = () => find(render(), (node) => node.type === 'ui-field' && node.props.label === 'Engine status').props.hint
const voicePicker = () => nodes(render()).find((node) => node.type === 'select' && !node.props['aria-label'])
const endpoint = (url: string) => find(render(), (node) => node.type === 'ui-input' && node.props.placeholder === 'http://127.0.0.1:8080').props.onChange({ target: { value: url } })
const check = () => find(render(), (node) => node.type === 'button' && /Check/.test(text(node))).props.onClick() as Promise<void>
const answer = async (voices: string[] | null, pending: Promise<void>) => { checks.shift()!.settle(voices); await pending; await settle() }

await answer(['alpha', 'beta'], check())
assert.equal(status(), 'reachable')
assert.deepEqual(nodes(voicePicker()).filter((node) => node.type === 'option').map((node) => node.props.value), ['', 'alpha', 'beta'])
endpoint('http://127.0.0.1:9090')
assert.equal(status(), 'unknown', 'A different endpoint is not reported reachable from the old check')
assert.equal(voicePicker(), undefined, 'Voices found at the old endpoint are not offered for the new one')
assert.doesNotMatch(text(render()), /8080 reachable/)
endpoint('http://127.0.0.1:8080')
assert.equal(status(), 'reachable', 'Returning to the checked endpoint shows its result again')

endpoint('http://127.0.0.1:7070')
const pending = check()
assert.equal(checks[0].url, 'http://127.0.0.1:7070')
endpoint('http://127.0.0.1:6060')
await answer(['gamma'], pending)
assert.equal(status(), 'unknown', 'A check that finishes after the endpoint changed does not mark the new one reachable')
assert.equal(voicePicker(), undefined)
endpoint('http://127.0.0.1:7070')
assert.equal(status(), 'reachable', 'The late result is kept for the endpoint it actually checked')
assert.deepEqual(nodes(voicePicker()).filter((node) => node.type === 'option').map((node) => node.props.value), ['', 'gamma'])
endpoint('http://127.0.0.1:6060')
await answer(null, check())
assert.equal(status(), 'unknown')
assert.match(text(render()), /Nothing listening at http:\/\/127\.0\.0\.1:6060/, 'The current endpoint still shows its own failure')
hooks.cleanup()
console.log('Local TTS status and voices stay with the endpoint they checked')
