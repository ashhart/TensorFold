import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { defaultSettings } from '../store.ts'
import { assertLocalProviderDiscoveryUrl } from './security.ts'
import { assertChangedLocalTtsBaseUrl } from './settings-save.ts'

const current = defaultSettings()
current.voice = { ...current.voice, localTtsBaseUrl: 'http://stale.invalid:8080' }
const withUrl = (localTtsBaseUrl: string) => ({ ...current, voice: { ...current.voice, localTtsBaseUrl } })

// An unchanged or cleared URL is not re-checked, so a stale row never blocks unrelated saves.
const checked: string[] = []
const record = async (raw: string) => { checked.push(raw) }
await assertChangedLocalTtsBaseUrl({ ...current, theme: 'dark' }, current, record)
await assertChangedLocalTtsBaseUrl(withUrl(''), current, record)
assert.deepEqual(checked, [])
await assertChangedLocalTtsBaseUrl(withUrl(' http://127.0.0.1:8880 '), current, record)
assert.deepEqual(checked, ['http://127.0.0.1:8880'], 'a changed URL is checked once, trimmed')

// The save uses the discovery rule: loopback and LAN only, http or https, no credentials.
await assertChangedLocalTtsBaseUrl(withUrl('http://127.0.0.1:8880'), current, assertLocalProviderDiscoveryUrl)
await assertChangedLocalTtsBaseUrl(withUrl('http://10.0.0.5:8880'), current, assertLocalProviderDiscoveryUrl)
await assert.rejects(assertChangedLocalTtsBaseUrl(withUrl('http://8.8.8.8:8880'), current, assertLocalProviderDiscoveryUrl), /Voice local TTS URL: .*non-private/)
await assert.rejects(assertChangedLocalTtsBaseUrl(withUrl('file:///etc/passwd'), current, assertLocalProviderDiscoveryUrl), /Voice local TTS URL: .*http or https/)
await assert.rejects(assertChangedLocalTtsBaseUrl(withUrl('http://user:pw@127.0.0.1:8880'), current, assertLocalProviderDiscoveryUrl), /Voice local TTS URL: .*credentials/)

// settings:save runs the check before the merged settings reach the store; the fetch-time guard stays.
const coreIpc = readFileSync(path.join(__dirname, '..', 'main', 'host', 'core-ipc.ts'), 'utf8')
const save = coreIpc.slice(coreIpc.indexOf("handle('settings:save'"), coreIpc.indexOf('stampSettingsSecretRotations(next, current)'))
assert.match(save, /await assertChangedLocalTtsBaseUrl\(merged, current, assertLocalProviderDiscoveryUrl\)/)
const voiceRuntime = readFileSync(path.join(__dirname, '..', 'main', 'host', 'voice-runtime.ts'), 'utf8')
assert.match(voiceRuntime, /createLocalProviderFetch/, 'synthesis still fetches through the pinned local-provider guard')

console.log('settings voice URL save validation tests passed')
