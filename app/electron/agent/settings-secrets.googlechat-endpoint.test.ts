import assert from 'node:assert/strict'
import { mergeSettingsSecrets, redactSettings, SECRET_MASK } from './settings-secrets'
import type { Settings } from './types'

function settings(baseUrl?: string): Settings {
  return {
    providers: [], email: { sources: [] }, slack: { sources: [] }, discord: { sources: [] },
    mattermost: { sources: [] }, matrix: { sources: [] },
    googlechat: { sources: [{ id: 'gc', label: 'Chat', ...(baseUrl === undefined ? {} : { baseUrl }), webhookUrl: '', accessToken: 'fixture-chat-token', enabled: true }] },
    botControl: { telegram: { botToken: '' }, whatsapp: { accessToken: '', verifyToken: '', appSecret: '' } },
    voice: {}, remoteControl: {}, remoteClient: {}, remoteOrchestrators: [],
  } as unknown as Settings
}
const token = (s: Settings) => s.googlechat.sources[0].accessToken

const current = settings()
const masked = redactSettings(current)
assert.equal(token(masked), SECRET_MASK)
assert.equal(token(mergeSettingsSecrets(masked, current)), 'fixture-chat-token', 'an unchanged source keeps its token')

const moved = redactSettings(current)
moved.googlechat.sources[0].baseUrl = 'https://changed.example.com'
assert.equal(token(mergeSettingsSecrets(moved, current)), '', 'a kept token is not sent to a changed API host')

const trailing = settings('https://chat.example.com')
const sameHost = redactSettings(trailing)
sameHost.googlechat.sources[0].baseUrl = 'https://chat.example.com/'
assert.equal(token(mergeSettingsSecrets(sameHost, trailing)), 'fixture-chat-token', 'a trailing slash is the same API host')

const typed = redactSettings(current)
typed.googlechat.sources[0].baseUrl = 'https://changed.example.com'
typed.googlechat.sources[0].accessToken = 'fixture-new-token'
assert.equal(token(mergeSettingsSecrets(typed, current)), 'fixture-new-token', 'a newly entered token is saved with the new host')

const added = redactSettings(current)
added.googlechat.sources[0].id = 'unknown-source'
assert.equal(token(mergeSettingsSecrets(added, current)), '', 'a new source cannot borrow another source token')
console.log('settings-secrets Google Chat endpoint binding tests passed')
