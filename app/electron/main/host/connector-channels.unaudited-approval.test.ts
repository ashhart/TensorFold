import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import * as approvals from '../../agent/channel-approvals'

const code = ts.transpileModule(readFileSync(new URL('./connector-channels.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const store: any = { settings: { slack: { sources: [{ id: 'slack-1', kind: 'api_token' }] }, discord: { sources: [{ id: 'discord-1' }] }, botControl: { telegram: { botToken: 'fixture-bot-token' } } } }
let auditFails = true
const modules: Record<string, unknown> = {
  '../../agent/channel-approvals': approvals, '../state': { store },
  './audit': { auditEvent: async () => { if (auditFails) throw new Error('synthetic audit write failure') } },
  '../../agent/slack-live': { postSlackMessage: async () => ({ ts: '1.0' }) }, '../../agent/discord-connector': { postDiscordMessage: async () => ({ id: 'd1' }) },
  './bot-polling-runtime': { createTelegramApiFetch: () => async () => ({ ok: true }), TELEGRAM_API_ORIGIN: 'https://telegram.example.invalid' },
  '../../agent/pinned-fetch': { discardResponseBody: async () => {} }, '../../agent/security': { auditPreview: (value: string) => value },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? {}, loaded, loaded.exports)
const channels = loaded.exports.createConnectorChannels({ spine: { rememberConnectorEvents: async () => {} } })
const request = { title: 'Run a synthetic command', summary: 'synthetic' }
const addresses: Record<string, any> = {
  slack: { platform: 'slack', account: 'slack-1', conversation: 'C1', message: null, raw: 'slack:slack-1:C1' },
  discord: { platform: 'discord', account: 'discord-1', conversation: 'D1', message: null, raw: 'discord:discord-1:D1' },
  telegram: { platform: 'telegram', account: null, conversation: '42', message: null, raw: 'telegram:42' },
}
for (const [platform, addr] of Object.entries(addresses)) {
  const adapter = channels.channelAdapters.find((candidate: any) => candidate.platform === platform)
  auditFails = true
  await assert.rejects(() => adapter.requestApproval(addr, request), /synthetic audit write failure/, `${platform}: an unaudited prompt still falls back`)
  assert.equal(channels.resolveChannelApprovalByThread(addr.raw, 'approve'), false, `${platform}: a later in-channel approve finds no orphaned prompt`)
  auditFails = false
  const parked = adapter.requestApproval(addr, request)
  await new Promise((resolve) => setTimeout(resolve, 0))
  assert.equal(channels.resolveChannelApprovalByThread(addr.raw, 'approve'), true, `${platform}: an audited prompt still waits for its answer`)
  assert.equal(await parked, 'approve')
}
console.log('PASS connector channels: an approval prompt whose audit fails is withdrawn before the in-app gate takes over')
