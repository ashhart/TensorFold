import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const missing = { state: 'missing', installed: false, downloadedBytes: 0, totalBytes: 0, message: 'Download Kokoro once to read replies offline.', voices: [], modelRevision: 'r1' }
const card = async (getKokoroStatus: () => Promise<unknown>) => {
  const hooks = harness()
  const { KokoroVoiceCard } = load('src/components/settings/KokoroVoiceCard.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api: { getKokoroStatus } }, '../../lib/icons': { Icon: 'icon' },
    '../../lib/voice': { speakText: () => false, stopSpeaking() {} }, '../ui': { Field: 'field' },
  })
  const render = () => hooks.render(() => KokoroVoiceCard({ settings: { enabled: true, ttsEnabled: true }, onChange() {} }))
  render()
  hooks.flush()
  await settle()
  const tree = render()
  const status = find(tree, (node) => node.type === 'div' && node.props.role === 'status')
  const alert = find(tree, (node) => node.type === 'p' && node.props.role === 'alert')
  assert.ok(status, 'the status line renders')
  return { status: text(status), alert: alert ? text(alert) : null }
}
const failed = await card(async () => { throw new Error('ipc closed') })
assert.equal(failed.alert, 'Could not check Kokoro. Reopen Voice settings to retry.')
assert.equal(failed.status, '', 'A failed Kokoro check no longer claims it is still checking')
assert.deepEqual(await card(async () => missing), { status: 'Download Kokoro once to read replies offline.', alert: null }, 'a successful check shows the host status')
assert.deepEqual(await card(() => new Promise(() => {})), { status: 'Checking Kokoro...', alert: null }, 'a pending check still says it is checking')
console.log('PASS the Kokoro card stops saying it is checking once the status check has failed')
