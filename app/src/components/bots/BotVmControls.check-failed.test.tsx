import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const card = async (botVmStatus: () => Promise<unknown>) => {
  const hooks = harness()
  const { BotVmControls } = load('src/components/bots/BotVmControls.tsx', {
    react: { ...hooks.hooks, useSyncExternalStore: (_subscribe: unknown, read: () => unknown) => read() }, 'react/jsx-runtime': jsx,
    '../../lib/ipc': { api: { platform: 'darwin', botVmStatus, botVmSetupStatus: () => new Promise(() => {}) } }, '../ui': { Button: 'button' },
  })
  const render = () => hooks.render(() => BotVmControls({ botId: 'bot-1', archived: false, paused: false }))
  render()
  hooks.flush()
  await settle()
  const tree = render()
  const status = find(tree, (node) => node.type === 'p' && node.props.role === 'status')
  const alert = find(tree, (node) => node.type === 'p' && node.props.role === 'alert')
  assert.ok(status, 'the VM status line renders')
  return { status: text(status), alert: alert ? text(alert) : null }
}
const failed = await card(async () => { throw new Error('Choose a saved bot.') })
assert.equal(failed.alert, 'Choose a saved bot.', 'the failed status check is reported')
assert.equal(failed.status, '', 'A failed VM status check no longer claims the card is still checking the VM')
assert.deepEqual(await card(() => new Promise(() => {})), { status: 'Checking this VM…', alert: null }, 'a pending check still says it is checking')
assert.deepEqual(await card(async () => ({ state: 'stopped', detail: 'The VM is stopped.' })), { status: 'The VM is stopped.', alert: null }, 'a loaded status shows its detail')
console.log('PASS the bot VM card stops saying it is checking once the status check has failed')
