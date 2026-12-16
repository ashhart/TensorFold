import assert from 'node:assert/strict'
import * as composerKeyboard from '../lib/composer-keyboard'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

const frame = Object.getOwnPropertyDescriptor(globalThis, 'requestAnimationFrame')
Object.defineProperty(globalThis, 'requestAnimationFrame', { configurable: true, writable: true, value: () => 1 })
try {
  const hooks = harness(), calls: unknown[][] = []
  let prevented = 0
  const { Terminal } = load('src/components/Terminal.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../lib/icons': { Icon: 'icon' }, '../lib/format': { shortPath: (value: string) => value },
    '../lib/composer-keyboard': composerKeyboard,
    '../lib/ipc': { api: { exec: async (...args: unknown[]) => { calls.push(args); return { output: 'fixture output', code: 0 } } } },
  })
  const render = () => { const tree = hooks.render(() => Terminal({ cwd: '/workspace', workspace: null, onClose() {} })); hooks.flush(); return tree }
  const input = () => find(render(), (node) => node.type === 'input')
  const key = async (key: string, keyCode: number, isComposing: boolean) => {
    input().props.onKeyDown({ key, keyCode, nativeEvent: { isComposing, keyCode }, preventDefault() { prevented++ } })
    await settle()
    render()
  }
  render()
  input().props.onChange({ target: { value: 'pwd' } })
  await key('Enter', 13, true)
  await key('Enter', 229, false)
  assert.deepEqual(calls, [], 'IME candidate confirmation never executes the terminal command')
  assert.equal(input().props.value, 'pwd')
  assert.equal(prevented, 0, 'Composition keys keep their default IME behavior')
  await key('Enter', 13, false)
  assert.deepEqual(calls, [['/workspace', 'pwd', null]])
  assert.equal(prevented, 1)
  assert.equal(input().props.value, '')
  await key('ArrowUp', 38, true)
  await key('ArrowDown', 229, false)
  assert.equal(input().props.value, '', 'Composition arrows navigate candidates, not command history')
  assert.equal(prevented, 1)
  await key('ArrowUp', 38, false)
  assert.equal(input().props.value, 'pwd')
  assert.equal(prevented, 2)
  hooks.cleanup()
  console.log('Terminal composition keys neither execute nor replace input; ordinary Enter and history are unchanged')
} finally {
  if (frame) Object.defineProperty(globalThis, 'requestAnimationFrame', frame)
  else delete (globalThis as any).requestAnimationFrame
}
