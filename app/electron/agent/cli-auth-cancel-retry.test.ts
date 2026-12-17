import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { load } from '../../src/components/reading/reading-test-harness'

type FakeChild = EventEmitter & { stdout: EventEmitter; stderr: EventEmitter }
const provider = { id: 'login-fixture', transport: 'codex-cli' } as any

function fixture() {
  const loginChildren: FakeChild[] = []
  const terminated: FakeChild[] = []
  const spawn = (_bin: string, args: string[]) => {
    const child: FakeChild = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
    if (args[0] === 'status') queueMicrotask(() => child.emit('close', 1))
    else loginChildren.push(child)
    return child
  }
  const runtime = load('electron/agent/cli-auth-runtime.ts', {
    'node:child_process': { spawn },
    './cli-auth': {
      cliAuthCommands: () => ({ loginArgs: ['login'], statusArgs: ['status'] }),
      parseAuthStatus: () => ({ loggedIn: false, message: 'Fixture is signed out' }),
    },
    './cli-path': { resolveCliBinary: () => 'fixture-cli' },
    './child-process-lifecycle': { detachedProcessGroup: () => false, terminateChildProcess: (child: FakeChild) => { terminated.push(child) } },
  })
  const killed = () => terminated.map((child) => loginChildren.indexOf(child))
  return { startCliLogin: runtime.startCliLogin, cancelCliLogin: runtime.cancelCliLogin, loginChildren, killed }
}

{
  const { startCliLogin, cancelCliLogin, loginChildren, killed } = fixture()
  const first = startCliLogin(provider)
  let second: Promise<unknown> | undefined
  try {
    const childA = loginChildren[0]
    assert.equal(cancelCliLogin(provider.id), true)
    assert.deepEqual(killed(), [0])
    second = startCliLogin(provider)
    const childB = loginChildren[1]
    childA.emit('close', 1)
    await first
    assert.equal(cancelCliLogin(provider.id), true, 'a cancelled login that closes late must not orphan its replacement')
    assert.deepEqual(killed(), [0, 1])
    childB.emit('close', 1)
    await second
    assert.equal(cancelCliLogin(provider.id), false, 'a finished replacement releases its slot')
    assert.deepEqual(killed(), [0, 1])
  } finally {
    for (const child of loginChildren) child.emit('close', 1)
    await Promise.allSettled([first, second])
  }
}

{
  const { startCliLogin, cancelCliLogin, loginChildren, killed } = fixture()
  const first = startCliLogin(provider)
  let second: Promise<unknown> | undefined
  try {
    loginChildren[0].emit('close', 1)
    assert.equal((await first).ok, false)
    assert.equal(cancelCliLogin(provider.id), false)
    second = startCliLogin(provider)
    assert.equal(cancelCliLogin(provider.id), true)
    assert.deepEqual(killed(), [1])
    loginChildren[1].emit('close', 1)
    await second
    assert.equal(cancelCliLogin(provider.id), false)
  } finally {
    for (const child of loginChildren) child.emit('close', 1)
    await Promise.allSettled([first, second])
  }
}

console.log('CLI login cancellation keeps a retry cancellable after the cancelled login closes')
