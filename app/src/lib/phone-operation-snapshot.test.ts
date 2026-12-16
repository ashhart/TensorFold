import assert from 'node:assert/strict'
import { load, settle } from '../components/reading/reading-test-harness'
import type { PhoneSnapshot } from './types'
import type { PhoneView } from './phone'

const idle = (): PhoneSnapshot => ({
  supported: true, adb: { available: false, path: null, version: null }, devices: [], session: null,
  observation: null, busy: false, error: null, mirroring: { available: false, detail: null },
} as unknown as PhoneSnapshot)
const busy = (): PhoneSnapshot => ({ ...idle(), busy: true })

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void
  const promise = new Promise<T>((done, fail) => { resolve = done; reject = fail })
  return { promise, resolve, reject }
}

// Loads a fresh phone module (its state is module-level), subscribes one listener and settles hydration.
async function fixture() {
  const initial = idle()
  let event: ((snapshot: PhoneSnapshot) => void) | null = null
  let disposed = 0
  let subscribe!: (notify: () => void) => () => void
  let getSnapshot!: () => PhoneView
  const api = {
    phoneSnapshot: async () => initial,
    onPhoneEvent: (callback: (snapshot: PhoneSnapshot) => void) => { event = callback; return () => { disposed++ } },
  }
  const react = {
    useSyncExternalStore: (nextSubscribe: typeof subscribe, nextGetSnapshot: typeof getSnapshot) => {
      subscribe = nextSubscribe
      getSnapshot = nextGetSnapshot
      return nextGetSnapshot()
    },
  }
  const phone = load('src/lib/phone.ts', {
    react, './ipc': { api },
    '../components/phone/phone-format': { phoneError: (error: any) => String(error?.message ?? error) },
  })
  phone.usePhone()
  const unsubscribe = subscribe(() => {})
  await settle()
  assert.equal(getSnapshot().snapshot, initial, 'the initial hydration is applied')
  return {
    run: phone.runPhoneOperation as (task: () => Promise<PhoneSnapshot | null>) => Promise<PhoneSnapshot | null>,
    emit: (snapshot: PhoneSnapshot) => { assert.ok(event, 'the module subscribed to phone events'); event(snapshot) },
    view: () => getSnapshot(),
    initial,
    close: () => { unsubscribe(); assert.equal(disposed, 1, 'the event disposer runs exactly once') },
  }
}

{
  const phone = await fixture()
  const task = deferred<PhoneSnapshot | null>()
  const operation = phone.run(() => task.promise)
  assert.equal(phone.view().pending, true)
  phone.emit(busy())
  const returned = busy()
  const finalIdle = idle()
  phone.emit(finalIdle)
  task.resolve(returned)
  assert.equal(await operation, returned, 'the operation still returns its own result')
  const view = phone.view()
  assert.equal(view.snapshot?.busy, false, 'a returned busy snapshot cannot replace the final idle event')
  assert.equal(view.pending, false)
  assert.equal(view.error, null)
  assert.equal(view.snapshot, finalIdle, 'the newest service event stays current')
  phone.close()
  console.log('  ok phone_operation_reply_cannot_restore_busy_after_idle_event')
}

{
  const phone = await fixture()
  const returned = idle()
  assert.equal(await phone.run(async () => returned), returned)
  assert.equal(phone.view().snapshot, returned, 'without an intervening event the returned snapshot is applied')
  assert.equal(phone.view().pending, false)
  phone.close()
  console.log('  ok a returned snapshot applies when no event arrived')
}

{
  const phone = await fixture()
  assert.equal(await phone.run(async () => null), null)
  assert.equal(phone.view().snapshot, phone.initial, 'a null result keeps the existing snapshot')
  assert.equal(phone.view().pending, false)
  phone.close()
  console.log('  ok a null result preserves the snapshot')
}

{
  const phone = await fixture()
  const task = deferred<PhoneSnapshot | null>()
  const operation = phone.run(() => task.promise)
  task.reject(new Error('Fixture operation failed'))
  await assert.rejects(operation, /Fixture operation failed/)
  assert.equal(phone.view().error, 'Fixture operation failed')
  assert.equal(phone.view().pending, false, 'a rejection clears pending')
  assert.equal(phone.view().snapshot, phone.initial)
  phone.close()
  console.log('  ok a rejected operation stays observable and clears pending')
}

console.log('phone operation snapshot tests passed')
