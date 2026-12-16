import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { OmpRpcClient } from './omp-rpc'

const script = `
process.stdout.write(JSON.stringify({ type: 'ready', protocolVersion: 1 }) + '\\n')
let prompts = 0
process.stdin.setEncoding('utf8')
process.stdin.on('data', (chunk) => { if (chunk.includes('"prompt"')) prompts++ })
process.stdin.on('end', () => { process.exitCode = prompts ? 3 : 0 })
`

// Fails the run if a timer or handle still keeps the event loop alive once every client has closed.
setTimeout(() => { console.error('omp rpc client kept the process alive after close'); process.exit(1) }, 10_000).unref()

function fixtureChild() {
  return spawn(process.execPath, ['-e', script], { stdio: ['pipe', 'pipe', 'pipe'] })
}

{
  const controller = new AbortController()
  controller.abort()
  const child = fixtureChild()
  const client = new OmpRpcClient({ cwd: process.cwd(), child, signal: controller.signal })
  assert.throws(() => client.send({ type: 'prompt', message: 'hello' }), /closed/, 'a stopped run never reaches omp')
  await assert.rejects(client.request({ type: 'get_state' }), /closed/)
  await client.exited
  assert.equal(child.exitCode, 0, 'the child saw stdin close without receiving a prompt')
}

{
  const controller = new AbortController()
  const child = fixtureChild()
  const client = new OmpRpcClient({ cwd: process.cwd(), child, signal: controller.signal })
  assert.equal((await client.ready).protocolVersion, 1)
  client.send({ type: 'set_todos' })
  controller.abort()
  assert.throws(() => client.send({ type: 'prompt', message: 'late' }), /closed/, 'a later abort still closes the client')
  await client.exited
  assert.equal(child.exitCode, 0)
}

console.log('An omp rpc client built with an already-aborted signal closes at once')
