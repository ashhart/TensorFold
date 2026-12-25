/** The browser check itself: it passes for a correct page and fails for a wrong GPU, no GPU or no browser. */
import { strict as assert } from 'node:assert'
import { spawn } from 'node:child_process'
import { createServer } from 'node:http'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { CHECKS, LANES } from './browser_driver.js'
import { serveCheck } from './check_server.mjs'
import { visit } from './fake_browser.mjs'
import { acceptSocket } from './ws_server.mjs'

const COMMAND = fileURLToPath(new URL('browser_check.mjs', import.meta.url))
const STAND_IN = `import { visit } from '${new URL('fake_browser.mjs', import.meta.url)}'
await visit(process.argv.at(-1))`

/** Runs the command with `browser` and resolves to its exit code and output. */
function command(...browser) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [COMMAND, ...browser])
    let out = ''
    child.stdout.on('data', (data) => { out += data })
    child.on('close', (code) => resolve({ code, out }))
  })
}

/** What the check says when the stand-in opens its page with `options`. */
async function checking(t, names, options) {
  const lines = []
  const check = await serveCheck({ names, say: (line) => lines.push(line) })
  t.after(check.close)
  await visit(check.url, options)
  return { passed: await check.finished, out: lines.join('\n') }
}

test('the command passes when every lane shows the replies native gave', async () => {
  const { code, out } = await command(process.execPath, '--input-type=module', '-e', STAND_IN)
  assert.equal(code, 0, out)
  assert.equal(out.match(/^PASS /gm)?.length, 14, out)
  assert.match(out, /^14 of 14 replies are bit-exact/m)
})

test('the command fails when the browser does not start or ends with an error', async () => {
  const missing = await command('/no/such/browser')
  assert.deepEqual([missing.code, /did not start/.test(missing.out)], [1, true], missing.out)
  const broken = await command(process.execPath, '-e', 'process.exit(3)')
  assert.deepEqual([broken.code, /ended with code 3/.test(broken.out)], [1, true], broken.out)
})

test('a GPU that is wrong, missing or refuses the shader fails the check and is named', async (t) => {
  const shader = (from, to) => ({ alter: (name, text) => (name === 'forward.wgsl' ? text.replace(from, to) : text) })
  const row = 'weights[first + c], state[op.src + c]'
  const backwards = shader(row, row.replaceAll('+ c]', '+ op.cols - 1u - c]'))
  for (const [options, reason] of [
    [shader('let tie = (m.x & 0x3ffu) == 0x200u;', 'let tie = false;'), /GPU arithmetic: [\d,]+ of 16,384/],
    [backwards, /webgpu check: token \d+ differs/],
    [shader('fn load(', 'fn load load('), /does not compile/],
    [{ gpu: null }, /no WebGPU adapter/],
  ]) {
    const { passed, out } = await checking(t, ['cancelling'], options)
    assert.equal(passed, false, out)
    assert.match(out, reason)
  }
})

test('the check compares the hashes itself and does not take a page at its word', async (t) => {
  const lines = []
  const check = await serveCheck({ names: ['f32'], say: (line) => lines.push(line) })
  t.after(check.close)
  const post = async (seen) => {
    const body = JSON.stringify(seen)
    return (await fetch(new URL('/f32/report', check.url), { method: 'POST', body })).json()
  }
  const all = (names, value) => Object.fromEntries(names.map((name) => [name, value]))
  const claims = {
    badge: { level: 'exact', text: 'BIT-EXACT' }, checks: all(CHECKS, { state: 'exact' }),
    lanes: all(LANES, { note: '64 tokens', hash: 'f'.repeat(64) }),
  }
  let next = await post({ agent: 'a page that is wrong' })
  while (next.request) next = await post(claims)
  assert.deepEqual([next.passed, await check.finished], [false, false])
  assert.match(lines.join('\n'), /webgpu lane: 64 tokens, hash f{64}/)
})

test('a page that never reports ends the check', async (t) => {
  const lines = []
  const check = await serveCheck({ names: ['f32'], patience: 40, say: (line) => lines.push(line) })
  t.after(check.close)
  assert.equal((await fetch(new URL('/f32/../../bridge.test.mjs', check.url))).status, 404)
  assert.equal((await fetch(new URL('/f32/README.md', check.url))).status, 404)
  const socket = new WebSocket(new URL('/f32/v1/responses', check.url.replace('http', 'ws')))
  await new Promise((resolve) => { socket.onopen = resolve })
  const closed = new Promise((resolve) => { socket.onclose = resolve })
  assert.equal(await check.finished, false)
  assert.match(lines.join(), /sent nothing for 0\.04 seconds/)
  check.close()
  await closed
})

test('the WebSocket server carries messages of every length and closes', async (t) => {
  const server = createServer()
  t.after(() => server.close())
  server.on('upgrade', (request, socket, head) => {
    t.after(() => socket.destroy())
    acceptSocket(request, socket, head, (text, send) => send(`${text}!`))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  const socket = new WebSocket(`ws://127.0.0.1:${server.address().port}/`)
  await new Promise((resolve) => { socket.onopen = resolve })
  const messages = [0, 125, 126, 65535, 65536, 200000].map((size) => 'é'.repeat(size / 2) + 'x'.repeat(size % 2))
  const received = []
  const all = new Promise((resolve) => {
    socket.onmessage = ({ data }) => { if (received.push(data) === messages.length) resolve() }
  })
  for (const message of messages) socket.send(message)
  await all
  assert.deepEqual(received, messages.map((message) => `${message}!`))
  const closed = new Promise((resolve) => { socket.onclose = resolve })
  socket.close(1000)
  assert.deepEqual([(await closed).code, (await closed).wasClean], [1000, true])
})
