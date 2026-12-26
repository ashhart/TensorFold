/** Serves the page with the test models and native's recorded replies, and judges what a browser shows. */
import { existsSync, readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { CHECKS, LANES } from './browser_driver.js'
import { pageFile, recordedEvents, tokenDigest } from './fake_page.mjs'
import { GOLDEN_MODELS, QUANT_MODELS, tinyModel } from './tiny_model.mjs'
import { acceptSocket } from './ws_server.mjs'

const TYPES = {
  js: 'text/javascript', css: 'text/css', json: 'application/json', wat: 'text/plain', wgsl: 'text/plain',
}
const HANDOFF = 20
const MODELS = { ...GOLDEN_MODELS, ...QUANT_MODELS }
const recorded = Object.assign({}, ...['native_replies.json', 'native_quant.json'].map((name) => (
  JSON.parse(readFileSync(new URL(name, import.meta.url), 'utf8')).models)))
const driver = '  <script type="module" src="browser_driver.js"></script>\n'
const page = pageFile('index.html').replace('</head>', `${driver}</head>`)

/** One model's part of the check: its file, native's replies to it, and the requests the page has to repeat. */
function plan(name) {
  const replies = recorded[name].map((reply) => ({ token_sha256: tokenDigest(reply.token_ids), ...reply }))
  const continues = (one, reply) => one.count === reply.count - HANDOFF && one.input.startsWith(reply.input)
  const requests = replies.filter((one) => !replies.some((reply) => continues(one, reply)))
    .map((reply) => ({ ...reply, relayed: replies.some((one) => continues(one, reply)) }))
  return { file: tinyModel(MODELS[name]), replies, requests, at: 0 }
}

/** What the page showed that differs from native's recorded reply, one line each. */
function problems(seen, reply) {
  const wanted = (name) => name !== 'relay' || reply.relayed
  const out = seen.badge.level === 'exact' ? [] : [seen.badge.text, seen.message, seen.model]
  for (const name of CHECKS.filter(wanted)) {
    if (seen.checks[name].state !== 'exact') out.push(`${name} check: ${seen.checks[name].text}`)
  }
  for (const lane of LANES.filter(wanted)) {
    const { note, hash } = seen.lanes[lane]
    if (hash !== reply.token_sha256) out.push(`${lane} lane: ${note || 'no reply'}, hash ${hash || 'missing'}`)
  }
  return out.filter(Boolean)
}

/** The file of `web/pocket` or the driver that `name` asks for, with its type, or null. */
function pageAsset(name) {
  const type = TYPES[name.split('.').at(-1)]
  const file = new URL(name === 'browser_driver.js' ? name : `../../pocket/${name}`, import.meta.url)
  return type && existsSync(file) ? [type, readFileSync(file)] : null
}

/** Starts the check on loopback; `finished` resolves to whether every reply was exact. `say` gets the results. */
export async function serveCheck({ names = Object.keys(MODELS), say = () => {}, patience = 120000 } = {}) {
  const models = new Map(names.map((name) => [name, plan(name)]))
  const total = [...models.values()].reduce((sum, { requests }) => sum + requests.length, 0)
  const passed = new Set()
  let finish
  const finished = new Promise((resolve) => { finish = resolve })
  let timer = null
  const fail = (reason) => {
    say(`FAIL ${reason}`)
    finish(false)
  }
  const expectPage = () => {
    clearTimeout(timer)
    timer = setTimeout(() => fail(`the page sent nothing for ${patience / 1000} seconds`), patience)
  }

  /** Takes one report and says what the page does next: another request, another model's page, or nothing. */
  const step = (name, seen, port) => {
    const model = models.get(name)
    if (seen.agent) {
      model.at = 0
      if (name === names[0]) say(`Browser: ${seen.agent}\nGPU: ${seen.gpu || 'not named by the browser'}`)
    } else {
      const reply = model.requests[model.at++]
      const wrong = problems(seen, reply)
      const label = `${name}, ${reply.count} tokens after ${JSON.stringify(reply.input)}`
      say([`${wrong.length === 0 ? 'PASS' : 'FAIL'} ${label}`, ...wrong].join('\n     '))
      if (wrong.length === 0) passed.add(label)
      else passed.delete(label)
    }
    if (model.at < model.requests.length) {
      const server = `ws://127.0.0.1:${port}/${name}/v1/responses`
      const { input: prompt, count } = model.requests[model.at]
      return { request: { prompt, count, handoff: HANDOFF, server } }
    }
    const after = names[names.indexOf(name) + 1]
    if (after) return { page: `/${after}/` }
    const verdict = `${passed.size} of ${total} replies are bit-exact in this browser`
    say(verdict)
    return { verdict, passed: passed.size === total }
  }

  const server = createServer(async (request, response) => {
    expectPage()
    const answer = (status, type, body, more = {}) => {
      response.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', ...more })
      response.end(body)
    }
    const [, name, file] = /^\/(\w+)\/((?:wgsl\/)?[\w.]*)$/.exec(request.url) ?? []
    if (request.url === '/') return answer(302, 'text/plain', '', { location: `/${names[0]}/` })
    if (!models.has(name)) return answer(404, 'text/plain', 'not here')
    if (request.method === 'POST' && file === 'report') {
      const parts = await Array.fromAsync(request)
      const next = step(name, JSON.parse(Buffer.concat(parts).toString()), server.address().port)
      if (next.verdict) response.on('close', () => finish(next.passed))
      return answer(200, 'application/json', JSON.stringify(next))
    }
    if (file === '') return answer(200, 'text/html', page)
    if (file === 'pocket.gguf') return answer(200, 'application/octet-stream', models.get(name).file)
    const asset = pageAsset(file)
    return asset ? answer(200, ...asset) : answer(404, 'text/plain', 'not here')
  })
  const sockets = new Set()
  server.on('upgrade', (request, socket, head) => {
    sockets.add(socket)
    const model = models.get(request.url.split('/')[1])
    if (!model) return socket.destroy()
    return acceptSocket(request, socket, head, (text, send) => {
      for (const event of recordedEvents(model.replies, JSON.parse(text))) send(JSON.stringify(event))
    })
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  const close = () => {
    clearTimeout(timer)
    server.close()
    server.closeAllConnections()
    for (const socket of sockets) socket.destroy()
  }
  return { url: `http://127.0.0.1:${server.address().port}/`, finished, expectPage, fail, close }
}
