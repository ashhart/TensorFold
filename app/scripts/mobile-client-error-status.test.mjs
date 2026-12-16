import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import vm from 'node:vm'
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
const ts = require('typescript')

// The production mobile client, compiled offline; it has no imports and talks only to the fetch it is given.
const source = fs.readFileSync(path.resolve('mobile/src/lib/client.ts'), 'utf8')
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText
const exports = {}
vm.runInNewContext(`(function(exports){${compiled}\n})`, { URL, URLSearchParams, AbortController, TextDecoder, Date, setTimeout: () => 1, clearTimeout() {} })(exports)
const { StudioClient } = exports

const base = 'https://example.invalid'
const reply = (status, type, body) => ({ ok: status >= 200 && status < 300, status, url: '', headers: { get: name => name === 'content-type' ? type : null }, text: async () => body })
const json = (status, value) => reply(status, 'application/json', JSON.stringify(value))
const snapshot = { serverName: 'Fixture host', appVersion: '1.0.0', generatedAt: 1, activeThreadIds: [], threads: [], projects: [], work: { approvals: { pending: 0 }, jobs: { running: 0, queued: 0 } } }
const session = { baseUrl: base, token: 'fictional-device-token', sessionId: 'fictional-session', label: 'Test phone' }
const client = routes => new StudioClient(session, async url => routes[String(url).slice(base.length)]())

{
  // A host or proxy without the device-status route answers 404 with a plain page; the snapshot still loads.
  const host = await client({ '/v1/snapshot': () => json(200, snapshot), '/v1/device-status': () => reply(404, 'text/html', '<h1>Not Found</h1>') }).host()
  assert.equal(host.snapshot.serverName, 'Fixture host')
  assert.equal(host.status, null, 'A missing device-status route keeps its documented fallback for a non-JSON 404')
}
{
  // A revoked token answered with text keeps status 401, which the session uses to forget the device.
  const revoked = client({ '/v1/snapshot': () => reply(401, 'text/plain', 'Unauthorized') }).host()
  await assert.rejects(revoked, { status: 401, code: 'host_error', message: /revoked or expired/ })
  const busy = client({ '/v1/threads/one/start': () => reply(409, 'text/plain; charset=utf-8', 'Conflict') }).send('one', 'Next step', false, { taskStart: true })
  await assert.rejects(busy, { status: 409, message: /busy/ })
}
{
  // Pairing that is rate limited by a proxy says so instead of reporting an unreadable response.
  const limited = StudioClient.pair(base, 'fictional-onetime-code', 'Fixture phone', async () => reply(429, 'text/html', '<p>Too Many Requests</p>'))
  await assert.rejects(limited, { status: 429, message: /Too many pairing attempts/ })
}
{
  // A successful status still needs JSON: nothing is read from an HTML 200.
  const html = client({ '/v1/snapshot': () => reply(200, 'text/html', '<html></html>') }).host()
  await assert.rejects(html, { status: 0, message: /unexpected response/ })
  const pairHtml = StudioClient.pair(base, 'fictional-onetime-code', 'Fixture phone', async () => reply(200, 'text/html', '<html></html>'))
  await assert.rejects(pairHtml, { status: 0, message: /unexpected response/ })
  // A JSON error body still names its own error code.
  const denied = client({ '/v1/snapshot': () => json(403, { error: 'role_denied' }) }).host()
  await assert.rejects(denied, { status: 403, code: 'role_denied' })
}
console.log('mobile client: error statuses keep their meaning when the body is not JSON')
