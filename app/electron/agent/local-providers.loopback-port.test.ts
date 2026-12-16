import assert from 'node:assert/strict'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import { discoverLocalProvider } from './local-providers'

async function serve(handler: (req: IncomingMessage, res: ServerResponse) => void): Promise<{ close(): void; base: string }> {
  const server = createServer(handler)
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  return { close: () => server.close(), base: `http://127.0.0.1:${(server.address() as { port: number }).port}/v1` }
}
const json = (res: ServerResponse, status: number, body: unknown) => res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body))

const ollama = await serve((req, res) => req.url === '/api/tags' ? json(res, 200, { models: [{ name: 'tfq-tiny:latest' }] }) : json(res, 404, {}))
const lmstudio = await serve((req, res) => {
  if (req.headers.authorization !== 'Bearer lm-local-key') return json(res, 401, { error: 'unauthorized' })
  return req.url === '/v1/models' ? json(res, 200, { data: [{ id: 'tfq-small' }] }) : json(res, 404, {})
})
try {
  const found = await discoverLocalProvider('ollama', ollama.base)
  assert.deepEqual([found.found, found.models, found.baseUrl], [true, ['tfq-tiny:latest'], ollama.base], 'a typed loopback port is probed, not 11434')
  const studio = await discoverLocalProvider('lmstudio', lmstudio.base, 'lm-local-key')
  assert.deepEqual([studio.found, studio.models, studio.baseUrl, studio.apiKey], [true, ['tfq-small'], lmstudio.base, 'lm-local-key'], 'LM Studio uses the typed port and key')
  const locked = await discoverLocalProvider('lmstudio', lmstudio.base)
  assert.match(locked.message, /requires an API token/)
} finally {
  ollama.close()
  lmstudio.close()
}
console.log('local provider discovery: typed loopback port and LM Studio key are probed')
