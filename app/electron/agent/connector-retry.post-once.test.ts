import assert from 'node:assert/strict'
import { fetchWithRetry } from './connector-retry'

const response = (status: number) => ({ status, ok: status < 300, headers: { get: () => null }, body: { cancel: async () => {} } }) as unknown as Response
const netError = (code: string) => Object.assign(new TypeError('fetch failed'), { cause: Object.assign(new Error(code), { code }) })

async function attempts(method: string, outcomes: Array<number | Error>): Promise<{ calls: number; result: number | string }> {
  let calls = 0
  const fetchImpl = (async () => {
    const next = outcomes[calls++]
    if (next instanceof Error) throw next
    return response(next)
  }) as unknown as typeof fetch
  try {
    const res = await fetchWithRetry('https://chat.example.test/api/posts', { method, body: '{}' }, { fetchImpl, sleep: async () => {}, random: () => 0 })
    return { calls, result: res.status }
  } catch (err: any) {
    return { calls, result: err.cause?.code ?? err.message }
  }
}

assert.deepEqual(await attempts('POST', [502, 200]), { calls: 1, result: 502 }, 'a send that may have posted is not sent twice')
assert.deepEqual(await attempts('post', [500, 200]), { calls: 1, result: 500 })
assert.deepEqual(await attempts('POST', [netError('ECONNRESET'), 200]), { calls: 1, result: 'ECONNRESET' })
assert.deepEqual(await attempts('POST', [netError('UND_ERR_HEADERS_TIMEOUT'), 200]), { calls: 1, result: 'UND_ERR_HEADERS_TIMEOUT' })
assert.deepEqual(await attempts('POST', [429, 200]), { calls: 2, result: 200 }, 'a rate-limited send was refused, so it is retried')
assert.deepEqual(await attempts('POST', [netError('ECONNREFUSED'), 200]), { calls: 2, result: 200 }, 'a refused connection sent nothing')
assert.deepEqual(await attempts('GET', [502, netError('ECONNRESET'), 200]), { calls: 3, result: 200 }, 'reads still retry')
assert.deepEqual(await attempts('PUT', [503, 200]), { calls: 2, result: 200 })
