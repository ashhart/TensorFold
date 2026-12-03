import http from 'node:http'
import net from 'node:net'

export interface EngineModels {
  data: Array<{ id?: string; max_model_len?: unknown; context_length?: unknown }>
}

export interface EngineReadinessProbe {
  models(port: number, apiKey: string): Promise<EngineModels | null>
  context(port: number, apiKey: string, model: string, models: EngineModels): Promise<number | null>
}

export async function freeLoopbackPort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.once('error', reject)
    server.listen({ host: '127.0.0.1', port: 0, exclusive: true }, () => {
      const address = server.address()
      const port = typeof address === 'object' && address ? address.port : 0
      server.close(() => (port ? resolve(port) : reject(new Error('No free loopback port.'))))
    })
  })
}

// One JSON request with the launch key; ok is false only for a transport or timeout failure.
function engineJson(port: number, apiKey: string, method: 'GET' | 'POST', path: string, body?: unknown, timeoutMs = 2000): Promise<{ ok: boolean; doc: any | null }> {
  return new Promise((resolve) => {
    const payload = body === undefined ? undefined : JSON.stringify(body)
    const headers: Record<string, string> = { Authorization: `Bearer ${apiKey}`, ...(payload ? { 'Content-Type': 'application/json' } : {}) }
    let settled = false
    const settle = (value: { ok: boolean; doc: any | null }) => { if (!settled) { settled = true; resolve(value) } }
    const req = http.request({ host: '127.0.0.1', port, path, method, headers, timeout: timeoutMs }, (res) => {
      let text = ''
      res.setEncoding('utf8')
      res.on('data', (chunk) => { if (text.length < 65_536) text += chunk })
      res.on('end', () => {
        if (res.statusCode !== 200) return settle({ ok: true, doc: null })
        try { settle({ ok: true, doc: JSON.parse(text) }) } catch { settle({ ok: true, doc: null }) }
      })
      // A child that dies mid-response never fires 'end': settle on the stream's fate, not the timeout.
      res.once('aborted', () => settle({ ok: false, doc: null }))
      res.once('error', () => settle({ ok: false, doc: null }))
      res.once('close', () => { if (!res.complete) settle({ ok: false, doc: null }) })
    })
    req.on('timeout', () => req.destroy(new Error('Engine request timed out.')))
    req.on('error', () => settle({ ok: false, doc: null }))
    req.end(payload)
  })
}

// GET /v1/models; the model list once the server answers, else null.
export async function probeModels(port: number, apiKey: string, timeoutMs = 2000): Promise<EngineModels | null> {
  const { ok, doc } = await engineJson(port, apiKey, 'GET', '/v1/models', undefined, timeoutMs)
  return ok && Array.isArray(doc?.data) ? doc : null
}

function positiveInt(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : null
}

export async function readContextWindow(port: number, apiKey: string, model: string, models: EngineModels | null): Promise<number | null> {
  const entry = models?.data.find(item => item?.id === model) ?? models?.data[0]
  const listed = positiveInt(entry?.max_model_len) ?? positiveInt(entry?.context_length)
  if (listed) return listed
  const { ok, doc } = await engineJson(port, apiKey, 'POST', '/tokenize', { prompt: 'hi' })
  if (!ok) throw new Error(`${model} stopped answering during the context check.`)
  return positiveInt(doc?.max_model_len)
}

export const engineReadinessProbe: EngineReadinessProbe = { models: probeModels, context: readContextWindow }
