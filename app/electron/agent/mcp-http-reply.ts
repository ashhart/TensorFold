import { isMcpEnvelope, type McpEnvelope } from './mcp-envelope'

export const MAX_MCP_HTTP_BYTES = 8 * 1024 * 1024
const MAX_MESSAGES = 128

// Event-stream lines from decoded text: each character is scanned once, and a line's pieces join only when it ends.
export class McpSseLines {
  scanned = 0
  private parts: string[] = []
  private afterCr = false
  push(text: string): string[] {
    const out: string[] = []
    let start = this.afterCr && text.charCodeAt(0) === 10 ? 1 : 0
    if (text.length) this.afterCr = false
    for (let i = start; i < text.length; i++) {
      this.scanned++
      const ch = text.charCodeAt(i)
      if (ch !== 10 && ch !== 13) continue
      this.parts.push(text.slice(start, i))
      out.push(this.parts.join(''))
      this.parts = []
      if (ch === 13 && i + 1 === text.length) this.afterCr = true
      else if (ch === 13 && text.charCodeAt(i + 1) === 10) i++
      start = i + 1
    }
    if (start < text.length) this.parts.push(text.slice(start))
    return out
  }
}

export async function readMcpHttpReply(
  response: Response,
  id: number,
  receive: (message: McpEnvelope) => Promise<void>,
  signal: AbortSignal,
): Promise<any> {
  const media = (response.headers.get('content-type') || '').split(';')[0].trim().toLowerCase()
  if (!['application/json', 'text/event-stream'].includes(media)) {
    await response.body?.cancel().catch(() => {})
    throw new Error('MCP HTTP response must be JSON or an event stream.')
  }
  const declared = Number(response.headers.get('content-length'))
  if (Number.isFinite(declared) && declared > MAX_MCP_HTTP_BYTES) {
    await response.body?.cancel().catch(() => {})
    throw new Error('MCP HTTP response exceeded 8 MiB.')
  }
  if (!response.body) throw new Error('MCP HTTP response has no body.')
  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8', { fatal: true })
  let bytes = 0, messages = 0, buffer = '', data: string[] = [], value: any, found = false
  const sse = new McpSseLines()
  const abort = () => { void reader.cancel().catch(() => {}) }
  signal.addEventListener('abort', abort, { once: true })
  async function accept(raw: string) {
    if (++messages > MAX_MESSAGES) throw new Error('MCP event stream exceeded its message limit.')
    let envelope: unknown
    try { envelope = JSON.parse(raw) } catch { throw new Error('MCP HTTP response contains invalid JSON.') }
    if (!isMcpEnvelope(envelope)) throw new Error('MCP HTTP response contains an invalid JSON-RPC envelope.')
    if (!envelope.method) {
      if (envelope.id !== id) throw new Error('MCP HTTP response ID does not match the request.')
      if (envelope.error) throw new Error(`MCP request failed with JSON-RPC code ${envelope.error.code}.`)
      value = envelope.result
      found = true
    } else await receive(envelope)
  }
  async function event() {
    if (!data.length) return
    const raw = data.join('\n')
    data = []
    await accept(raw)
  }
  async function lines(text: string) {
    for (const line of sse.push(text)) {
      if (found) break
      if (!line) await event()
      else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
      else if (line === 'data') data.push('')
    }
  }
  try {
    while (!found) {
      signal.throwIfAborted()
      const chunk = await reader.read()
      signal.throwIfAborted()
      if (chunk.done) {
        const rest = decoder.decode()
        if (media === 'application/json') await accept(buffer + rest)
        else await lines(rest)
        if (!found) throw new Error('MCP event stream ended before its response; the request was not replayed.')
        break
      }
      bytes += chunk.value.byteLength
      if (bytes > MAX_MCP_HTTP_BYTES) throw new Error('MCP HTTP response exceeded 8 MiB.')
      const text = decoder.decode(chunk.value, { stream: true })
      if (media === 'text/event-stream') await lines(text)
      else buffer += text
    }
    return value
  } finally {
    signal.removeEventListener('abort', abort)
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
