/** The native side of the demo: the token hash, the WebSocket offload and the verdicts behind the parity badge. */

const FINAL = new Set(['response.completed', 'response.incomplete', 'response.failed'])
const OPEN = 1

/** SHA-256 of the ids in decimal joined by commas: the server's `token_sha256` (zig/src/server/tokens.zig). */
export async function tokenSha256(ids) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(ids.join(',')))
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('')
}

/** The first place two replies differ, or -1 when they are the same tokens. */
export function firstDifference(a, b) {
  const length = Math.max(a.length, b.length)
  for (let i = 0; i < length; i++) if (a[i] !== b[i]) return i
  return -1
}

async function readReply(response) {
  const { token_ids: ids, token_sha256: sha256, tokens_per_second: rate } = response.tensorfold ?? {}
  if (!Array.isArray(ids) || typeof sha256 !== 'string') throw new Error('the server sent no token ids and hash')
  if (await tokenSha256(ids) !== sha256) throw new Error("the server's token_sha256 does not match its own token ids")
  return { ids, sha256, rate, model: response.model, promptTokens: response.usage?.input_tokens }
}

/** One WebSocket to a native server's /v1/responses, which runs one greedy reply at a time. */
export class NativeBridge {
  static open(url, { patience = 5000, WebSocket = globalThis.WebSocket } = {}) {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(url)
      const refuse = () => {
        clearTimeout(timer)
        reject(new Error(`no native server answered at ${url}`))
      }
      const timer = setTimeout(() => {
        refuse()
        socket.close()
      }, patience)
      socket.onerror = refuse
      socket.onclose = refuse
      socket.onopen = () => {
        clearTimeout(timer)
        resolve(new NativeBridge(socket))
      }
    })
  }

  constructor(socket) {
    this.socket = socket
  }

  close() {
    this.socket.close(1000)
  }

  /** Streams a greedy reply to `input`; resolves with its token ids and the hash, checked against each other. */
  generate(input, count, { onText, signal } = {}) {
    const { socket } = this
    return new Promise((resolve, reject) => {
      const stop = () => {
        socket.close(1000)
        reject(signal.reason)
      }
      const settle = (finish, value) => {
        signal?.removeEventListener('abort', stop)
        socket.onmessage = socket.onclose = socket.onerror = null
        finish(value)
      }
      socket.onclose = ({ code, reason }) => {
        settle(reject, new Error(`the server closed the socket (${code}) ${reason}`.trim()))
      }
      socket.onerror = () => settle(reject, new Error('the connection to the server failed'))
      socket.onmessage = ({ data }) => {
        const event = JSON.parse(data)
        if (event.type === 'response.output_text.delta') onText?.(event.delta)
        if (event.type === 'error') settle(reject, new Error(`the server refused: ${event.error?.message}`))
        if (!FINAL.has(event.type)) return
        const { error } = event.response
        if (error || event.type === 'response.failed') settle(reject, new Error(`the server failed: ${error?.message}`))
        else settle(resolve, readReply(event.response))
      }
      if (signal?.aborted) {
        settle(reject, signal.reason)
        return
      }
      if (socket.readyState > OPEN) {
        settle(reject, new Error('the server closed the connection'))
        return
      }
      signal?.addEventListener('abort', stop, { once: true })
      socket.send(JSON.stringify({
        type: 'response.create', input, temperature: 0, max_output_tokens: count, store: false, return_token_ids: true,
      }))
    })
  }
}

/** The first `count` tokens recorded from native for this model file and prompt, or null if there are none. */
export async function recordedReply(recording, modelSha256, input, count) {
  if (recording?.model_sha256 !== modelSha256 || recording.input !== input) return null
  if (count > recording.token_ids.length) return null
  const ids = recording.token_ids.slice(0, count)
  return { ids, sha256: await tokenSha256(ids), promptTokens: recording.prompt_tokens, recordedFrom: recording.native }
}

/** Compares a reply made here with the native one for the same prompt. `state` is exact, different or unknown. */
export async function compareReplies(promptTokens, ids, native) {
  if (native.promptTokens !== promptTokens) {
    const reason = `the server read ${native.promptTokens} prompt tokens and this page ${promptTokens}`
    return { state: 'unknown', reason: `${reason}, so it is not serving this file` }
  }
  const at = firstDifference(ids, native.ids)
  if (at < 0 && await tokenSha256(ids) === native.sha256) return { state: 'exact', tokens: ids.length }
  const other = native.recordedFrom ? '' : 'the server runs another model file or backend, or '
  const reason = `token ${at + 1} differs: ${other}a result is wrong`
  return { state: 'different', at, reason }
}

/** Starts a reply on `engine` and hands it to native after `wanted` tokens, or later if the text loses the ids. */
export async function relay({ engine, bridge, tokenizer, prompt, count, wanted, onToken, onHandoff, onText, signal }) {
  let text = null
  const head = await engine.generate(prompt, count, {
    onToken, signal,
    until: (reply) => reply.length >= wanted && reply.length < count
      && (text = tokenizer.textFor([...prompt, ...reply])) !== null,
  })
  if (text === null) return { ids: head, handoff: null }
  onHandoff?.(head.length)
  const tail = await bridge.generate(text, count - head.length, { onText, signal })
  if (tail.promptTokens !== prompt.length + head.length) throw new Error('the server split that text differently')
  return { ids: [...head, ...tail.ids], handoff: head.length }
}

/** The badge for a finished run: green only when a reply made here equals the native one and nothing disagrees. */
export function badgeFor({ wasm, webgpu, relayed, gpu, native }) {
  const checks = [['WebAssembly', wasm], ['WebGPU', webgpu], ['Relay', relayed]].filter(([, check]) => check)
  const wrong = checks.find(([, check]) => check.state === 'different')
  if (gpu?.state === 'different') return { level: 'different', title: 'NOT EXACT', detail: gpu.reason }
  if (wrong) return { level: 'different', title: 'NOT EXACT', detail: `${wrong[0]}: ${wrong[1].reason}` }
  const exact = checks.filter(([, check]) => check.state === 'exact')
  if (exact.length > 0) {
    const names = exact.map(([name]) => name).join(', ')
    const same = `${exact[0][1].tokens} tokens, same SHA-256`
    if (!native?.recordedFrom) return { level: 'exact', title: 'BIT-EXACT', detail: `${names} = native, ${same}` }
    const detail = `${names} = the reply recorded from ${native.recordedFrom}, ${same}. No server replied.`
    return { level: 'recorded', title: 'MATCHES A RECORDING', detail }
  }
  const reason = checks[0]?.[1].reason ?? 'no native reply to compare with'
  if (gpu?.state === 'exact') return { level: 'local', title: 'LOCAL ONLY', detail: `WebGPU = WebAssembly; ${reason}` }
  return { level: 'none', title: 'NO PARITY CLAIM', detail: reason }
}
