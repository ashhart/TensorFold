/** Stand-ins for the browser around pocket.js: the elements of index.html, its files, and a recorded server. */
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'

export const pageFile = (name) => readFileSync(new URL(`../../pocket/${name}`, import.meta.url), 'utf8')

/** Every element of index.html that has an id. Asking for any other id throws. */
export function fakeDocument(html = pageFile('index.html')) {
  const elements = new Map()
  for (const [, tag, attributes, text] of html.matchAll(/<([a-z]+)([^>]*\sid="[^>]*)>([^<]*)/g)) {
    const get = (name) => new RegExp(`\\s${name}="([^"]*)"`).exec(attributes)?.[1]
    const element = {
      textContent: text, value: tag === 'textarea' ? text : get('value'), disabled: /\sdisabled/.test(attributes),
      dataset: {}, files: [], handlers: {},
      addEventListener: (type, run) => { element.handlers[type] = run },
      click: () => {
        const run = element.handlers.click ?? elements.get('controls').handlers.submit
        if (!element.disabled) run({ preventDefault() {} })
      },
    }
    elements.set(get('id'), element)
  }
  return {
    getElementById(id) {
      if (!elements.has(id)) throw new Error(`index.html has no element with the id ${id}`)
      return elements.get(id)
    },
  }
}

/** `fetch` for the page's own files, plus `model` as pocket.gguf when there is one. */
export const fakeFetch = (model) => async (name) => {
  if (name !== 'pocket.gguf') return { ok: true, status: 200, text: async () => pageFile(name) }
  return { ok: model !== undefined, status: model ? 200 : 404, arrayBuffer: async () => model.slice().buffer }
}

/** The `token_sha256` a server sends for these token ids. */
export const tokenDigest = (ids) => createHash('sha256').update(ids.join()).digest('hex')

/** What a server that knows only the recorded `replies` sends for one request; `change` can falsify a reply. */
export function recordedEvents(replies, { input, max_output_tokens: count }, change = (reply) => reply) {
  const reply = replies.find((one) => one.input === input && one.count === count)
  if (!reply) {
    const message = `nothing recorded for ${count} tokens after ${JSON.stringify(input)}`
    return [{ type: 'error', error: { message } }]
  }
  const { token_ids, token_sha256, prompt_tokens, text } = change(reply)
  const tensorfold = { token_ids, token_sha256, tokens_per_second: 1000 }
  return [
    ...[text.slice(0, 5), text.slice(5)].map((delta) => ({ type: 'response.output_text.delta', delta })),
    {
      type: 'response.incomplete',
      response: { error: null, model: 'recorded', usage: { input_tokens: prompt_tokens }, tensorfold },
    },
  ]
}

/** A WebSocket class for such a server. */
export function recordedServer(replies, change) {
  return class {
    constructor(url) {
      this.url = url
      setTimeout(() => this.onopen())
    }

    send(data) {
      for (const event of recordedEvents(replies, JSON.parse(data), change)) {
        setTimeout(() => this.onmessage?.({ data: JSON.stringify(event) }))
      }
    }

    close() {
      this.closed = true
    }
  }
}

/** A WebSocket class for a port where nothing answers. */
export class NoServer {
  constructor() {
    setTimeout(() => this.onerror?.())
  }

  close() {}
}
