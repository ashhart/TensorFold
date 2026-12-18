import assert from 'node:assert/strict'
import { createThreadTitleGenerator } from './thread-title'

let reply = ''
const emitted: string[] = []
const title = createThreadTitleGenerator({
  completeTitle: async () => reply,
  reserveOperation: () => ({ release() {} }),
  isCurrentThread: () => true,
  persistThreads: () => {},
  emitToRenderer: (event: any) => { emitted.push(event.title) },
})
const cli = { baseUrl: '', apiKey: '', transport: 'codex-cli' } as any
const api = { baseUrl: 'https://model.example.test', apiKey: '', transport: 'chat-completions' } as any
const fresh = () => ({ id: 'synthetic', title: 'New task' }) as any
const head = 'x'.repeat(47)

// The emoji starts at unit 47, so a plain 48-unit cut keeps only its high surrogate.
const cliThread = fresh()
await title(cliThread, cli, 'synthetic', `${head}😀 more words`)
assert.equal(cliThread.title, head, 'a CLI title drops the half emoji')
assert.ok(cliThread.title.isWellFormed())

const apiThread = fresh()
reply = `${head}😀 Tail`
await title(apiThread, api, 'synthetic', 'request')
assert.equal(apiThread.title, head, 'a model title drops the half emoji')
assert.ok(apiThread.title.isWellFormed())
assert.deepEqual(emitted, [head, head], 'the renderer receives the same well-formed titles')

const whole = fresh()
await title(whole, cli, 'synthetic', `${'x'.repeat(46)}😀 more`)
assert.equal(whole.title, `${'x'.repeat(46)}😀`, 'an emoji that fits whole is kept')

const short = fresh()
reply = '"Plan The Trip."'
await title(short, api, 'synthetic', 'request')
assert.equal(short.title, 'Plan The Trip', 'quotes and the period are still stripped')

console.log('thread-title surrogate-cut: ok')
