import assert from 'node:assert/strict'
import { installDnsFixture } from './test-fixtures/dns'
import { makeGoogleChatSource, postGoogleChatMessage, type GoogleChatSource } from './googlechat-connector.ts'

const realFetch = globalThis.fetch
const restoreDns = installDnsFixture({ 'chat.googleapis.com': '2001:4860:4860::8888' })
const urls: string[] = []
globalThis.fetch = (async (input: any) => {
  const url = typeof input === 'string' ? input : String(input)
  urls.push(url)
  const body = { name: 'spaces/AAAAspace1/messages/m1', thread: { name: 'spaces/AAAAspace1/threads/t1' } }
  return { ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) } as any
}) as any
try {
  const source: GoogleChatSource = { ...makeGoogleChatSource('x'), accessToken: 'ya29.fake', allowedChannels: 'spaces/aaaaspace1' }
  assert.equal((await postGoogleChatMessage(source, 'spaces/AAAAspace1', 'hello')).ok, true)
  assert.equal((await postGoogleChatMessage(source, ' AAAAspace1 ', 'hello', { threadName: 'spaces/AAAAspace1/threads/t1' })).ok, true)
  assert.equal(urls.length, 2)
  assert.match(urls[0], /\/v1\/spaces\/AAAAspace1\/messages$/, 'the send keeps the case-sensitive space id')
  assert.match(urls[1], /\/v1\/spaces\/AAAAspace1\/messages\?messageReplyOption=/)
  await assert.rejects(() => postGoogleChatMessage(source, 'spaces/BBBB', 'nope'), /not in this source's allowed channels/)
  assert.equal(urls.length, 2)
} finally {
  globalThis.fetch = realFetch
  restoreDns()
}
console.log('PASS Google Chat token sends post to the space id as given, not a lower-cased copy')
