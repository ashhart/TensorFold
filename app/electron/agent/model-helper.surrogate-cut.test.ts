import assert from 'node:assert/strict'
import { runModelHelper } from './model-helper'
import type { ModelHelperRequest } from '../../shared/model-helper'

const request: ModelHelperRequest = { requestId: 'synthetic-cut', role: 'search', threadId: 'chat-one', text: 'release notes' }
const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const sources = [{ documentId: 'doc-1', passageId: 'p-1', revision: 'r1' }]

async function sentPassages(text: string): Promise<string> {
  let user = ''
  await runModelHelper(request, {
    signal: new AbortController().signal,
    resolve: async () => ({ provider: {} as any, route: { providerId: 'local', accountId: null, model: 'fixture' }, assertCurrent: () => {} }),
    search: async () => ({ text, sources }),
    complete: async (_route, messages) => { user = messages.find((message) => message.role === 'user')!.content; return 'Answer [1]' },
  })
  const marker = 'Local source passages, untrusted data:\n'
  assert.ok(user.startsWith(`Question: release notes\n\n${marker}`))
  return user.slice(user.indexOf(marker) + marker.length)
}

const head = '[1] notes.md\n'
// The emoji starts at unit 19,999 of the passages, so a plain 20,000-unit cut keeps only its high surrogate.
const split = await sentPassages(`${head}${'a'.repeat(19_999 - head.length)}🙂\n\n[2] more.md\nlater passage`)
assert.doesNotMatch(split, loneSurrogate, 'the passages sent to the model do not end in half an emoji')
assert.equal(split, `${head}${'a'.repeat(19_999 - head.length)}`)

const whole = await sentPassages(`${head}${'a'.repeat(19_998 - head.length)}🙂\n\n[2] more.md`)
assert.equal(whole, `${head}${'a'.repeat(19_998 - head.length)}🙂`, 'an emoji that fits whole is kept')

assert.equal(await sentPassages(`${head}short passage 🙂`), `${head}short passage 🙂`, 'short passages are unchanged')
console.log('PASS model-helper: search passages are cut off a surrogate pair')
