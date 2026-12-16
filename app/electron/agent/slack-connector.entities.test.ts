import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { makeSlackSource, scanSlackMessages } from './slack-connector'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'vontra-slack-entities-'))
try {
  await fs.writeFile(path.join(root, 'channels.json'), JSON.stringify([{ id: 'C123', name: 'eng' }]), 'utf8')
  await fs.writeFile(path.join(root, 'users.json'), JSON.stringify([{ id: 'U1', name: 'maya', real_name: 'Maya Chen' }]), 'utf8')
  await fs.mkdir(path.join(root, 'eng'), { recursive: true })
  const texts = [
    'if a &lt; b &amp;&amp; c &gt; d',
    'use &lt;div&gt; tags, cc <@U1>',
    'escaped entity: x &amp;lt; y',
    'see <https://example.com/q?a=1&amp;b=2|the docs> in <#C123|eng>',
  ]
  const raw = texts.map((text, i) => ({ type: 'message', user: 'U1', text, ts: `178197840${i}.000100` }))
  await fs.writeFile(path.join(root, 'eng', '2026-06-20.json'), JSON.stringify(raw), 'utf8')
  const settings = { sources: [{ ...makeSlackSource(root, 1), id: 'slack', label: 'Eng Slack' }], maxMessages: 20, lastSyncAt: null }
  const { messages } = await scanSlackMessages(settings, { limit: 10 })
  assert.deepEqual(messages.map((message) => message.text).sort(), [
    'escaped entity: x &lt; y',
    'if a < b && c > d',
    'see the docs in #eng',
    'use <div> tags, cc @Maya Chen',
  ])
} finally {
  await fs.rm(root, { recursive: true, force: true })
}
console.log('slack-connector entities: ok')
