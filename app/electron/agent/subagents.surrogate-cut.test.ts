import assert from 'node:assert/strict'
import { appendSubAgentMessage, createSubAgent, normalizeSubAgents, parentForThread, readSubAgentMessages, summarizeSubAgentTimeline } from './subagents'
import type { Thread } from './types'

const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
let seq = 0
const id = () => `id-${++seq}`
const thread: Thread = {
  id: 'thread-1', title: 'Cut checks', kind: 'task', projectId: 'project-1', cwd: '/srv/project', providerId: 'openai',
  model: 'gpt-4o', createdAt: 100, updatedAt: 100, status: 'idle', apiMessages: [], timeline: [],
}
const { agents, agent } = createSubAgent([], { parent: parentForThread(thread), task: 'Mailbox cut' }, 200, id)

// The emoji starts at unit 15,999, so a plain 16,000-unit cut keeps only its high surrogate.
const sent = appendSubAgentMessage(agents, agent.id, { sender: 'child', kind: 'question', text: `${'a'.repeat(15_999)}🙂 more` }, 210, id)
assert.doesNotMatch(sent.message!.text, loneSurrogate, 'a mailbox message does not end in half an emoji')
assert.equal(sent.message!.text, 'a'.repeat(15_999))
const read = readSubAgentMessages(sent.agents, agent.id, { audience: 'parent', unreadOnly: true }, 220)
assert.equal(read.messages[0].text, 'a'.repeat(15_999), 'the parent reads the cut message')

const whole = appendSubAgentMessage(agents, agent.id, { sender: 'parent', kind: 'reply', text: `${'a'.repeat(15_998)}🙂 more` }, 230, id)
assert.equal(whole.message!.text, `${'a'.repeat(15_998)}🙂`, 'an emoji that fits whole is kept')

const stored = normalizeSubAgents([{ ...agent, messages: [{ id: 'm1', sender: 'child', text: `${'b'.repeat(15_999)}🙂`, createdAt: 1 }] }], 300)
assert.equal(stored[0].messages[0].text, 'b'.repeat(15_999), 'a stored message is cut the same way on load')

// The emoji starts at unit 899 of the tool output and of the error text.
const summaries = summarizeSubAgentTimeline([
  { id: 't1', kind: 'tool', tool: 'run_command', state: 'error', output: `${'c'.repeat(899)}🙂 tail`, createdAt: 1 },
  { id: 'e1', kind: 'error', text: `${'d'.repeat(899)}🙂 tail`, createdAt: 2 },
  { id: 't2', kind: 'tool', tool: 'read_file', path: 'src/App.tsx', state: 'ok', output: 'short 🙂', createdAt: 3 },
])
assert.deepEqual(summaries.map((summary) => summary.text), [
  `error: run_command — ${'c'.repeat(899)}`, 'd'.repeat(899), 'ok: read_file src/App.tsx — short 🙂',
])
for (const summary of summaries) assert.doesNotMatch(summary.text, loneSurrogate)
console.log('PASS subagents: mailbox messages and timeline summaries are cut off a surrogate pair')
