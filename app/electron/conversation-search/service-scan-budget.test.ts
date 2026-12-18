import assert from 'node:assert/strict'
import type { Thread } from '../agent/types'
import { conversationSearchMatchIsCurrent, createConversationSearchService, validateConversationSearchRequest } from './service'
import { registerConversationSearchIpc } from './ipc'

const item = (id: string, text: string) => ({ id, kind: 'assistant' as const, text })
const thread = (id: string, updatedAt: number, timeline: ReturnType<typeof item>[]): Thread =>
  ({ id, title: '', kind: 'chat', cwd: '', providerId: null, model: null, status: 'idle', createdAt: 1, updatedAt, apiMessages: [], timeline } as unknown as Thread)

// 1,999,970 scanned characters leave 30 of the 2,000,000 budget, so the next message is scanned only partly.
const filler = thread('filler', 2, [...Array.from({ length: 15 }, (_, index) => item(`f${index}`, 'z'.repeat(125_000))), item('f15', 'z'.repeat(124_970))])
const boundaryText = 'the needle is here ' + 'and more words follow '.repeat(40)
const boundary = thread('boundary', 1, [item('n1', boundaryText)])
const live = [filler, boundary]

const raw = { scope: 'all' as const, query: 'needle' }

// IPC revalidates every match after authorization; an unchanged conversation must not read as changed.
const handlers = new Map<string, (...args: any[]) => Promise<any>>()
registerConversationSearchIpc({ handle: (channel, listener) => handlers.set(channel, listener as any), authorize: () => undefined, getProfileKey: () => 'profile', getThreads: () => live })
const viaIpc = await handlers.get('conversation:search')!({ sender: {} }, raw)
assert.deepEqual(viaIpc.matches.map((entry: { itemId: string }) => entry.itemId), ['n1'])

const result = await createConversationSearchService({ getThreads: () => live }).conversationSearch(raw)
assert.equal(result.truncated, true, 'the scan budget was reached')
assert.deepEqual(result.matches.map((match) => match.itemId), ['n1'], 'the needle in the scanned prefix is still found')
const [match] = result.matches
assert.ok(match.excerpt.endsWith('…'), 'the excerpt shows that the message continues past the scanned prefix')
assert.ok(boundaryText.startsWith(match.excerpt.slice(0, -1)))
assert.deepEqual(match.highlights, [{ start: 4, end: 10 }])
assert.equal(conversationSearchMatchIsCurrent(match, validateConversationSearchRequest(raw), live), true, 'an unchanged match revalidates')

// A real change to the matched message still invalidates the earlier match.
boundary.timeline[0].text = boundaryText.replace('the needle', 'a needle')
assert.equal(conversationSearchMatchIsCurrent(match, validateConversationSearchRequest(raw), live), false)

console.log('A match in a partly scanned message keeps an excerpt that revalidates through conversation search IPC')
