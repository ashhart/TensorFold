import assert from 'node:assert/strict'
import { discordEventFromMessage } from './discord-connector'
import type { DiscordReadResult } from './types'

const message = (text: string): DiscordReadResult => ({
  id: '111', sourceId: 'discord_1', sourceLabel: 'Server',
  channelId: '999', channelName: 'general', threadId: null, threadName: null,
  guildName: 'Server', senderId: '222', senderName: 'Sam', isBot: false,
  date: 2000, text, snippet: text, replyTo: null, threadKey: 'discord:discord_1:999', raw: {},
})
const lone = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/

const split = discordEventFromMessage(message(`${'a'.repeat(219)}\u{1F680} shipped`), 2000).summary
assert.doesNotMatch(split, lone)
assert.equal(split, 'a'.repeat(219))
const fits = discordEventFromMessage(message(`${'a'.repeat(218)}\u{1F680} shipped`), 2000).summary
assert.equal(fits, `${'a'.repeat(218)}\u{1F680}`)
const reply = discordEventFromMessage({ ...message(`${'b'.repeat(219)}\u{1F680}`), replyTo: '100', replyToAuthor: 'Ana', replyToText: 'ok' }, 2000)
assert.doesNotMatch(reply.summary, lone)
assert.match(reply.summary, /\nb{219}$/)
console.log('discord-connector: the event summary cut keeps emoji whole')
