import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import { emailDraftEvent } from './email-connector'
import { executeTool } from './tools'
import { makeEmailSettings } from './tools-test-fixtures'
import type { EmailDraftInput } from './types'

const { root, settings } = await makeEmailSettings()
try {
  const listed = await executeTool('email_summary', { limit: 5 }, { cwd: root, emailSettings: settings })
  const itemId = listed.sources?.[0]?.itemId
  assert.ok(itemId, listed.output)
  const drafts: EmailDraftInput[] = []
  const compose = await executeTool('email_compose', { mode: 'send', to: 'maya@example.test', subject: 'Re: Renewal question', body: 'Confirmed.', inReplyTo: itemId }, {
    cwd: root,
    emailSettings: settings,
    recordEmailDraft: async (input, sources = []) => { drafts.push({ ...input }); return emailDraftEvent(input, 123, sources) },
  })
  assert.equal(compose.ok, true, compose.output)
  assert.equal(drafts[0].inReplyTo, 'one@example.test', 'the reply header names the original Message-ID, not the connector item id')
  assert.equal(drafts[0].threadKey, `email:${itemId}`)
} finally {
  await fs.rm(root, { recursive: true, force: true })
}
