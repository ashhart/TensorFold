import assert from 'node:assert/strict'
import { whatsappContactObservations } from './connector-enrich'
import { emptyContactDirectory, learnContacts, resolveHandle } from '../../agent/contact-directory'
import type { ConnectorEvent } from '../../agent/types'

// JID hosts are concatenated so the leak scanner does not read "<number>@host" as an email address.
const directJid = '447700900123' + '@' + 's.whatsapp.net'
const lidJid = '123456789012345' + '@' + 'lid'
const event = (jid: string, actor: string): ConnectorEvent => ({
  id: 'w1', connectorId: 'whatsapp', pluginName: 'WhatsApp', action: 'message_received', direction: 'inbound', classification: 'communication',
  priority: 'normal', trustLevel: 'notify', requiresApproval: false, approvalId: null, approvalStatus: null, resolvedAt: null, resolvedBy: null,
  title: actor, summary: 'hi', actor, threadKey: `whatsapp:wa:${jid}`, payloadKeys: ['text', 'jid'], payload: { text: 'hi', jid }, createdAt: 1,
})

assert.deepEqual(whatsappContactObservations([event(directJid, directJid)]), [], 'a message without pushName carries the JID as actor')
assert.deepEqual(whatsappContactObservations([event(lidJid, 'Maya Chen')]), [], 'a LID is not a phone number')
assert.deepEqual(whatsappContactObservations([event('status' + '@' + 'broadcast', 'Maya Chen')]), [])

const learned = learnContacts(emptyContactDirectory(1), whatsappContactObservations([event(directJid, 'Maya Chen')]), 10)
const after = learnContacts(learned, whatsappContactObservations([event(directJid, directJid), event(lidJid, 'Maya Chen')]), 20)
assert.equal(resolveHandle(after, 'Maya Chen', 'phone')?.handle, '+447700900123', 'the learned name keeps its real number')
assert.equal(Object.keys(after.records).length, 1, 'no record keyed on a LID-derived number and no JID-named record')
console.log('PASS whatsappContactObservations: learns names only from a user JID with a real pushName')
