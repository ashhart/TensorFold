import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import os from 'node:os'
import { makeWhatsAppBridgeSource, startWhatsAppBridge, stopAllWhatsAppBridges } from './whatsapp-bridge.ts'
import type { ConnectorEvent } from './types'

const contact = ['15551230001', 's.whatsapp.net'].join('@')
const source = { ...makeWhatsAppBridgeSource('Disappearing chat fixture'), allowedChatJids: [contact] }
const sockets: any[] = []
const events: ConnectorEvent[] = []
const B = {
  makeWASocket: () => {
    const socket = { ev: new EventEmitter(), end() {}, user: { id: ['15551230000:1', 's.whatsapp.net'].join('@') } }
    sockets.push(socket)
    return socket
  },
  fetchLatestBaileysVersion: async () => ({ version: [2, 0, 0] }),
  DisconnectReason: { loggedOut: 401 },
  downloadMediaMessage: async () => { throw new Error('Fixture does not download bytes') },
}
const auth = async () => ({ state: { creds: { registered: true } }, saveCreds: async () => {}, credentialUpdatedAt: () => null })

try {
  await startWhatsAppBridge(source, os.tmpdir(), () => {}, (event) => events.push(event), () => {}, auth as any, { loadBaileys: async () => B as any, getSource: () => source })
  sockets[0].ev.emit('connection.update', { connection: 'open' })
  // Text in a chat with disappearing messages on arrives inside ephemeralMessage and is still ingested.
  sockets[0].ev.emit('messages.upsert', { type: 'notify', messages: [
    { key: { remoteJid: contact, id: 'eph-plain', fromMe: false }, message: { ephemeralMessage: { message: { conversation: 'See you at 6' } } }, messageTimestamp: 1000 },
    { key: { remoteJid: contact, id: 'eph-reply', fromMe: false }, message: { ephemeralMessage: { message: { extendedTextMessage: { text: 'Bring the keys' } } } }, messageTimestamp: 1001 },
    { key: { remoteJid: contact, id: 'plain', fromMe: false }, message: { conversation: 'Unwrapped text' }, messageTimestamp: 1002 },
  ] })
  assert.deepEqual(events.map((event) => event.payload?.text), ['See you at 6', 'Bring the keys', 'Unwrapped text'])
  console.log('whatsapp-bridge: text in disappearing-message chats is ingested')
} finally {
  stopAllWhatsAppBridges()
}
