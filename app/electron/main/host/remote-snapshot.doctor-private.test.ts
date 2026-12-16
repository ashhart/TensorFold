// Run: node electron/main/host/remote-snapshot.doctor-private.test.ts
import assert from 'node:assert/strict'
import { store } from '../state'
import { remoteControlDoctorSnapshot, remoteControlSnapshot } from './remote-snapshot'

store.settings = { remoteControl: { serverName: 'Host' }, providers: [] } as any
const thread = (id: string, patch: Record<string, unknown> = {}) => ({ id, title: id, kind: 'chat', cwd: '', workspace: null, providerId: 'p', model: 'm', createdAt: 1, updatedAt: 1, status: 'idle', apiMessages: [], timeline: [], ...patch })
store.threads = [thread('visible'), thread('google-private', { googleLocalOnly: true }), thread('incognito-private', { incognito: true })] as any
store.projects = []
store.rooms = []
store.tickets = []
store.automations = []
store.missions = []
store.jobs = []
store.connectorEvents = []
store.cliSessions = []

const runtime = { appVersion: '1', headless: false, activeThreadIds: ['visible', 'google-private'], activeRoomIds: [], activeMissionIds: [] }
assert.deepEqual(remoteControlSnapshot(runtime).threads.map(item => item.id), ['visible'], 'remote snapshots already hide Google-local chats')
const doctor = remoteControlDoctorSnapshot(runtime)
assert.equal(doctor.counts.threads, 1, 'the doctor count does not reveal Google-local chats that every remote snapshot hides')
assert.equal(doctor.counts.activeThreads, 1)
console.log('PASS remote doctor: Google-local chats stay out of the thread count, like incognito chats')
