import assert from 'node:assert/strict'
import { jsx, load, settle } from '../reading/reading-test-harness'

const created: any[] = [], views: any[] = [], busy: boolean[] = [], cleared: string[] = []
let answer = { resolve: () => {}, reject: (_error: Error) => {} }
const store = { setState: () => {}, getState: () => ({ setNotice: () => {}, notice: null }) }
const { useComposerSubmit } = load('src/components/composer/useComposerSubmit.tsx', {
  'react/jsx-runtime': jsx, '../../lib/queued-followups': {}, '../../lib/composer-keyboard': {}, '../../lib/preferences/display': {},
  '../../lib/store': { useStore: store }, '../../lib/store/slices/uiSlice': {}, '../../lib/format': { basename: (value: string) => value.split('/').pop(), shortPath: (value: string) => value }, '../../lib/icons': {}, '../ui': {},
  '../../lib/attachments': { isAttachmentReady: () => true }, '../../lib/desktop-drafts': {}, '../../lib/capabilities': { BUILTIN_CAPABILITIES: [] },
  './SteerQueueList': {}, './TaskStarters': { TASK_STARTERS: [] }, './ComposerOverflowMenu': {}, './useComposerState': {}, './useComposerWorkspace': {},
  '../../lib/ipc': { api: { createMission: (input: any) => { created.push(input); return new Promise<void>((resolve, reject) => { answer = { resolve, reject } }) } } },
})
const submittingRef = { current: false }
const composer = (text: string) => useComposerSubmit({
  mode: 'home', text, attachments: [], quotes: [], commands: [], skills: [], quoteEditingRef: { current: false }, submittingRef,
  setSubmitting: (value: boolean) => { busy.push(value) }, currentModelFit: { disabledReason: null }, recoveryBlocked: false, botBlocked: false,
  readiness: null, provider: { id: 'tensorfold', models: ['example/model-a'] }, model: 'example/model-a', providerAccountId: null,
  homeProject: null, workCwd: '/work/project', cwd: '/work/project', taRef: { current: null }, setView: (view: any) => { views.push(view) },
  draft: { ready: true, capture: () => text, clearAccepted: async (token: string) => { cleared.push(token); return true } },
})

const first = composer('/mission Fix the flaky test')
first.submit(); await settle(); first.submit(); composer('/mission Fix the flaky test').submit(); await settle()
assert.equal(created.length, 1, 'Pressing Send again while the mission is being created does not create a second mission')
assert.equal(submittingRef.current, true, 'The composer reports a submission in progress while the mission is created')
assert.deepEqual(busy, [true], 'Send is disabled while the mission is created')
answer.resolve(); await settle()
assert.deepEqual(cleared, ['/mission Fix the flaky test'], 'The accepted mission clears its draft once')
assert.deepEqual(views, [{ name: 'commandCentre' }], 'The Command Centre opens once for the created mission')
assert.equal(submittingRef.current, false, 'The composer is ready again after the mission was created')
assert.deepEqual(busy, [true, false])

composer('/mission Write release notes').submit(); await settle()
assert.equal(created.length, 2, 'A later mission can be started after the first one finished')
answer.reject(new Error('Synthetic mission refusal')); await settle()
assert.equal(submittingRef.current, false, 'A refused mission does not leave the composer stuck as submitting')
assert.deepEqual(busy, [true, false, true, false]); assert.equal(cleared.length, 1, 'A refused mission keeps its draft')
composer('/mission Write release notes').submit(); await settle()
assert.equal(created.length, 3, 'The refused mission can be retried')
assert.deepEqual(created[2], { title: 'Write release notes', objective: 'Write release notes', projectId: null, cwd: '/work/project', providerId: 'tensorfold', providerAccountId: null, model: 'example/model-a' })
console.log('PASS a /mission command creates one mission per send')
