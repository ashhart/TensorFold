import assert from 'node:assert/strict'
import test from 'node:test'
import { validateComposerDraftScope, validateDraftAttachmentReferences } from '../shared/composer-drafts'

test('draft surfaces require primitive enum strings before the home-scope check', () => {
  const scope = { surface: 'home', conversationId: null, hostId: null, incognito: false }
  assert.deepEqual(validateComposerDraftScope(scope), scope)
  for (const surface of [['chat'], ['assistant'], ['home']]) {
    assert.throws(() => validateComposerDraftScope({ ...scope, surface }), /Invalid draft scope/)
  }
  assert.throws(() => validateComposerDraftScope({ ...scope, surface: ['home'], conversationId: 'thread' }))
  assert.throws(() => validateComposerDraftScope({ ...scope, conversationId: 'thread' }), /Home drafts/)
})

test('attachment kinds reject arrays while preserving image and document references', () => {
  const attachment = { id: 'file', name: 'sample.txt', kind: 'document', mime: 'text/plain', status: 'needs-reselection' }
  for (const kind of [['image'], ['document']]) {
    assert.throws(() => validateDraftAttachmentReferences([{ ...attachment, kind }]), /Invalid draft attachment/)
  }
  for (const kind of ['image', 'document']) {
    assert.deepEqual(validateDraftAttachmentReferences([{ ...attachment, kind }]), [{ ...attachment, kind }])
  }
})
