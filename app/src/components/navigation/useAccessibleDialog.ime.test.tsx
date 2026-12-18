import assert from 'node:assert/strict'
import { harness, load } from '../reading/reading-test-harness'
import { installFixtureDom } from './accessibility-fixture'

const dom = installFixtureDom()
const hooks = harness()
hooks.hooks.useLayoutEffect = hooks.hooks.useEffect
const { useAccessibleDialog } = load('src/components/navigation/useAccessibleDialog.ts', { react: hooks.hooks })
const dialog = dom.element('div'); dialog.attrs.role = 'dialog'
const field = dom.element('input'), action = dom.element('button')
dialog.append(field, action); dom.body.append(dialog)
let closes = 0
const dialogRef = { current: dialog }
hooks.render(() => useAccessibleDialog({ open: true, onClose: () => { closes++ }, dialogRef })); hooks.flush()
assert.equal(dom.doc.activeElement, field, 'The dialog takes focus when it opens')

const composing = dom.key('Escape', { isComposing: true })
assert.equal(closes, 0, 'Escape that dismisses an IME candidate list keeps the dialog open')
assert.equal(composing.prevented, false, 'The IME still receives its Escape')
const legacy = dom.key('Escape', { keyCode: 229 })
assert.equal(closes, 0, 'A 229 composition key keeps the dialog open')
assert.equal(legacy.prevented, false)
assert.equal(dom.root.inert, true, 'The background stays inert while composing')

const tab = dom.key('Tab')
assert.equal(tab.prevented, true, 'Tab stays trapped in the dialog')
assert.equal(dom.doc.activeElement, action)
const escape = dom.key('Escape', { isComposing: false, keyCode: 27 })
assert.equal(closes, 1, 'Escape outside composition closes the dialog')
assert.equal(escape.prevented, true)

hooks.cleanup()
assert.equal(dom.root.inert, false, 'Closing restores the background')
assert.equal(dom.listeners.filter((entry) => entry.name === 'keydown').length, 0)
dom.restore()
console.log('Dialogs leave Escape to an active IME composition')
