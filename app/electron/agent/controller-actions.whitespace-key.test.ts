import assert from 'node:assert/strict'
import { controllerActionScript, normalizeControllerActionInput } from './controller-actions'

const own = { ownAppName: 'TensorFold Studio' }

const space = normalizeControllerActionInput({ action: 'keystroke', appName: 'Finder', keystroke: ' ', modifiers: ['command'] }, own)
assert.equal(space.keystroke, ' ')
assert.match(controllerActionScript(space), /keystroke " " using \{command down\}/)

const tab = normalizeControllerActionInput({ action: 'keystroke', appName: 'Safari', keystroke: '\t', modifiers: 'shift' }, own)
assert.equal(tab.keystroke, '\t')
assert.match(controllerActionScript(tab), /keystroke "\t" using \{shift down\}/)

assert.equal(normalizeControllerActionInput({ action: 'keystroke', appName: 'Notes', keystroke: ' hi\n there ' }, own).keystroke, 'hi there')
for (const keystroke of ['', '   ', '\n']) {
  assert.throws(() => normalizeControllerActionInput({ action: 'keystroke', appName: 'Notes', keystroke }, own), /keystroke requires/)
}
console.log('controller-actions whitespace keys: ok')
