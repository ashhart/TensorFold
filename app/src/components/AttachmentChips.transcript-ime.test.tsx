import assert from 'node:assert/strict'
import * as attachmentHelpers from '../lib/attachments'
import { find, harness, jsx, load } from './reading/reading-test-harness'

const originalDocument = Object.getOwnPropertyDescriptor(globalThis, 'document')
const listeners = new Map<string, (event: any) => void>()
Object.defineProperty(globalThis, 'document', { configurable: true, value: {
  body: {}, activeElement: null, addEventListener: (name: string, callback: any) => listeners.set(name, callback),
  removeEventListener: (name: string, callback: any) => { if (listeners.get(name) === callback) listeners.delete(name) },
} })

try {
  const hooks = harness()
  const { AttachmentTextReview } = load('src/components/AttachmentChips.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node },
    '../lib/icons': { Icon: 'icon' }, '../lib/attachments': attachmentHelpers,
  })
  const attachment = { id: 'scan', kind: 'image', name: 'scan.png', mime: 'image/png', status: 'ready', extraction: { text: 'OCR line', processedPages: 1, pageCount: 1 } }
  let cancels = 0
  const render = () => { const tree = hooks.render(() => AttachmentTextReview({ attachment, onAccept() {}, onCancel: () => { cancels++ } })); hooks.flush(); return tree }
  const transcript = () => find(render(), (node) => node.type === 'textarea')
  const escape = (extra: Record<string, unknown>) => {
    const seen = { prevented: false, stopped: false }
    listeners.get('keydown')!({ key: 'Escape', preventDefault() { seen.prevented = true }, stopPropagation() { seen.stopped = true }, ...extra })
    return seen
  }
  transcript().props.onChange({ target: { value: 'OCR line corrected 日本' } })
  assert.deepEqual(escape({ isComposing: true }), { prevented: false, stopped: false }, 'Composing Escape reaches the IME')
  assert.equal(cancels, 0, 'Escape that cancels an IME candidate keeps the review dialog open')
  assert.deepEqual(escape({ isComposing: false, keyCode: 229 }), { prevented: false, stopped: false })
  assert.equal(cancels, 0, 'Escape with the legacy IME key code keeps the review dialog open')
  assert.equal(transcript().props.value, 'OCR line corrected 日本', 'The edited transcript is kept')
  assert.deepEqual(escape({ isComposing: false, keyCode: 27 }), { prevented: true, stopped: true })
  assert.equal(cancels, 1, 'Ordinary Escape still cancels the review')
  hooks.cleanup()
  assert.equal(listeners.size, 0)
} finally {
  if (originalDocument) Object.defineProperty(globalThis, 'document', originalDocument)
  else delete (globalThis as any).document
}
console.log('The transcript review stays open while Escape cancels IME composition.')
