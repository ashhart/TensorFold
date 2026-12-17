import assert from 'node:assert/strict'
import * as artifactPreview from '../../lib/artifact-preview'
import * as browserPreview from '../../lib/browser-preview'
import { find, harness, jsx, load, nodes, settle, text } from './reading-test-harness'

const TETRIS_HTML = [
  '<!DOCTYPE html>',
  '<html><head><title>Block Stacker</title></head>',
  '<body><canvas id="c" width="200" height="400"></canvas><script>console.log("ready")</script></body></html>',
].join('\n')

// 1. ArtifactPreviewModal (fallback srcDoc): strict sandbox, Reload key, Save/Copy HTML, tok/s pill, Escape.
{
  const hooks = harness()
  const copied: string[] = []
  const saved: Array<{ html: string; filename: string }> = []
  let closed = 0
  let clipResult: any = { ok: true }
  let saveResult = true

  const { ArtifactPreviewModal } = load('src/components/reading/ArtifactPreviewModal.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    'react-dom': { createPortal: (node: unknown) => node },
    '../../lib/artifact-preview': artifactPreview,
    '../../lib/icons': { Icon: 'icon' },
    '../../lib/ipc': { api: { writeClipboard: async (value: string) => { copied.push(value); return clipResult } } },
  })

  const artifact = artifactPreview.detectPreviewableArtifact({ code: TETRIS_HTML, language: 'html' })!
  const telemetry = { decodeTokensPerSecond: 142.3, prefillTokensPerSecond: 2400, completionTokens: 512, model: 'Qwen3-32B' }

  let currentTelemetry: artifactPreview.ArtifactPreviewTelemetry | null = telemetry
  const render = () => {
    const tree = hooks.render(() => ArtifactPreviewModal({
      artifact,
      telemetry: currentTelemetry,
      onClose: () => { closed++ },
      onSaveHtml: (html: string, filename: string) => { saved.push({ html, filename }); return saveResult },
    }))
    hooks.flush()
    return tree
  }

  let tree = render()
  const frame = (root: unknown) => find(root, (node) => node.type === 'iframe')
  const buttonByText = (root: unknown, label: string) => find(root, (node) => node.type === 'button' && text(node) === label)

  // Strict sandbox enforcement: allow-scripts ONLY, never allow-same-origin or other privilege escalations.
  const iframe0 = frame(tree)
  assert.ok(iframe0, 'Sandboxed iframe is rendered')
  assert.equal(iframe0.props.sandbox, 'allow-scripts')
  assert.equal(iframe0.props.sandbox.includes('allow-same-origin'), false, 'allow-same-origin must never be set')
  assert.equal(iframe0.props.sandbox.includes('allow-top-navigation'), false)
  assert.equal(iframe0.props.sandbox.includes('allow-popups'), false)
  assert.equal(iframe0.props.sandbox.includes('allow-forms'), false)
  assert.equal(iframe0.props.referrerPolicy, 'no-referrer')
  assert.equal(iframe0.props.allow, '')
  assert.match(String(iframe0.props.srcDoc), /Content-Security-Policy/)
  assert.equal(iframe0.key, '.$0')

  // Live tok/s pill renders with localized tooltip when decode speed is available.
  const speedPill = find(tree, (node) => node.props?.['data-testid'] === 'artifact-preview-speed')
  assert.ok(speedPill, 'Live tok/s pill is rendered')
  assert.equal(text(speedPill), '142 tok/s')
  assert.match(String(speedPill.props.title), /Decode: 142 tok\/s/)
  assert.match(String(speedPill.props.title), /Prefill: 2,400 tok\/s/)
  assert.match(String(speedPill.props.title), /Output: 512 tokens/)

  // Reload button increments the iframe key cleanly to remount the sandbox.
  buttonByText(tree, 'Reload').props.onClick()
  tree = render()
  assert.equal(frame(tree).key, '.$1', 'Reload increments iframe key to remount sandbox')
  buttonByText(tree, 'Reload').props.onClick()
  tree = render()
  assert.equal(frame(tree).key, '.$2', 'Second reload increments iframe key again')

  // Save HTML downloads standalone HTML with sanitized filename and announces status.
  buttonByText(tree, 'Save HTML…').props.onClick()
  tree = render()
  assert.equal(saved.length, 1)
  assert.equal(saved[0].filename, 'Block-Stacker.html')
  assert.equal(saved[0].html, TETRIS_HTML)
  assert.ok(buttonByText(tree, 'Saved'))
  assert.equal(text(find(tree, (node) => node.props?.role === 'status')), 'HTML saved.')

  saveResult = false
  buttonByText(tree, 'Saved').props.onClick()
  tree = render()
  assert.equal(text(find(tree, (node) => node.props?.role === 'status')), 'Save failed.')

  // Copy HTML copies standalone HTML to clipboard.
  buttonByText(tree, 'Copy HTML').props.onClick()
  await settle()
  tree = render()
  assert.equal(copied.at(-1), TETRIS_HTML)
  assert.ok(buttonByText(tree, 'Copied'))
  assert.equal(text(find(tree, (node) => node.props?.role === 'status')), 'HTML copied to clipboard.')

  clipResult = { ok: false }
  buttonByText(tree, 'Copied').props.onClick()
  await settle()
  tree = render()
  assert.equal(text(find(tree, (node) => node.props?.role === 'status')), 'Copy failed.')

  // Missing telemetry hides the tok/s pill cleanly.
  currentTelemetry = null
  tree = render()
  assert.equal(find(tree, (node) => node.props?.['data-testid'] === 'artifact-preview-speed'), undefined)

  // Escape dismisses modal unless an IME composition is active.
  const listeners = new Map<string, Set<(event: any) => void>>()
  const prevWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')
  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    value: {
      addEventListener(name: string, fn: (event: any) => void) {
        if (!listeners.has(name)) listeners.set(name, new Set())
        listeners.get(name)!.add(fn)
      },
      removeEventListener(name: string, fn: (event: any) => void) { listeners.get(name)?.delete(fn) },
    },
  })
  try {
    const escHooks = harness()
    let escClosed = 0
    const { ArtifactPreviewModal: EscModal } = load('src/components/reading/ArtifactPreviewModal.tsx', {
      react: escHooks.hooks,
      'react/jsx-runtime': jsx,
      'react-dom': { createPortal: (node: unknown) => node },
      '../../lib/artifact-preview': artifactPreview,
      '../../lib/icons': { Icon: 'icon' },
      '../../lib/ipc': { api: { writeClipboard: async () => ({ ok: true }) } },
    })
    escHooks.render(() => EscModal({ artifact, onClose: () => { escClosed++ } }))
    escHooks.flush()
    for (const fn of listeners.get('keydown') ?? []) fn({ key: 'Escape', isComposing: true, preventDefault() {} })
    assert.equal(escClosed, 0, 'IME composing Escape does not dismiss preview')
    for (const fn of listeners.get('keydown') ?? []) fn({ key: 'Escape', isComposing: false, keyCode: 27, preventDefault() {} })
    assert.equal(escClosed, 1, 'Escape dismisses preview modal')
    escHooks.cleanup()
  } finally {
    if (prevWindow) Object.defineProperty(globalThis, 'window', prevWindow)
    else Reflect.deleteProperty(globalThis, 'window')
  }

  // Fallback Canvas Preview title routes through localization hook.
  const canvasArtifact = artifactPreview.detectPreviewableArtifact({ code: '<canvas id="g"></canvas><script>run()</script>', language: 'html' })!
  const locHooks = harness()
  const { ArtifactPreviewModal: LocModal } = load('src/components/reading/ArtifactPreviewModal.tsx', {
    react: locHooks.hooks,
    'react/jsx-runtime': jsx,
    'react-dom': { createPortal: (node: unknown) => node },
    '../../lib/artifact-preview': artifactPreview,
    '../../lib/icons': { Icon: 'icon' },
    '../../lib/ipc': { api: { writeClipboard: async () => ({ ok: true }) } },
    '../../lib/preferences/useAuthoredText': { useAuthoredText: () => (s: string) => s === 'Canvas Preview' ? 'Vista previa de lienzo' : s },
  })
  const locTree = locHooks.render(() => LocModal({ artifact: canvasArtifact, onClose() {} }))
  assert.equal(text(find(locTree, (node) => node.type === 'h2')), 'Vista previa de lienzo')
  locHooks.cleanup()

  find(tree, (node) => node.type === 'button' && node.props['aria-label'] === 'Close preview').props.onClick()
  assert.equal(closed, 1)
  hooks.cleanup()
}

// 2. ArtifactPreviewModal (Electron protocol): loads tf-preview://sandbox/<token>, reloads, and releases.
{
  const hooks = harness()
  const token = 'b'.repeat(32)
  const expectedUrl = `tf-preview://sandbox/${token}`
  const released: string[] = []
  let sessionReply: any = { token, url: expectedUrl }

  const { ArtifactPreviewModal } = load('src/components/reading/ArtifactPreviewModal.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    'react-dom': { createPortal: (node: unknown) => node },
    '../../lib/artifact-preview': artifactPreview,
    '../../lib/icons': { Icon: 'icon' },
    '../../lib/ipc': {
      api: {
        writeClipboard: async () => ({ ok: true }),
        createArtifactPreview: async () => sessionReply,
        releaseArtifactPreview: async (t: string) => { released.push(t) },
      },
    },
  })

  const artifact = artifactPreview.detectPreviewableArtifact({ code: TETRIS_HTML, language: 'html' })!
  const render = () => {
    const tree = hooks.render(() => ArtifactPreviewModal({ artifact, onClose() {} }))
    hooks.flush()
    return tree
  }

  let tree = render()
  assert.equal(find(tree, (node) => node.type === 'iframe'), undefined, 'Waits for protocol session instead of flashing blocked srcdoc')
  await settle()
  tree = render()
  const iframe = find(tree, (node) => node.type === 'iframe')
  assert.ok(iframe, 'Protocol iframe mounted')
  assert.equal(iframe.props.sandbox, 'allow-scripts')
  assert.equal(iframe.props.src, expectedUrl)
  assert.equal(iframe.props.srcDoc, undefined)
  assert.equal(iframe.key, '.$0')

  find(tree, (node) => node.type === 'button' && text(node) === 'Reload').props.onClick()
  tree = render()
  assert.equal(find(tree, (node) => node.type === 'iframe').key, '.$1', 'Reload remounts protocol iframe cleanly')
  assert.equal(find(tree, (node) => node.type === 'iframe').props.src, expectedUrl)

  hooks.cleanup()
  assert.deepEqual(released, [token], 'Unmount releases main-process preview token')

  // Spoofed protocol URL is refused and falls back safely to hardened srcdoc.
  const spoofHooks = harness()
  sessionReply = { token, url: 'https://evil.example/payload.html' }
  const { ArtifactPreviewModal: SpoofModal } = load('src/components/reading/ArtifactPreviewModal.tsx', {
    react: spoofHooks.hooks,
    'react/jsx-runtime': jsx,
    'react-dom': { createPortal: (node: unknown) => node },
    '../../lib/artifact-preview': artifactPreview,
    '../../lib/icons': { Icon: 'icon' },
    '../../lib/ipc': {
      api: {
        writeClipboard: async () => ({ ok: true }),
        createArtifactPreview: async () => sessionReply,
        releaseArtifactPreview: async () => {},
      },
    },
  })
  spoofHooks.render(() => SpoofModal({ artifact, onClose() {} }))
  spoofHooks.flush()
  await settle()
  const spoofTree = spoofHooks.render(() => SpoofModal({ artifact, onClose() {} }))
  const fallbackFrame = find(spoofTree, (node) => node.type === 'iframe')
  assert.equal(fallbackFrame.props.src, undefined, 'Spoofed URL never enters iframe src')
  assert.match(String(fallbackFrame.props.srcDoc), /Content-Security-Policy/)
  spoofHooks.cleanup()
}

// 3. CodeBlock: Preview button shows only for HTML/Canvas/SVG artifacts and forwards live tok/s telemetry.
{
  const hooks = harness()
  let contextTelemetry: artifactPreview.ArtifactPreviewTelemetry | null = { decodeTokensPerSecond: 188.2 }
  const { CodeBlock } = load('src/components/reading/CodeBlock.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../lib/artifact-preview': artifactPreview,
    '../../lib/icons': { Icon: 'icon' },
    '../../lib/ipc': { api: { writeClipboard: async () => ({ ok: true }) } },
    '../../lib/highlight': { highlight: (code: string) => code },
    './ArtifactPreviewModal': { ArtifactPreviewModal: 'artifact-preview-modal' },
    './artifact-telemetry': { useArtifactTelemetry: () => contextTelemetry },
  })

  let tree = hooks.render(() => CodeBlock({ code: '<div class="card">Hello</div>', language: 'html' }))
  assert.equal(find(tree, (node) => node.type === 'button' && text(node) === 'Preview'), undefined)

  tree = hooks.render(() => CodeBlock({ code: TETRIS_HTML, language: 'html' }))
  const previewBtn = find(tree, (node) => node.type === 'button' && text(node) === 'Preview')
  assert.ok(previewBtn)
  previewBtn.props.onClick()
  tree = hooks.render(() => CodeBlock({ code: TETRIS_HTML, language: 'html' }))
  const modal = find(tree, (node) => node.type === 'artifact-preview-modal')
  assert.ok(modal)
  assert.equal(modal.props.artifact.title, 'Block Stacker')
  assert.equal(modal.props.telemetry.decodeTokensPerSecond, 188.2)
  modal.props.onClose()
  tree = hooks.render(() => CodeBlock({ code: TETRIS_HTML, language: 'html' }))
  assert.equal(find(tree, (node) => node.type === 'artifact-preview-modal'), undefined)
  contextTelemetry = null
  hooks.cleanup()
}

// 4. ArtifactsSection: shows Preview button, matches exact provenance turn, never borrows another turn's speed.
{
  const hooks = harness()
  const htmlTurn1 = {
    id: 'art-t1',
    title: 'tetris.html',
    kind: 'file',
    path: '/workspace/tetris.html',
    inlineText: null,
    inlineTruncated: false,
    mimeType: 'text/html',
    sizeBytes: TETRIS_HTML.length,
    redaction: 'unredacted',
    provenance: { threadId: 't1', turn: 1 },
  }
  const htmlTurn2 = {
    id: 'art-t2',
    title: 'snake.html',
    kind: 'file',
    path: '/workspace/snake.html',
    inlineText: null,
    inlineTruncated: false,
    mimeType: 'text/html',
    sizeBytes: TETRIS_HTML.length,
    redaction: 'unredacted',
    provenance: { threadId: 't1', turn: 2 },
  }
  const textArtifact = {
    id: 'art-txt',
    title: 'summary.md',
    kind: 'document',
    path: '/workspace/summary.md',
    inlineText: '# Summary',
    inlineTruncated: false,
    mimeType: 'text/markdown',
    sizeBytes: 9,
    redaction: 'not_required',
    provenance: { threadId: 't1', turn: 1 },
  }
  const thread: any = {
    id: 't1',
    updatedAt: 1,
    timeline: [
      { id: 'u1', kind: 'user', text: 'Create tetris.html' },
      { id: 'a1', kind: 'assistant', text: 'Saved without stats.' },
      { id: 'u2', kind: 'user', text: 'Create snake.html' },
      { id: 'a2', kind: 'assistant', text: 'Saved.', stats: { model: 'M', providerId: 'tensorfold', modelCalls: 1, toolCalls: 1, decodeTokensPerSecond: 205.7 } },
    ],
  }
  const api = {
    listArtifacts: async () => [htmlTurn1, htmlTurn2, textArtifact],
    previewArtifact: async () => ({ meta: 'file', excerpt: TETRIS_HTML, truncated: false }),
    exportArtifact: async () => ({ artifact: htmlTurn1, content: TETRIS_HTML }),
    redactArtifact: async () => {},
  }
  const { ArtifactsSection } = load('src/components/thread-panel/ArtifactsSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../lib/artifact-preview': artifactPreview,
    '../../lib/icons': { Icon: 'icon' },
    '../../lib/ipc': { api },
    '../reading/ArtifactPreviewModal': { ArtifactPreviewModal: 'artifact-preview-modal' },
    './primitives': { PanelSection: 'panel-section' },
  })
  const render = () => { const tree = hooks.render(() => ArtifactsSection({ thread })); hooks.flush(); return tree }
  render()
  await settle()
  let tree = render()
  const previewButtons = nodes(tree).filter((node) => node.type === 'button' && text(node) === 'Preview')
  assert.equal(previewButtons.length, 2, 'Only HTML/SVG artifacts get a live Preview button')

  // Turn 1 artifact has no stats: modal telemetry must be null (never Turn 2's 205.7 tok/s).
  previewButtons[0].props.onClick()
  await settle()
  tree = render()
  let modal = find(tree, (node) => node.type === 'artifact-preview-modal')
  assert.ok(modal)
  assert.equal(modal.props.artifact.title, 'tetris.html')
  assert.equal(modal.props.telemetry, null, 'Missing turn 1 stats never fall back to turn 2')

  // Turn 2 artifact has measured stats: modal telemetry carries 205.7 tok/s.
  previewButtons[1].props.onClick()
  await settle()
  tree = render()
  modal = find(tree, (node) => node.type === 'artifact-preview-modal')
  assert.ok(modal)
  assert.equal(modal.props.artifact.title, 'snake.html')
  assert.equal(modal.props.telemetry.decodeTokensPerSecond, 205.7)
  hooks.cleanup()
}

// 5. Preview pane: shows Live preview banner + tok/s pill when thread has a previewable HTML artifact.
{
  const hooks = harness()
  const state = {
    view: { name: 'thread', id: 't-game' },
    threads: [{
      id: 't-game',
      cwd: '',
      updatedAt: 1,
      timeline: [{
        id: 'a1',
        kind: 'assistant',
        text: `Play:\n\`\`\`html\n${TETRIS_HTML}\n\`\`\``,
        stats: { model: 'M', providerId: 'tensorfold', modelCalls: 1, toolCalls: 0, decodeTokensPerSecond: 164.1 },
      }],
    }],
  }
  const { Preview } = load('src/components/Preview.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../lib/icons': { Icon: 'icon' },
    '../lib/ipc': { api: {} },
    '../lib/store': { useStore: (select: (input: typeof state) => unknown) => select(state) },
    '../lib/browser-preview': browserPreview,
    '../lib/artifact-preview': artifactPreview,
    './reading/ArtifactPreviewModal': { ArtifactPreviewModal: 'artifact-preview-modal' },
  })
  const render = () => { const tree = hooks.render(() => Preview({ onClose() {} })); hooks.flush(); return tree }
  let tree = render()
  assert.match(text(tree), /Block Stacker/)
  assert.match(text(tree), /164 tok\/s/)
  find(tree, (node) => node.type === 'button' && text(node) === 'Live preview').props.onClick()
  tree = render()
  const modal = find(tree, (node) => node.type === 'artifact-preview-modal')
  assert.ok(modal)
  assert.equal(modal.props.telemetry.decodeTokensPerSecond, 164.1)
  hooks.cleanup()
}

console.log('Sandboxed artifact preview modal (protocol + fallback), CodeBlock, ArtifactsSection, and Preview tests passed.')
