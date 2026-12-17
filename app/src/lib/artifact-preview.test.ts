import assert from 'node:assert/strict'
import katex from 'katex'
import {
  ARTIFACT_PREVIEW_CSP,
  ARTIFACT_PREVIEW_SANDBOX,
  MAX_ARTIFACT_PREVIEW_CHARS,
  buildSandboxedPreviewDocument,
  buildStandaloneHtmlFile,
  detectPreviewableArtifact,
  formatCountNumber,
  formatSpeedNumber,
  formatSpeedPill,
  isArtifactPreviewUrl,
  isPreviewableArtifactRecord,
  latestPreviewableArtifactFromTimeline,
  sanitizeHtmlFilename,
  saveHtmlBlob,
  telemetryFromStats,
  telemetryFromTimeline,
  toTrustedPreviewSrcDoc,
} from './artifact-preview'
import { installDefaultTrustedTypesPolicy } from './trusted-types'
import { renderSafeMathHtml } from '../components/reading/safe-math'

// Sandbox attribute is strictly allow-scripts only.
assert.equal(ARTIFACT_PREVIEW_SANDBOX, 'allow-scripts')
assert.doesNotMatch(ARTIFACT_PREVIEW_SANDBOX, /allow-same-origin|allow-top-navigation|allow-popups|allow-forms|allow-modals/)

// Preview protocol URL validator accepts only exact 32-hex tf-preview://sandbox/<token> URLs.
assert.equal(isArtifactPreviewUrl('tf-preview://sandbox/' + 'a'.repeat(32)), true)
for (const bad of [
  'tf-preview://evil/' + 'a'.repeat(32),
  'tf-preview://sandbox/' + 'a'.repeat(31),
  'tf-preview://sandbox/' + 'A'.repeat(32),
  'tf-preview://sandbox/' + 'a'.repeat(32) + '?q=1',
  'tf-preview://sandbox/' + 'a'.repeat(32) + '#hash',
  'tf-preview://user@sandbox/' + 'a'.repeat(32),
  'tf-preview://sandbox:8080/' + 'a'.repeat(32),
  'tf-preview://sandbox/nested/' + 'a'.repeat(32),
  'file:///tmp/index.html',
  'javascript:alert(1)',
  'http://127.0.0.1:5173/',
]) {
  assert.equal(isArtifactPreviewUrl(bad), false, `Must reject preview URL: ${bad}`)
}

// Positive detection: full HTML Canvas app, hinted & unhinted Canvas snippets, SVG, and untagged docs.
const tetrisHtml = [
  '<!DOCTYPE html>',
  '<html lang="en">',
  '<head><title>Neon Tetris</title><base href="https://evil.example/"></head>',
  '<body><canvas id="board" width="240" height="480"></canvas>',
  '<script>const ctx = document.getElementById("board").getContext("2d");</script>',
  '</body></html>',
].join('\n')

const detectedTetris = detectPreviewableArtifact({ code: tetrisHtml, language: 'html' })
assert.ok(detectedTetris, 'Full HTML canvas game is detected')
assert.equal(detectedTetris.kind, 'html')
assert.equal(detectedTetris.title, 'Neon Tetris')
assert.equal(detectedTetris.titleKey, undefined)
assert.equal(detectedTetris.filename, 'Neon-Tetris.html')
assert.match(detectedTetris.srcDoc, /<meta http-equiv="Content-Security-Policy" content="[^"]*default-src 'none'/)
assert.doesNotMatch(detectedTetris.srcDoc, /<base\b/i)
assert.ok(detectedTetris.srcDoc.indexOf('Content-Security-Policy') < detectedTetris.srcDoc.indexOf('<script>'))

// WHATWG HTML5 parser edge cases: comments, PI, CDATA, quotes, script escaped/self-closing, Unicode, EOF tags.
{
  // Abrupt empty comments (<!-->, <!--->) and --!> close before <base>.
  for (const probe of [
    '<!--><base href="https://evil.example/"><html><body><canvas></canvas></body></html>',
    '<!---><base href="https://evil.example/"><html><body><canvas></canvas></body></html>',
    '<!-- ok --!><base href="https://evil.example/"><html><body><canvas></canvas></body></html>',
  ]) {
    const out = buildSandboxedPreviewDocument(probe, 'html')
    assert.doesNotMatch(out, /evil\.example|<base\b/i, `Abrupt/bang comment must not shield <base>: ${probe}`)
  }

  // HTML bogus PI `<?pi>` ends at first `>`, so following <base> is stripped.
  const piOut = buildSandboxedPreviewDocument('<?pi><base href="https://evil.example/"><canvas></canvas>', 'html')
  assert.doesNotMatch(piOut, /evil\.example|<base\b/i)

  // In HTML content, `<![CDATA[...` is a bogus comment ending at first `>`, exposing following <base>.
  const htmlCdataOut = buildSandboxedPreviewDocument('<![CDATA[x><base href="https://evil.example/">]]><canvas></canvas>', 'html')
  assert.doesNotMatch(htmlCdataOut, /evil\.example|<base\b/i)

  // Quotes in attribute names or unquoted values never open quoted attribute value state.
  for (const probe of [
    '<div a"b><base href="https://evil.example/"><canvas></canvas></div>',
    '<div x=foo"bar><base href="https://evil.example/"><canvas></canvas></div>',
  ]) {
    const out = buildSandboxedPreviewDocument(probe, 'html')
    assert.doesNotMatch(out, /evil\.example|<base\b/i, `Non-quoted attribute quote must not swallow <base>: ${probe}`)
  }

  // Quoted `>` after `=` stays inside the attribute and does not split the tag.
  const quotedGt = '<html data-a=">"><head data-b=">"><script>draw()</script></head></html>'
  const outGt = buildSandboxedPreviewDocument(quotedGt, 'html')
  assert.ok(outGt.includes('<head data-b=">"><meta charset="utf-8">'))
  assert.ok(outGt.indexOf('Content-Security-Policy') < outGt.indexOf('<script>draw()'))

  // HTML `<script/>` is NOT self-closing; text inside stays rawtext while post-</script> <base> is stripped.
  const scriptSlash = '<!DOCTYPE html><html><body><script/><base href="https://inside.example/"></script><base href="https://evil.example/"></body></html>'
  const outSlash = buildSandboxedPreviewDocument(scriptSlash, 'html')
  assert.ok(outSlash.includes('<script/><base href="https://inside.example/"></script>'))
  assert.doesNotMatch(outSlash, /evil\.example/i)

  // WHATWG script data escaped, double-escaped, and abrupt <!-->/<!---> exits match browser parsing.
  const doubleEsc = '<!DOCTYPE html><html><body><script><!-- <script></script><base href="https://kept.example/"> --></script><base href="https://evil.example/"></body></html>'
  const outDouble = buildSandboxedPreviewDocument(doubleEsc, 'html')
  assert.ok(outDouble.includes('https://kept.example/'))
  assert.doesNotMatch(outDouble, /evil\.example/i)
  for (const abrupt of [
    '<script><!--><script></script><base href="https://evil.example/">',
    '<script><!---><script></script><base href="https://evil.example/">',
  ]) {
    assert.doesNotMatch(buildSandboxedPreviewDocument(abrupt, 'html'), /evil\.example|<base\b/i)
  }

  // Unicode U+0130 (`İ`) before `</script>` never shifts UTF-16 offsets (ASCII-only case folding).
  const unicodeScript = '<!DOCTYPE html><html><body><script>const label = "İİİİ";</script><base href="https://evil.example/"></body></html>'
  const outUni = buildSandboxedPreviewDocument(unicodeScript, 'html')
  assert.ok(outUni.includes('const label = "İİİİ";'))
  assert.doesNotMatch(outUni, /evil\.example|<base\b/i)

  // Unclosed EOF `<head ` or `<html ` (`complete: false`) is never used as an insertion point.
  for (const broken of ['<head data-x="1', '<html lang="en', '<!DOCTYPE html']) {
    const out = buildSandboxedPreviewDocument(broken, 'html')
    assert.ok(out.startsWith('<!DOCTYPE html><html><head><meta charset="utf-8">'), `Unclosed EOF tag wrapped cleanly: ${broken}`)
  }

  // Quoted DOCTYPE with `>` closes per HTML5 spec and still strips following <base>.
  const quotedDoctype = '<!DOCTYPE html PUBLIC "a>b"><base href="https://evil.example/"><canvas></canvas>'
  assert.doesNotMatch(buildSandboxedPreviewDocument(quotedDoctype, 'html'), /evil\.example|<base\b/i)

  // Commented fake <head> and late <head> after <script> never push CSP after scripts.
  const commentedHead = '<!-- <head><title>Fake</title></head> --><script>boot()</script><head></head>'
  const outCommentHead = buildSandboxedPreviewDocument(commentedHead, 'html')
  assert.ok(outCommentHead.indexOf('Content-Security-Policy') < outCommentHead.indexOf('<script>boot()'))
  const lateHead = '<html><script>first()</script><head><title>Late</title></head></html>'
  const outLate = buildSandboxedPreviewDocument(lateHead, 'html')
  assert.ok(outLate.indexOf('Content-Security-Policy') < outLate.indexOf('<script>first()'))

  // SVG keeps foreign CDATA while stripping <base> across foreignObject, title, script/style, and breakouts.
  const svgMixed = '<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><style><![CDATA[.a{fill:red}]]></style><foreignObject><base href="https://evil.example/"></foreignObject><title><base href="https://evil2.example/">Art</title><circle r="4"/></svg>'
  const outSvg = buildSandboxedPreviewDocument(svgMixed, 'svg')
  assert.ok(outSvg.includes('<![CDATA[.a{fill:red}]]>'))
  assert.doesNotMatch(outSvg, /evil\.example|evil2\.example|<base\b|<\?xml/i)
  for (const svgBreakout of [
    '<svg><script><div><base href="https://evil.example/"></script></svg>',
    '<svg><style><div><base href="https://evil.example/"></style></svg>',
    '<svg><div><![CDATA[x><base href="https://evil.example/">]]></svg>',
    '</1 <head>><script>first()</script><base href="https://evil.example/">',
  ]) {
    const out = buildSandboxedPreviewDocument(svgBreakout, 'html')
    assert.doesNotMatch(out, /evil\.example|<base\b/i)
  }
  const bogusEndHead = buildSandboxedPreviewDocument('</1 <head>><script>boot()</script>', 'html')
  assert.ok(bogusEndHead.indexOf('Content-Security-Policy') < bogusEndHead.indexOf('<script>boot()'))

  // MathML text integration points, annotation-xml encoding, <font> breakouts, and </br>/</p> end-tag breakouts.
  for (const probe of [
    '<math><mi><![CDATA[x><base href="https://evil.example/">]]></mi></math>',
    '<math><mo><base href="https://evil.example/"></mo></math>',
    '<math><mn><base href="https://evil.example/"></mn></math>',
    '<math><ms><base href="https://evil.example/"></ms></math>',
    '<math><mtext><base href="https://evil.example/"></mtext></math>',
    '<math><annotation-xml encoding="text/html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml ENCODING="APPLICATION/XHTML+XML"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&#x2f;html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="&#X74;ext/html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="&#X74&#x65&#120&#116/html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&#x2Fhtml"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&#47html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="&#x0000074;ext/html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&sol;html"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="application&sol;xhtml&plus;xml"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="application&#x2Fxhtml&#43xml"><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding=text&#x2Fhtml><![CDATA[x><base href="https://evil.example/">]]></annotation-xml></math>',
    '<svg><foreignObject><![CDATA[x><base href="https://evil.example/">]]></foreignObject></svg>',
    '<svg><desc><![CDATA[x><base href="https://evil.example/">]]></desc></svg>',
    '<svg><title><![CDATA[x><base href="https://evil.example/">]]></title></svg>',
    '<svg><font color="red"><![CDATA[x><base href="https://evil.example/">]]></font></svg>',
    '<svg><font FACE="sans"><![CDATA[x><base href="https://evil.example/">]]></font></svg>',
    '<svg><font size=3><![CDATA[x><base href="https://evil.example/">]]></font></svg>',
    '<svg><font/color><![CDATA[x><base href="https://evil.example/">]]></font></svg>',
    '<svg><g></br><![CDATA[x><base href="https://evil.example/">]]></g></svg>',
    '<svg><g></p><![CDATA[x><base href="https://evil.example/">]]></g></svg>',
    '<svg><foreignObject><svg><g></p><![CDATA[x><base href="https://evil.example/">]]></g></svg></foreignObject></svg>',
    '<div><svg><g></div><![CDATA[x><base href="https://evil.example/">]]>',
    '<desc><![CDATA[x><base href="https://evil.example/">]]></desc>',
  ]) {
    assert.doesNotMatch(buildSandboxedPreviewDocument(probe, 'html'), /evil\.example|<base\b/i, `Must strip <base>: ${probe}`)
  }

  // Foreign CDATA outside integration points stays intact (plain <font>, <mglyph>, non-HTML annotation-xml).
  for (const kept of [
    '<svg><font><![CDATA[x><base href="https://kept.example/">]]></font></svg>',
    '<svg><font id="color"><![CDATA[x><base href="https://kept.example/">]]></font></svg>',
    '<math><mi><mglyph><![CDATA[x><base href="https://kept.example/">]]></mglyph></mi></math>',
    '<math><mi><malignmark><![CDATA[x><base href="https://kept.example/">]]></malignmark></mi></math>',
    '<math><annotation-xml><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="application/xml"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding=" text/html "><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text/plain" encoding="text/html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&SOL;html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&#0;/html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&#xD800;/html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="&#x74ext/html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&#x;/html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<math><annotation-xml encoding="text&amp;#x2f;html"><![CDATA[x><base href="https://kept.example/">]]></annotation-xml></math>',
    '<svg><foreignObject><svg><g><![CDATA[x><base href="https://kept.example/">]]></g></svg></foreignObject></svg>',
    '<svg><foreignObject><div></div></foreignObject><![CDATA[x><base href="https://kept.example/">]]></svg>',
    '<math><annotation-xml encoding="text/html"><b>hi</b></annotation-xml><![CDATA[x><base href="https://kept.example/">]]></math>',
  ]) {
    const out = buildSandboxedPreviewDocument(kept, 'html')
    assert.ok(out.includes('https://kept.example/'), `Must preserve foreign CDATA text: ${kept}`)
  }

  // Interior NBSP (U+00A0) or VT (U+000B) is content before <head>, forcing security <head> before that text.
  for (const nonAsciiWs of [
    '<!DOCTYPE html><html>\u00a0<head><title>Late</title></head><body>ok</body></html>',
    '<!DOCTYPE html>\u00a0<html><head><title>Late</title></head><body>ok</body></html>',
    '\u00a0<!DOCTYPE html><html><head><title>Late</title></head><body>ok</body></html>',
    '<!DOCTYPE html><html>\u000b<head><title>Late</title></head><body>ok</body></html>',
  ]) {
    const out = buildSandboxedPreviewDocument(nonAsciiWs, 'html')
    const cspIdx = out.indexOf('Content-Security-Policy')
    const wsIdx = out.search(/[\u00a0\u000b]/)
    assert.ok(cspIdx >= 0 && wsIdx >= 0 && cspIdx < wsIdx, `Security <head> must precede non-ASCII spacing: ${JSON.stringify(nonAsciiWs)}`)
  }
  const ffHtml = '<!DOCTYPE html><html>\f<head><title>Valid</title></head><body>ok</body></html>'
  assert.ok(buildSandboxedPreviewDocument(ffHtml, 'html').includes('<head><meta charset="utf-8">'))
}

// Hinted and unhinted standalone Canvas snippets are both detected cleanly.
const canvasSnippet = '<canvas id="c" width="320" height="240"></canvas><script>requestAnimationFrame(() => {})</script>'
for (const language of ['HTML', undefined]) {
  const detectedCanvas = detectPreviewableArtifact({ code: canvasSnippet, language })
  assert.ok(detectedCanvas, `Standalone canvas detected for language=${String(language)}`)
  assert.equal(detectedCanvas.kind, 'html')
  assert.equal(detectedCanvas.title, 'Canvas Preview')
  assert.equal(detectedCanvas.titleKey, 'Canvas Preview')
}
const styledUnhintedCanvas = '<style>canvas{display:block}</style><canvas id="g"></canvas><script>run()</script>'
assert.equal(detectPreviewableArtifact({ code: styledUnhintedCanvas })?.kind, 'html')

const svgSource = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><title>Orbit</title><circle cx="50" cy="50" r="40" fill="#3d6bff"/></svg>'
for (const language of ['svg', 'html', 'xml', undefined]) {
  const detectedSvg = detectPreviewableArtifact({ code: svgSource, language })
  assert.ok(detectedSvg, `SVG detected for language=${String(language)}`)
  assert.equal(detectedSvg.kind, 'svg')
  assert.equal(detectedSvg.title, 'Orbit')
  assert.equal(detectedSvg.filename, 'Orbit.html')
}

assert.equal(detectPreviewableArtifact({ code: '<!DOCTYPE html><html><body><h1>Play</h1></body></html>' })?.titleKey, 'HTML Preview')
assert.equal(detectPreviewableArtifact({ code: '<html><body><p>Ready</p></body></html>' })?.kind, 'html')

// Negative detection: commented markup, plain snippets, non-markup fences, plain XML, prose never trigger preview.
const negativeCases: Array<{ label: string; code: string; language?: string }> = [
  { label: 'commented full html in html fence', code: '<!-- <!DOCTYPE html><html><body>Hi</body></html> -->', language: 'html' },
  { label: 'commented full html untagged', code: '<!-- <html><body>Hi</body></html> -->', language: undefined },
  { label: 'commented canvas in html fence', code: '<!-- <canvas id="c"></canvas><script>x()</script> -->', language: 'html' },
  { label: 'commented svg in svg fence', code: '<!-- <svg xmlns="http://www.w3.org/2000/svg"><circle/></svg> -->', language: 'svg' },
  { label: 'plain div snippet in html fence', code: '<div class="card"><span>Hello world</span></div>', language: 'html' },
  { label: 'plain paragraph in html fence', code: '<p>Welcome to TensorFold documentation.</p>', language: 'html' },
  { label: 'plain form input in html fence', code: '<form><input type="text" name="q" /><button>Go</button></form>', language: 'html' },
  { label: 'html string inside typescript fence', code: `const html = \`${tetrisHtml}\``, language: 'typescript' },
  { label: 'html string inside javascript fence', code: tetrisHtml, language: 'js' },
  { label: 'svg string inside python fence', code: svgSource, language: 'python' },
  { label: 'html inside json fence', code: JSON.stringify({ html: tetrisHtml }), language: 'json' },
  { label: 'html inside zig fence', code: `const s = "${tetrisHtml}";`, language: 'zig' },
  { label: 'non-svg xml fence', code: '<?xml version="1.0"?><config><item>value</item></config>', language: 'xml' },
  { label: 'untagged prose mentioning canvas', code: 'Use a <canvas></canvas> element inside your HTML page to draw.', language: undefined },
  { label: 'untagged plain div', code: '<div class="box">Just a snippet</div>', language: undefined },
  { label: 'incomplete svg tag', code: '<svg viewBox="0 0 10 10">', language: 'svg' },
  { label: 'empty string', code: '   \n  ', language: 'html' },
  { label: 'oversize html document', code: '<!DOCTYPE html><html><body>' + 'a'.repeat(MAX_ARTIFACT_PREVIEW_CHARS) + '</body></html>', language: 'html' },
]
for (const item of negativeCases) {
  assert.equal(detectPreviewableArtifact({ code: item.code, language: item.language }), null, `Must reject: ${item.label}`)
}

// Saved artifact record detection, standalone export, filename sanitization, and Blob download cleanup.
assert.equal(isPreviewableArtifactRecord({ title: 'tetris.html', path: '/tmp/tetris.html', mimeType: null, inlineText: null }), true)
assert.equal(isPreviewableArtifactRecord({ title: 'chart.svg', path: null, mimeType: 'image/svg+xml', inlineText: null }), true)
assert.equal(isPreviewableArtifactRecord({ title: 'notes.md', path: '/tmp/notes.md', mimeType: 'text/markdown', inlineText: '# Notes' }), false)
assert.equal(buildStandaloneHtmlFile(detectedTetris), tetrisHtml)
assert.equal(sanitizeHtmlFilename('../../etc/Neon Tetris!.html'), 'Neon-Tetris.html')
assert.equal(sanitizeHtmlFilename('   ...   '), 'artifact-preview.html')
assert.ok(buildSandboxedPreviewDocument('<html><body><canvas></canvas></body></html>', 'html').includes(ARTIFACT_PREVIEW_CSP))

{
  const revoked: string[] = []
  let clicked = 0
  class FakeBlob { constructor(public parts: unknown[], public options?: any) {} }
  const fakeLink: any = { style: {}, click() { clicked++ } }
  assert.equal(saveHtmlBlob('<!DOCTYPE html><html></html>', '../game.html', {
    Blob: FakeBlob as any,
    URL: { createObjectURL: () => 'blob:synthetic-1', revokeObjectURL: (u: string) => { revoked.push(u) } },
    document: { createElement: () => fakeLink, body: { appendChild() {}, removeChild() {} } },
  }), true)
  assert.equal(fakeLink.download, 'game.html')
  assert.equal(fakeLink.rel, 'noopener')
  assert.equal(clicked, 1)
  assert.deepEqual(revoked, ['blob:synthetic-1'])
}

// Locale-aware number formatting & strict per-turn telemetry attribution.
assert.equal(formatSpeedPill(8.44, 'en-US'), '8.4 tok/s')
assert.equal(formatSpeedPill(42.5, 'en-US'), '42.5 tok/s')
assert.equal(formatSpeedPill(211.6, 'en-US'), '212 tok/s')
assert.equal(formatSpeedPill(1212.4, 'en-US'), '1,212 tok/s')
assert.equal(formatSpeedNumber(42.5, 'de-DE'), '42,5')
assert.equal(formatSpeedNumber(1212.4, 'de-DE'), '1.212')
assert.equal(formatCountNumber(1500, 'de-DE'), '1.500')
assert.equal(formatSpeedPill(0), null)
assert.equal(formatSpeedPill(-10), null)
assert.equal(formatSpeedPill(Number.NaN), null)

const timeline: any[] = [
  { id: 'u1', kind: 'user', text: 'Build Tetris' },
  { id: 'a1', kind: 'assistant', text: `Here is Tetris:\n\`\`\`html\n${tetrisHtml}\n\`\`\`` },
  { id: 'u2', kind: 'user', text: 'Explain it' },
  { id: 'a2', kind: 'assistant', text: 'Explained.', stats: { model: 'Qwen3', providerId: 'tensorfold', modelCalls: 1, toolCalls: 0, decodeTokensPerSecond: 245.2 } },
]
assert.equal(telemetryFromTimeline(timeline, 1), null, 'Turn 1 with no stats never borrows Turn 2')
assert.equal(telemetryFromTimeline(timeline, 0), null, 'Turn 0 with no stats never borrows Turn 2')
assert.equal(telemetryFromTimeline(timeline, -1), null)
assert.equal(telemetryFromTimeline(timeline, 2)?.decodeTokensPerSecond, 245.2)
assert.equal(telemetryFromTimeline(timeline)?.decodeTokensPerSecond, 245.2)
assert.equal(telemetryFromStats({ model: 'M', providerId: null, modelCalls: 1, toolCalls: 0, decodeTokensPerSecond: 0 }), null)
assert.equal(latestPreviewableArtifactFromTimeline(timeline)?.artifact.title, 'Neon Tetris')

// Trusted Types bridge shares the single cached vontra policy with SafeMath without duplicate policy error.
{
  assert.deepEqual(toTrustedPreviewSrcDoc('<p>ok</p>', {}), { prop: '<p>ok</p>', trusted: null })
  const created: string[] = []
  const policies = new Map<string, any>()
  const scope: any = {
    location: { href: 'file:///Applications/TensorFold/dist/index.html' },
    trustedTypes: {
      getPolicyNames: () => [...policies.keys()],
      createPolicy(name: string, rules: any) {
        if (policies.has(name)) throw new TypeError(`Duplicate policy: ${name}`)
        created.push(name)
        const wrapped = { createHTML: (value: string) => ({ __trusted: true, name, value: rules.createHTML(value) }) }
        policies.set(name, wrapped)
        return wrapped
      },
    },
  }
  assert.equal(installDefaultTrustedTypesPolicy(scope), true)
  assert.equal(renderSafeMathHtml('x^2', false, katex, scope).ok, true)
  const previewBinding = toTrustedPreviewSrcDoc(detectedTetris.srcDoc, scope)
  assert.equal(previewBinding.prop, undefined)
  assert.equal((previewBinding.trusted as any).name, 'vontra')
  assert.deepEqual(created, ['default', 'vontra'])
}

console.log('Artifact preview WHATWG sanitization, token detection, locale formatting, telemetry, and Trusted Types tests passed.')
