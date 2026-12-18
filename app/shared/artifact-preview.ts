// Shared contract and WHATWG HTML5 token-aware sanitizer for isolated live HTML/Canvas/SVG artifact previews.
export const ARTIFACT_PREVIEW_SCHEME = 'tf-preview' as const
export const ARTIFACT_PREVIEW_HOST = 'sandbox' as const
export const ARTIFACT_PREVIEW_ORIGIN = `${ARTIFACT_PREVIEW_SCHEME}://${ARTIFACT_PREVIEW_HOST}` as const
export const ARTIFACT_PREVIEW_SANDBOX = 'allow-scripts' as const

export const ARTIFACT_PREVIEW_CSP = [
  "default-src 'none'",
  "script-src 'unsafe-inline'",
  "style-src 'unsafe-inline'",
  'img-src data: blob:',
  'font-src data:',
  'media-src data: blob:',
  "connect-src 'none'",
  "frame-src 'none'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join('; ')

export const MAX_ARTIFACT_PREVIEW_CHARS = 2_000_000
export const MAX_ARTIFACT_PREVIEW_BYTES = 2 * 1024 * 1024
export const MAX_ARTIFACT_PREVIEW_TOTAL_BYTES = 16 * 1024 * 1024
export const MAX_ARTIFACT_PREVIEW_ENTRIES = 16
export const ARTIFACT_PREVIEW_TOKEN_RE = /^[a-f0-9]{32}$/

export type PreviewArtifactKind = 'html' | 'svg'

export interface ArtifactPreviewSession {
  token: string
  url: string
}

export interface ArtifactPreviewApi {
  createArtifactPreview(input: { source: string; kind: PreviewArtifactKind }): Promise<ArtifactPreviewSession | null>
  releaseArtifactPreview(token: string): Promise<void>
}

export function isArtifactPreviewUrl(raw: string): boolean {
  try {
    const parsed = new URL(raw)
    if (parsed.protocol !== `${ARTIFACT_PREVIEW_SCHEME}:`) return false
    if (parsed.hostname !== ARTIFACT_PREVIEW_HOST || parsed.port) return false
    if (parsed.username || parsed.password || parsed.search || parsed.hash) return false
    if (!parsed.pathname.startsWith('/')) return false
    return ARTIFACT_PREVIEW_TOKEN_RE.test(parsed.pathname.slice(1))
  } catch {
    return false
  }
}

export type HtmlToken =
  | { kind: 'text'; raw: string }
  | { kind: 'comment'; raw: string }
  | { kind: 'cdata'; raw: string }
  | { kind: 'doctype'; raw: string; complete: boolean }
  | { kind: 'startTag'; name: string; raw: string; selfClosing: boolean; complete: boolean }
  | { kind: 'endTag'; name: string; raw: string; complete: boolean }
  | { kind: 'rawtext'; name: string; raw: string }

export interface TokenizeHtmlOptions {
  initialForeign?: 'svg' | 'math' | null
}

type HtmlNamespace = 'html' | 'svg' | 'math'

interface OpenElement {
  ns: HtmlNamespace
  tag: string
  isHtmlIntegration: boolean
  isMathTextIntegration: boolean
}

const RAWTEXT_TAGS = new Set(['script', 'style', 'textarea', 'title', 'xmp', 'iframe', 'noembed', 'noframes'])
const HTML_VOID_TAGS = new Set([
  'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'keygen', 'link', 'meta', 'param', 'source', 'track', 'wbr',
])
const HTML_P_CLOSERS = new Set([
  'address', 'article', 'aside', 'blockquote', 'details', 'dialog', 'div', 'dl', 'fieldset', 'figcaption',
  'figure', 'footer', 'form', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hgroup', 'hr', 'main', 'menu',
  'nav', 'ol', 'p', 'pre', 'section', 'table', 'ul',
])
const SVG_HTML_INTEGRATION_TAGS = new Set(['foreignobject', 'desc', 'title'])
const MATH_TEXT_INTEGRATION_TAGS = new Set(['mi', 'mo', 'mn', 'ms', 'mtext'])
const FOREIGN_BREAKOUT_TAGS = new Set([
  'b', 'big', 'blockquote', 'body', 'br', 'center', 'code', 'dd', 'div', 'dl', 'dt', 'em', 'embed',
  'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'head', 'hr', 'i', 'img', 'li', 'listing', 'menu', 'meta',
  'nobr', 'ol', 'p', 'pre', 'ruby', 's', 'small', 'span', 'strong', 'strike', 'sub', 'sup', 'table',
  'tt', 'u', 'ul', 'var',
])
const HTML_ASCII_WHITESPACE_RE = /^[\t\n\f\r ]*$/

function isAsciiAlpha(code: number): boolean {
  return (code >= 65 && code <= 90) || (code >= 97 && code <= 122)
}

function isAsciiWhitespace(code: number): boolean {
  return code === 9 || code === 10 || code === 12 || code === 13 || code === 32
}

function isTagNameChar(code: number): boolean {
  return !isAsciiWhitespace(code) && code !== 47 && code !== 62
}

function isTagBoundary(code: number): boolean {
  return isAsciiWhitespace(code) || code === 47 || code === 62
}

function asciiLowerCode(code: number): number {
  return code >= 65 && code <= 90 ? code | 0x20 : code
}

function asciiLower(value: string): string {
  let out = ''
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i)
    out += code >= 65 && code <= 90 ? String.fromCharCode(code | 0x20) : value[i]
  }
  return out
}

// ASCII-only prefix match preserves exact UTF-16 indices even around Unicode characters like U+0130.
function matchesAsciiAt(input: string, at: number, lowerAscii: string): boolean {
  if (at + lowerAscii.length > input.length) return false
  for (let i = 0; i < lowerAscii.length; i++) {
    if (asciiLowerCode(input.charCodeAt(at + i)) !== lowerAscii.charCodeAt(i)) return false
  }
  return true
}

// Decodes WHATWG numeric refs (&#x/&#X/&#, optional `;`) and &sol;/&plus; for annotation-xml encoding.
function decodeHtmlAttrCharRefs(value: string): string {
  if (!value.includes('&')) return value
  return value.replace(/&(?:#[xX]([0-9a-fA-F]+);?|#([0-9]+);?|(sol|plus);)/g, (_raw, hex, dec, named) => {
    if (hex !== undefined || dec !== undefined) {
      const cp = hex !== undefined ? Number.parseInt(hex, 16) : Number.parseInt(dec, 10)
      if (!Number.isFinite(cp) || cp === 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return '\uFFFD'
      return String.fromCodePoint(cp)
    }
    return named === 'sol' ? '/' : '+'
  })
}

function isHtmlAnnotationEncoding(attrs: Map<string, string>): boolean {
  const raw = attrs.get('encoding')
  if (raw === undefined) return false
  const decoded = asciiLower(decodeHtmlAttrCharRefs(raw))
  return decoded === 'text/html' || decoded === 'application/xhtml+xml'
}

function hasFontBreakoutAttr(attrs: Map<string, string>): boolean {
  return attrs.has('color') || attrs.has('face') || attrs.has('size')
}

interface ScannedTag {
  end: number
  selfClosing: boolean
  complete: boolean
  attrs: Map<string, string>
}

// WHATWG attribute scanner: enters quote state only after `=`, records first occurrence of each attribute name.
function scanTagEnd(input: string, from: number, captureAttrs: boolean): ScannedTag {
  const len = input.length
  const attrs = new Map<string, string>()
  let i = from
  let state: 'beforeName' | 'name' | 'afterName' | 'beforeVal' | 'dqVal' | 'sqVal' | 'uqVal' | 'afterQuoted' | 'slash' = 'beforeName'
  let attrNameStart = -1
  let attrName = ''
  let valStart = -1

  const commitAttr = (val: string) => {
    if (!captureAttrs || !attrName) return
    if (!attrs.has(attrName)) attrs.set(attrName, val)
    attrName = ''
  }

  const finishName = (at: number) => {
    if (captureAttrs) attrName = asciiLower(input.slice(attrNameStart, at))
  }

  while (i < len) {
    const code = input.charCodeAt(i)
    if (state === 'dqVal' || state === 'sqVal') {
      if (code === (state === 'dqVal' ? 34 : 39)) { commitAttr(input.slice(valStart, i)); state = 'afterQuoted' }
      i++; continue
    }
    if (state === 'slash') {
      if (code === 62) return { end: i + 1, selfClosing: true, complete: true, attrs }
      state = 'beforeName'; continue
    }
    if (state === 'beforeName' || state === 'afterQuoted') {
      if (isAsciiWhitespace(code)) { state = 'beforeName'; i++; continue }
      if (code === 47) { state = 'slash'; i++; continue }
      if (code === 62) return { end: i + 1, selfClosing: false, complete: true, attrs }
      attrNameStart = i; state = 'name'; i++; continue
    }
    if (state === 'name') {
      if (isAsciiWhitespace(code)) { finishName(i); state = 'afterName'; i++; continue }
      if (code === 47) { finishName(i); commitAttr(''); state = 'slash'; i++; continue }
      if (code === 61) { finishName(i); state = 'beforeVal'; i++; continue }
      if (code === 62) { finishName(i); commitAttr(''); return { end: i + 1, selfClosing: false, complete: true, attrs } }
      i++; continue
    }
    if (state === 'afterName') {
      if (isAsciiWhitespace(code)) { i++; continue }
      if (code === 47) { commitAttr(''); state = 'slash'; i++; continue }
      if (code === 61) { state = 'beforeVal'; i++; continue }
      if (code === 62) { commitAttr(''); return { end: i + 1, selfClosing: false, complete: true, attrs } }
      commitAttr(''); attrNameStart = i; state = 'name'; i++; continue
    }
    if (state === 'beforeVal') {
      if (isAsciiWhitespace(code)) { i++; continue }
      if (code === 34) { valStart = i + 1; state = 'dqVal'; i++; continue }
      if (code === 39) { valStart = i + 1; state = 'sqVal'; i++; continue }
      if (code === 62) { commitAttr(''); return { end: i + 1, selfClosing: false, complete: true, attrs } }
      valStart = i; state = 'uqVal'; i++; continue
    }
    if (isAsciiWhitespace(code)) { commitAttr(input.slice(valStart, i)); state = 'beforeName'; i++; continue }
    if (code === 62) { commitAttr(input.slice(valStart, i)); return { end: i + 1, selfClosing: false, complete: true, attrs } }
    i++
  }

  return { end: len, selfClosing: false, complete: false, attrs }
}

// WHATWG HTML5 comment scanner: handles abrupt empty comments (<!-->, <!--->) and --!> endings.
function scanCommentEnd(input: string, lt: number): number {
  const len = input.length
  const body = lt + 4
  if (body >= len) return len
  if (input.charCodeAt(body) === 62) return body + 1
  if (input.startsWith('->', body)) return body + 2
  let i = body
  while (i < len) {
    if (input.startsWith('-->', i)) return i + 3
    if (input.startsWith('--!>', i)) return i + 4
    i++
  }
  return len
}

// WHATWG HTML5 script rawtext scanner with script data escaped, double-escaped, and abrupt <!-->/<!---> exits.
function findScriptRawtextEnd(input: string, from: number): number {
  const len = input.length
  let i = from
  let mode: 'data' | 'escaped' | 'doubleEscaped' = 'data'
  while (i < len) {
    if (mode === 'data') {
      if (input.startsWith('<!--', i)) {
        i += 4
        while (i < len && input.charCodeAt(i) === 45) i++
        if (i < len && input.charCodeAt(i) === 62) {
          i++
          continue
        }
        mode = 'escaped'
        continue
      }
      if (matchesAsciiAt(input, i, '</script') && (i + 8 >= len || isTagBoundary(input.charCodeAt(i + 8)))) {
        return i
      }
      i++
      continue
    }
    if (input.startsWith('-->', i)) {
      mode = 'data'
      i += 3
      continue
    }
    if (mode === 'escaped') {
      if (matchesAsciiAt(input, i, '<script') && (i + 7 >= len || isTagBoundary(input.charCodeAt(i + 7)))) {
        mode = 'doubleEscaped'
        i += 7
        continue
      }
      if (matchesAsciiAt(input, i, '</script') && (i + 8 >= len || isTagBoundary(input.charCodeAt(i + 8)))) {
        return i
      }
      i++
      continue
    }
    if (matchesAsciiAt(input, i, '</script') && (i + 8 >= len || isTagBoundary(input.charCodeAt(i + 8)))) {
      mode = 'escaped'
      i += 8
      continue
    }
    i++
  }
  return len
}

function findRawtextEnd(input: string, from: number, tagName: string): number {
  if (tagName === 'script') return findScriptRawtextEnd(input, from)
  const len = input.length
  const needle = `</${tagName}`
  const needleLen = needle.length
  let i = from
  while (i < len) {
    if (matchesAsciiAt(input, i, needle) && (i + needleLen >= len || isTagBoundary(input.charCodeAt(i + needleLen)))) {
      return i
    }
    i++
  }
  return len
}

// WHATWG DOCTYPE scanner: stops at the first `>` (including inside quoted identifiers per HTML5 spec).
function scanDoctypeEnd(input: string, lt: number): { end: number; complete: boolean } {
  const close = input.indexOf('>', lt + 2)
  return close < 0 ? { end: input.length, complete: false } : { end: close + 1, complete: true }
}

function popForeignUntilIntegrationOrHtml(stack: OpenElement[]): void {
  while (stack.length > 0) {
    const top = stack[stack.length - 1]
    if (top.ns === 'html' || top.isHtmlIntegration || top.isMathTextIntegration) break
    stack.pop()
  }
}

function popHtmlElementInScope(stack: OpenElement[], tag: string, fromIdx = stack.length - 1): void {
  for (let idx = fromIdx; idx >= 0; idx--) {
    if (stack[idx].ns !== 'html') break
    if (stack[idx].tag === tag) {
      stack.length = idx
      return
    }
  }
}

function dispatchStartTag(stack: OpenElement[], name: string, selfClosing: boolean, attrs: Map<string, string>): boolean {
  const current = stack.length > 0 ? stack[stack.length - 1] : null
  let inHtmlMode =
    current === null ||
    current.ns === 'html' ||
    current.isHtmlIntegration ||
    (current.isMathTextIntegration && name !== 'mglyph' && name !== 'malignmark') ||
    (current.ns === 'math' && current.tag === 'annotation-xml' && name === 'svg')

  if (!inHtmlMode && current !== null) {
    if (FOREIGN_BREAKOUT_TAGS.has(name) || (name === 'font' && hasFontBreakoutAttr(attrs))) {
      popForeignUntilIntegrationOrHtml(stack)
      inHtmlMode = true
    } else {
      if (!selfClosing) {
        const ns = current.ns
        const isHtmlIntegration =
          (ns === 'svg' && SVG_HTML_INTEGRATION_TAGS.has(name)) ||
          (ns === 'math' && name === 'annotation-xml' && isHtmlAnnotationEncoding(attrs))
        const isMathTextIntegration = ns === 'math' && MATH_TEXT_INTEGRATION_TAGS.has(name)
        stack.push({ ns, tag: name, isHtmlIntegration, isMathTextIntegration })
      }
      return false
    }
  }

  if (name === 'svg' || name === 'math') {
    if (!selfClosing) {
      stack.push({ ns: name, tag: name, isHtmlIntegration: false, isMathTextIntegration: false })
    }
    return false
  }
  if (RAWTEXT_TAGS.has(name)) return true
  if (HTML_P_CLOSERS.has(name)) popHtmlElementInScope(stack, 'p')
  if (!HTML_VOID_TAGS.has(name)) {
    stack.push({ ns: 'html', tag: name, isHtmlIntegration: false, isMathTextIntegration: false })
  }
  return false
}

function dispatchEndTag(stack: OpenElement[], name: string): void {
  const current = stack.length > 0 ? stack[stack.length - 1] : null
  if (current === null) return

  if (current.ns !== 'html') {
    if (name === 'br' || name === 'p') {
      popForeignUntilIntegrationOrHtml(stack)
      return
    }
    for (let idx = stack.length - 1; idx >= 0; idx--) {
      const node = stack[idx]
      if (node.ns === 'html') {
        popHtmlElementInScope(stack, name, idx)
        return
      }
      if (node.tag === name) {
        stack.length = idx
        return
      }
      if (node.isHtmlIntegration || node.isMathTextIntegration) return
    }
    return
  }

  popHtmlElementInScope(stack, name)
}

export function tokenizeHtml(input: string, opts: TokenizeHtmlOptions = {}): HtmlToken[] {
  const tokens: HtmlToken[] = []
  const len = input.length
  const openElements: OpenElement[] = opts.initialForeign
    ? [{ ns: opts.initialForeign, tag: opts.initialForeign, isHtmlIntegration: false, isMathTextIntegration: false }]
    : []
  let i = 0

  while (i < len) {
    const lt = input.indexOf('<', i)
    if (lt < 0) {
      tokens.push({ kind: 'text', raw: input.slice(i) })
      break
    }
    if (lt > i) {
      tokens.push({ kind: 'text', raw: input.slice(i, lt) })
    }
    if (input.startsWith('<!--', lt)) {
      const end = scanCommentEnd(input, lt)
      tokens.push({ kind: 'comment', raw: input.slice(lt, end) })
      i = end
      continue
    }
    const top = openElements.length > 0 ? openElements[openElements.length - 1] : null
    // Matches Chromium/Blink parser: CDATA applies in foreign content outside HTML/MathML integration points.
    const allowsCdata = top !== null && top.ns !== 'html' && !top.isHtmlIntegration && !top.isMathTextIntegration
    if (allowsCdata && input.startsWith('<![CDATA[', lt)) {
      const close = input.indexOf(']]>', lt + 9)
      const end = close < 0 ? len : close + 3
      tokens.push({ kind: 'cdata', raw: input.slice(lt, end) })
      i = end
      continue
    }
    if (lt + 1 < len && input.charCodeAt(lt + 1) === 63) {
      const close = input.indexOf('>', lt + 2)
      const end = close < 0 ? len : close + 1
      tokens.push({ kind: 'comment', raw: input.slice(lt, end) })
      i = end
      continue
    }
    if (lt + 1 < len && input.charCodeAt(lt + 1) === 33) {
      if (matchesAsciiAt(input, lt, '<!doctype')) {
        const { end, complete } = scanDoctypeEnd(input, lt)
        tokens.push({ kind: 'doctype', raw: input.slice(lt, end), complete })
        i = end
        continue
      }
      const close = input.indexOf('>', lt + 2)
      const end = close < 0 ? len : close + 1
      tokens.push({ kind: 'comment', raw: input.slice(lt, end) })
      i = end
      continue
    }
    if (lt + 1 < len && input.charCodeAt(lt + 1) === 47) {
      if (lt + 2 < len && isAsciiAlpha(input.charCodeAt(lt + 2))) {
        let nameEnd = lt + 3
        while (nameEnd < len && isTagNameChar(input.charCodeAt(nameEnd))) nameEnd++
        const name = asciiLower(input.slice(lt + 2, nameEnd))
        const { end, complete } = scanTagEnd(input, nameEnd, false)
        tokens.push({ kind: 'endTag', name, raw: input.slice(lt, end), complete })
        if (complete) dispatchEndTag(openElements, name)
        i = end
        continue
      }
      const close = input.indexOf('>', lt + 2)
      const end = close < 0 ? len : close + 1
      tokens.push({ kind: 'comment', raw: input.slice(lt, end) })
      i = end
      continue
    }
    if (lt + 1 < len && isAsciiAlpha(input.charCodeAt(lt + 1))) {
      let nameEnd = lt + 2
      while (nameEnd < len && isTagNameChar(input.charCodeAt(nameEnd))) nameEnd++
      const name = asciiLower(input.slice(lt + 1, nameEnd))
      const captureAttrs = name === 'font' || name === 'annotation-xml'
      const { end, selfClosing, complete, attrs } = scanTagEnd(input, nameEnd, captureAttrs)
      tokens.push({ kind: 'startTag', name, raw: input.slice(lt, end), selfClosing, complete })
      i = end
      if (complete) {
        const entersRawtext = dispatchStartTag(openElements, name, selfClosing, attrs)
        if (entersRawtext && i < len) {
          const rawEnd = findRawtextEnd(input, i, name)
          if (rawEnd > i) {
            tokens.push({ kind: 'rawtext', name, raw: input.slice(i, rawEnd) })
            i = rawEnd
          }
        }
      }
      continue
    }
    tokens.push({ kind: 'text', raw: '<' })
    i = lt + 1
  }

  return tokens
}

function previewSecurityMeta(): string {
  return `<meta charset="utf-8"><meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy" content="${ARTIFACT_PREVIEW_CSP}">`
}

function isBaseTag(token: HtmlToken): boolean {
  return (token.kind === 'startTag' || token.kind === 'endTag') && token.name === 'base'
}

// Token-aware hardening: strip <base> outside rawtext/comments and inject security meta into effective <head>.
export function buildSandboxedPreviewDocument(source: string, kind: PreviewArtifactKind): string {
  const meta = previewSecurityMeta()
  if (kind === 'svg') {
    const tokens = tokenizeHtml(source.trim())
    const cleanSvg = tokens
      .filter((token, idx) => !(idx === 0 && token.kind === 'comment' && token.raw.startsWith('<?')) && !isBaseTag(token))
      .map((token) => token.raw)
      .join('')
      .trim()
    return `<!DOCTYPE html><html><head>${meta}<style>html,body{margin:0;width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#111318;overflow:auto;}svg{max-width:100%;max-height:100%;height:auto;}</style></head><body>${cleanSvg}</body></html>`
  }

  const sanitized = tokenizeHtml(source).filter((token) => !isBaseTag(token))
  let headInsertAt = -1
  let htmlInsertAt = -1
  let doctypeInsertAt = -1

  // Only HTML ASCII whitespace (TAB/LF/FF/CR/SPACE) is ignored before <head>; NBSP/non-ASCII starts body.
  for (let idx = 0; idx < sanitized.length; idx++) {
    const token = sanitized[idx]
    if (token.kind === 'comment') continue
    if (token.kind === 'text' && HTML_ASCII_WHITESPACE_RE.test(token.raw)) continue
    if (token.kind === 'doctype' && token.complete) {
      if (doctypeInsertAt < 0) doctypeInsertAt = idx
      continue
    }
    if (token.kind === 'startTag' && token.name === 'html' && token.complete && !token.selfClosing && htmlInsertAt < 0) {
      htmlInsertAt = idx
      continue
    }
    if (token.kind === 'startTag' && token.name === 'head' && token.complete && !token.selfClosing) {
      headInsertAt = idx
    }
    break
  }

  if (headInsertAt >= 0) {
    const parts = sanitized.map((token) => token.raw)
    parts.splice(headInsertAt + 1, 0, meta)
    return parts.join('')
  }
  if (htmlInsertAt >= 0) {
    const parts = sanitized.map((token) => token.raw)
    parts.splice(htmlInsertAt + 1, 0, `<head>${meta}</head>`)
    return parts.join('')
  }
  if (doctypeInsertAt >= 0) {
    const parts = sanitized.map((token) => token.raw)
    parts.splice(doctypeInsertAt + 1, 0, `<head>${meta}</head>`)
    return parts.join('')
  }
  return `<!DOCTYPE html><html><head>${meta}</head><body>${sanitized.map((token) => token.raw).join('')}</body></html>`
}
