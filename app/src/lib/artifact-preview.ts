import {
  ARTIFACT_PREVIEW_CSP,
  ARTIFACT_PREVIEW_HOST,
  ARTIFACT_PREVIEW_ORIGIN,
  ARTIFACT_PREVIEW_SANDBOX,
  ARTIFACT_PREVIEW_SCHEME,
  MAX_ARTIFACT_PREVIEW_BYTES,
  MAX_ARTIFACT_PREVIEW_CHARS,
  buildSandboxedPreviewDocument,
  isArtifactPreviewUrl,
  tokenizeHtml,
  type HtmlToken,
  type PreviewArtifactKind,
} from '../../shared/artifact-preview'
import { getVontraHtmlPolicy } from './trusted-types'
import type { Artifact, AssistantTurnStats, TimelineItem } from './types'

export {
  ARTIFACT_PREVIEW_CSP,
  ARTIFACT_PREVIEW_HOST,
  ARTIFACT_PREVIEW_ORIGIN,
  ARTIFACT_PREVIEW_SANDBOX,
  ARTIFACT_PREVIEW_SCHEME,
  MAX_ARTIFACT_PREVIEW_BYTES,
  MAX_ARTIFACT_PREVIEW_CHARS,
  buildSandboxedPreviewDocument,
  isArtifactPreviewUrl,
  tokenizeHtml,
  type HtmlToken,
  type PreviewArtifactKind,
}

const HTML_LANGUAGES = new Set(['html', 'htm', 'xhtml'])
const SVG_LANGUAGES = new Set(['svg'])
const MARKUP_LANGUAGES = new Set(['html', 'htm', 'xhtml', 'svg', 'xml'])
const HTML_EXTENSIONS = new Set(['.html', '.htm', '.xhtml'])
const SVG_EXTENSIONS = new Set(['.svg'])
const HTML_MIMES = new Set(['text/html', 'application/xhtml+xml'])
const SVG_MIMES = new Set(['image/svg+xml'])
const STRUCTURAL_HTML_TAGS = new Set([
  'html', 'head', 'body', 'canvas', 'svg', 'script', 'style', 'main', 'div', 'section',
  'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'table',
])
const SVG_GRAPHIC_TAGS = new Set([
  'path', 'circle', 'rect', 'line', 'polygon', 'polyline', 'ellipse', 'text', 'g', 'defs', 'use', 'image',
])
const UNHINTED_CANVAS_ROOTS = new Set(['canvas', 'style', 'div', 'main', 'section', 'body', 'header', 'article'])

export type FallbackPreviewTitleKey = 'HTML Preview' | 'Canvas Preview' | 'SVG Preview'

export interface PreviewableArtifact {
  kind: PreviewArtifactKind
  title: string
  titleKey?: FallbackPreviewTitleKey
  filename: string
  source: string
  srcDoc: string
}

export interface ArtifactPreviewTelemetry {
  decodeTokensPerSecond?: number | null
  prefillTokensPerSecond?: number | null
  completionTokens?: number | null
  model?: string | null
}

export interface DetectPreviewableArtifactInput {
  code: string
  language?: string | null
  title?: string | null
  filename?: string | null
  mimeType?: string | null
}

export interface SaveHtmlEnv {
  Blob?: typeof Blob
  URL?: Pick<typeof URL, 'createObjectURL' | 'revokeObjectURL'>
  document?: {
    createElement(tag: string): any
    body?: { appendChild(node: any): void; removeChild(node: any): void } | null
  }
}

function fileExtension(name: string | null | undefined): string {
  const clean = String(name ?? '').trim().toLowerCase()
  const slash = Math.max(clean.lastIndexOf('/'), clean.lastIndexOf('\\'))
  const base = slash >= 0 ? clean.slice(slash + 1) : clean
  const dot = base.lastIndexOf('.')
  return dot > 0 ? base.slice(dot) : ''
}

function baseNameOnly(name: string | null | undefined): string {
  const clean = String(name ?? '').trim()
  const slash = Math.max(clean.lastIndexOf('/'), clean.lastIndexOf('\\'))
  return slash >= 0 ? clean.slice(slash + 1) : clean
}

function escapeHtmlText(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

function firstMeaningfulToken(tokens: ReadonlyArray<HtmlToken>): HtmlToken | null {
  for (const token of tokens) {
    if (token.kind === 'comment') continue
    if (token.kind === 'text' && !token.raw.trim()) continue
    return token
  }
  return null
}

// Structural detectors operate strictly on parsed HTML5 tokens, never matching inside comments or rawtext.
function hasCompleteHtmlDocument(tokens: ReadonlyArray<HtmlToken>): boolean {
  let hasDoctype = false
  let hasHtmlOpen = false
  let hasHtmlClose = false
  let hasStructural = false
  let hasClosing = false
  for (const token of tokens) {
    if (token.kind === 'doctype' && token.complete && /^<!doctype\s+html(?:\s|>|$)/i.test(token.raw)) {
      hasDoctype = true
    } else if (token.kind === 'startTag' && token.complete) {
      if (token.name === 'html') hasHtmlOpen = true
      if (STRUCTURAL_HTML_TAGS.has(token.name)) hasStructural = true
    } else if (token.kind === 'endTag' && token.complete) {
      if (token.name === 'html') hasHtmlClose = true
      hasClosing = true
    }
  }
  return (hasHtmlOpen && hasHtmlClose) || (hasDoctype && hasStructural && hasClosing)
}

function hasStandaloneCanvasMarkup(tokens: ReadonlyArray<HtmlToken>): boolean {
  let hasCanvasOpen = false
  let hasCanvasClose = false
  let hasScriptOpen = false
  let hasScriptClose = false
  for (const token of tokens) {
    if (token.kind === 'startTag' && token.complete) {
      if (token.name === 'canvas') hasCanvasOpen = true
      if (token.name === 'script') hasScriptOpen = true
    } else if (token.kind === 'endTag' && token.complete) {
      if (token.name === 'canvas') hasCanvasClose = true
      if (token.name === 'script') hasScriptClose = true
    }
  }
  return hasCanvasOpen && (hasCanvasClose || (hasScriptOpen && hasScriptClose))
}

function hasStandaloneSvgMarkup(tokens: ReadonlyArray<HtmlToken>, requireGraphic = false): boolean {
  let svgOpenTag: string | null = null
  let hasSvgClose = false
  let hasGraphic = false
  for (const token of tokens) {
    if (token.kind === 'startTag' && token.complete) {
      if (token.name === 'svg' && svgOpenTag == null) svgOpenTag = token.raw
      if (SVG_GRAPHIC_TAGS.has(token.name)) hasGraphic = true
    } else if (token.kind === 'endTag' && token.complete && token.name === 'svg') {
      hasSvgClose = true
    }
  }
  if (!svgOpenTag || !hasSvgClose) return false
  if (!requireGraphic) return true
  return hasGraphic || /\b(?:viewBox|xmlns)\s*=/i.test(svgOpenTag)
}

function hasRealCanvasTag(tokens: ReadonlyArray<HtmlToken>): boolean {
  return tokens.some((token) => token.kind === 'startTag' && token.complete && token.name === 'canvas')
}

function extractTitle(
  tokens: ReadonlyArray<HtmlToken>,
  fallbackTitle: string | null | undefined,
  filename: string | null | undefined,
  kind: PreviewArtifactKind,
): { title: string; titleKey?: FallbackPreviewTitleKey } {
  const explicit = String(fallbackTitle ?? '').replace(/\s+/g, ' ').trim()
  if (explicit) return { title: explicit.slice(0, 80) }
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]
    if (token.kind === 'startTag' && token.complete && token.name === 'title' && !token.selfClosing) {
      const chunks: string[] = []
      for (let j = i + 1; j < tokens.length; j++) {
        const inner = tokens[j]
        if (inner.kind === 'endTag' && inner.name === 'title') break
        if (inner.kind === 'rawtext' || inner.kind === 'text') chunks.push(inner.raw)
      }
      const cleaned = chunks.join('').replace(/\s+/g, ' ').trim()
      if (cleaned) return { title: cleaned.slice(0, 80) }
    }
  }
  const base = baseNameOnly(filename)
  if (base) return { title: base.slice(0, 80) }
  if (kind === 'svg') return { title: 'SVG Preview', titleKey: 'SVG Preview' }
  if (hasRealCanvasTag(tokens)) return { title: 'Canvas Preview', titleKey: 'Canvas Preview' }
  return { title: 'HTML Preview', titleKey: 'HTML Preview' }
}

export function sanitizeHtmlFilename(name: string | null | undefined, fallback = 'artifact-preview'): string {
  const base = baseNameOnly(name).replace(/\.(?:html?|xhtml|svg)$/i, '')
  const slug = base
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^[._-]+|[._-]+$/g, '')
    .slice(0, 64)
  return `${slug || fallback}.html`
}

export function buildStandaloneHtmlFile(artifact: Pick<PreviewableArtifact, 'kind' | 'title' | 'source'>): string {
  if (artifact.kind === 'html') {
    const first = firstMeaningfulToken(tokenizeHtml(artifact.source))
    if (first && (first.kind === 'doctype' || (first.kind === 'startTag' && first.name === 'html'))) {
      return artifact.source
    }
    const safeTitle = escapeHtmlText(artifact.title || 'HTML Preview')
    return `<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>${safeTitle}</title>\n</head>\n<body>\n${artifact.source}\n</body>\n</html>\n`
  }
  const safeTitle = escapeHtmlText(artifact.title || 'SVG Preview')
  const svgTokens = tokenizeHtml(artifact.source, { initialForeign: 'svg' })
  const cleanSvg = svgTokens
    .filter((token, idx) => !(idx === 0 && token.kind === 'comment' && token.raw.startsWith('<?')))
    .map((token) => token.raw)
    .join('')
    .trim()
  return `<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>${safeTitle}</title>\n<style>html,body{margin:0;min-height:100%;display:flex;align-items:center;justify-content:center;background:#111318;}svg{max-width:100%;max-height:100vh;height:auto;}</style>\n</head>\n<body>\n${cleanSvg}\n</body>\n</html>\n`
}

export function detectPreviewableArtifact(input: DetectPreviewableArtifactInput): PreviewableArtifact | null {
  const raw = typeof input.code === 'string' ? input.code : ''
  const trimmed = raw.trim()
  if (trimmed.length < 16 || trimmed.length > MAX_ARTIFACT_PREVIEW_CHARS) return null

  const lang = String(input.language ?? '').trim().toLowerCase()
  const ext = fileExtension(input.filename)
  const mime = String(input.mimeType ?? '').trim().toLowerCase().split(';')[0].trim()

  if (lang && !MARKUP_LANGUAGES.has(lang)) return null

  const tokens = tokenizeHtml(trimmed)
  const first = firstMeaningfulToken(tokens)
  if (!first) return null

  let kind: PreviewArtifactKind | null = null
  if (lang === 'xml') {
    if (first.kind === 'startTag' && first.name === 'svg' && hasStandaloneSvgMarkup(tokens)) kind = 'svg'
  } else if (SVG_LANGUAGES.has(lang) || SVG_EXTENSIONS.has(ext) || SVG_MIMES.has(mime)) {
    if (hasStandaloneSvgMarkup(tokens)) kind = 'svg'
  } else if (HTML_LANGUAGES.has(lang) || HTML_EXTENSIONS.has(ext) || HTML_MIMES.has(mime)) {
    if (first.kind === 'startTag' && first.name === 'svg' && hasStandaloneSvgMarkup(tokens)) {
      kind = 'svg'
    } else if (hasCompleteHtmlDocument(tokens) || hasStandaloneCanvasMarkup(tokens) || hasStandaloneSvgMarkup(tokens)) {
      kind = 'html'
    }
  } else {
    if (first.kind === 'doctype' && hasCompleteHtmlDocument(tokens)) {
      kind = 'html'
    } else if (first.kind === 'startTag' && first.name === 'html' && hasCompleteHtmlDocument(tokens)) {
      kind = 'html'
    } else if (first.kind === 'startTag' && UNHINTED_CANVAS_ROOTS.has(first.name) && hasStandaloneCanvasMarkup(tokens)) {
      kind = 'html'
    } else if (first.kind === 'startTag' && first.name === 'svg' && hasStandaloneSvgMarkup(tokens, true)) {
      kind = 'svg'
    }
  }

  if (!kind) return null

  const { title, titleKey } = extractTitle(tokens, input.title, input.filename, kind)
  const filename = sanitizeHtmlFilename(input.filename || title)
  return {
    kind,
    title,
    ...(titleKey ? { titleKey } : {}),
    filename,
    source: trimmed,
    srcDoc: buildSandboxedPreviewDocument(trimmed, kind),
  }
}

export function isPreviewableArtifactRecord(artifact: Pick<Artifact, 'title' | 'path' | 'mimeType' | 'inlineText'>): boolean {
  const pathExt = fileExtension(artifact.path)
  const titleExt = fileExtension(artifact.title)
  const mime = String(artifact.mimeType ?? '').trim().toLowerCase().split(';')[0].trim()
  if (HTML_EXTENSIONS.has(pathExt) || SVG_EXTENSIONS.has(pathExt)) return true
  if (HTML_EXTENSIONS.has(titleExt) || SVG_EXTENSIONS.has(titleExt)) return true
  if (HTML_MIMES.has(mime) || SVG_MIMES.has(mime)) return true
  if (artifact.inlineText) {
    return detectPreviewableArtifact({
      code: artifact.inlineText,
      title: artifact.title,
      filename: artifact.path ?? artifact.title,
      mimeType: artifact.mimeType,
    }) !== null
  }
  return false
}

export function formatSpeedNumber(tokensPerSecond: number | null | undefined, locale?: string): string | null {
  if (typeof tokensPerSecond !== 'number' || !Number.isFinite(tokensPerSecond) || tokensPerSecond <= 0) return null
  const opts: Intl.NumberFormatOptions = tokensPerSecond < 100
    ? { maximumFractionDigits: 1 }
    : { maximumFractionDigits: 0 }
  const value = tokensPerSecond < 100 ? Number(tokensPerSecond.toFixed(1)) : Math.round(tokensPerSecond)
  try {
    return new Intl.NumberFormat(locale, opts).format(value)
  } catch {
    return new Intl.NumberFormat('en-US', opts).format(value)
  }
}

export function formatSpeedPill(tokensPerSecond: number | null | undefined, locale?: string): string | null {
  const num = formatSpeedNumber(tokensPerSecond, locale)
  return num ? `${num} tok/s` : null
}

export function formatCountNumber(count: number, locale?: string): string {
  const rounded = Math.round(count)
  try {
    return new Intl.NumberFormat(locale, { maximumFractionDigits: 0 }).format(rounded)
  } catch {
    return new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(rounded)
  }
}

export function telemetryFromStats(stats: AssistantTurnStats | null | undefined): ArtifactPreviewTelemetry | null {
  if (!stats) return null
  const decode = typeof stats.decodeTokensPerSecond === 'number' && Number.isFinite(stats.decodeTokensPerSecond) && stats.decodeTokensPerSecond > 0
    ? stats.decodeTokensPerSecond
    : null
  const prefill = typeof stats.prefillTokensPerSecond === 'number' && Number.isFinite(stats.prefillTokensPerSecond) && stats.prefillTokensPerSecond > 0
    ? stats.prefillTokensPerSecond
    : null
  const completion = typeof stats.completionTokens === 'number' && Number.isFinite(stats.completionTokens) && stats.completionTokens > 0
    ? stats.completionTokens
    : null
  if (decode == null && prefill == null && completion == null) return null
  return {
    decodeTokensPerSecond: decode,
    prefillTokensPerSecond: prefill,
    completionTokens: completion,
    model: stats.model || null,
  }
}

// When an explicit provenance turn is requested, never attribute telemetry from a different turn.
export function telemetryFromTimeline(timeline: ReadonlyArray<TimelineItem> | undefined, turn?: number | null): ArtifactPreviewTelemetry | null {
  if (!timeline?.length) return null
  if (typeof turn === 'number') {
    if (!Number.isInteger(turn) || turn < 0) return null
    let currentTurn = 0
    let turnMatch: AssistantTurnStats | undefined
    for (const item of timeline) {
      if (item.kind === 'user') currentTurn++
      if (currentTurn === turn && item.kind === 'assistant' && item.stats) turnMatch = item.stats
    }
    return telemetryFromStats(turnMatch)
  }
  for (let i = timeline.length - 1; i >= 0; i--) {
    const item = timeline[i]
    if (item.kind === 'assistant' && item.stats) {
      const latest = telemetryFromStats(item.stats)
      if (latest) return latest
    }
  }
  return null
}

// Extract the newest previewable fenced code block from a thread timeline along with its message telemetry.
export function latestPreviewableArtifactFromTimeline(
  timeline: ReadonlyArray<TimelineItem> | undefined,
): { artifact: PreviewableArtifact; telemetry: ArtifactPreviewTelemetry | null } | null {
  if (!timeline?.length) return null
  const fenceRe = /```([A-Za-z0-9_-]*)[ \t]*\r?\n([\s\S]*?)```/g
  for (let i = timeline.length - 1; i >= 0; i--) {
    const item = timeline[i]
    if (item.kind !== 'assistant' || !item.text) continue
    let found: PreviewableArtifact | null = null
    let match: RegExpExecArray | null
    fenceRe.lastIndex = 0
    while ((match = fenceRe.exec(item.text))) {
      const candidate = detectPreviewableArtifact({ code: match[2], language: match[1] || undefined })
      if (candidate) found = candidate
    }
    if (found) return { artifact: found, telemetry: telemetryFromStats(item.stats) }
  }
  return null
}

export function saveHtmlBlob(html: string, filename: string, env: SaveHtmlEnv = globalThis as unknown as SaveHtmlEnv): boolean {
  const BlobCtor = env.Blob ?? globalThis.Blob
  const urlApi = env.URL ?? globalThis.URL
  const doc = env.document ?? (typeof document !== 'undefined' ? document : undefined)
  if (!BlobCtor || !urlApi?.createObjectURL || !doc?.createElement) return false
  const safeName = sanitizeHtmlFilename(filename)
  let objectUrl: string | null = null
  try {
    const blob = new BlobCtor([html], { type: 'text/html;charset=utf-8' })
    objectUrl = urlApi.createObjectURL(blob)
    const link = doc.createElement('a')
    link.href = objectUrl
    link.download = safeName
    link.rel = 'noopener'
    if (link.style) link.style.display = 'none'
    doc.body?.appendChild(link)
    link.click()
    doc.body?.removeChild(link)
    return true
  } catch {
    return false
  } finally {
    if (objectUrl) {
      try { urlApi.revokeObjectURL(objectUrl) } catch {}
    }
  }
}

export function toTrustedPreviewSrcDoc(html: string, scope: any = globalThis): { prop: string | undefined; trusted: unknown | null } {
  const policy = getVontraHtmlPolicy(scope)
  if (policy === undefined) return { prop: html, trusted: null }
  if (!policy) return { prop: undefined, trusted: null }
  try {
    return { prop: undefined, trusted: policy.createHTML(html) }
  } catch {
    return { prop: undefined, trusted: null }
  }
}
