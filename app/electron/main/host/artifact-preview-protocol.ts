import { randomBytes } from 'node:crypto'
import type { IpcMainInvokeEvent, session as sessionType } from 'electron'
import {
  ARTIFACT_PREVIEW_CSP,
  ARTIFACT_PREVIEW_ORIGIN,
  ARTIFACT_PREVIEW_SCHEME,
  ARTIFACT_PREVIEW_TOKEN_RE,
  MAX_ARTIFACT_PREVIEW_BYTES,
  MAX_ARTIFACT_PREVIEW_ENTRIES,
  MAX_ARTIFACT_PREVIEW_TOTAL_BYTES,
  buildSandboxedPreviewDocument,
  isArtifactPreviewUrl,
  type ArtifactPreviewSession,
  type PreviewArtifactKind,
} from '../../../shared/artifact-preview'

export { MAX_ARTIFACT_PREVIEW_BYTES, MAX_ARTIFACT_PREVIEW_ENTRIES, MAX_ARTIFACT_PREVIEW_TOTAL_BYTES }

// Standard secure custom scheme with bypassCSP disabled so each preview response carries its own strict CSP.
export const ARTIFACT_PREVIEW_PRIVILEGED_SCHEME = {
  scheme: ARTIFACT_PREVIEW_SCHEME,
  privileges: {
    standard: true,
    secure: true,
    supportFetchAPI: false,
    corsEnabled: false,
    allowServiceWorkers: false,
    bypassCSP: false,
  },
} as const

export interface ArtifactPreviewResponseSpec {
  status: number
  headers: Record<string, string>
  body: string
}

export interface ArtifactPreviewStore {
  create(input: { source: string; kind: PreviewArtifactKind }): ArtifactPreviewSession
  release(token: string): void
  clear(): void
  size(): number
  totalBytes(): number
  resolveResponse(request: { method?: string; url: string }): ArtifactPreviewResponseSpec
  handleProtocolRequest(request: { method?: string; url: string }): Response
}

const DENY_HEADERS: Record<string, string> = {
  'Content-Type': 'text/plain; charset=utf-8',
  'Content-Security-Policy': "default-src 'none'",
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'Cache-Control': 'no-store',
}

export function createArtifactPreviewStore(opts: {
  maxEntries?: number
  maxBytes?: number
  maxTotalBytes?: number
} = {}): ArtifactPreviewStore {
  const maxEntries = opts.maxEntries ?? MAX_ARTIFACT_PREVIEW_ENTRIES
  const maxBytes = opts.maxBytes ?? MAX_ARTIFACT_PREVIEW_BYTES
  const maxTotalBytes = Math.max(maxBytes, opts.maxTotalBytes ?? MAX_ARTIFACT_PREVIEW_TOTAL_BYTES)
  const docs = new Map<string, { body: string; bytes: number }>()
  let storedBytes = 0

  const evictOldest = (): boolean => {
    const oldest = docs.keys().next().value
    if (!oldest) return false
    const entry = docs.get(oldest)
    if (entry) storedBytes = Math.max(0, storedBytes - entry.bytes)
    docs.delete(oldest)
    return true
  }

  const create = (input: { source: string; kind: PreviewArtifactKind }): ArtifactPreviewSession => {
    if (!input || (input.kind !== 'html' && input.kind !== 'svg')) {
      throw new Error('Artifact preview kind must be html or svg.')
    }
    if (typeof input.source !== 'string' || !input.source.trim()) {
      throw new Error('Artifact preview source is required.')
    }
    if (Buffer.byteLength(input.source, 'utf8') > maxBytes) {
      throw new Error('Artifact preview source exceeds the UTF-8 byte limit.')
    }
    const hardened = buildSandboxedPreviewDocument(input.source, input.kind)
    const bytes = Buffer.byteLength(hardened, 'utf8')
    if (bytes > maxBytes) {
      throw new Error('Artifact preview document exceeds the UTF-8 byte limit.')
    }
    const token = randomBytes(16).toString('hex')
    while (docs.size >= maxEntries || (storedBytes + bytes > maxTotalBytes && docs.size > 0)) {
      if (!evictOldest()) break
    }
    docs.set(token, { body: hardened, bytes })
    storedBytes += bytes
    return { token, url: `${ARTIFACT_PREVIEW_ORIGIN}/${token}` }
  }

  const release = (token: string): void => {
    if (typeof token === 'string' && ARTIFACT_PREVIEW_TOKEN_RE.test(token)) {
      const entry = docs.get(token)
      if (entry) {
        storedBytes = Math.max(0, storedBytes - entry.bytes)
        docs.delete(token)
      }
    }
  }

  const clear = (): void => {
    docs.clear()
    storedBytes = 0
  }

  const size = (): number => docs.size

  const totalBytes = (): number => storedBytes

  const resolveResponse = (request: { method?: string; url: string }): ArtifactPreviewResponseSpec => {
    const method = String(request.method ?? 'GET').toUpperCase()
    if (method !== 'GET') {
      return { status: 405, headers: DENY_HEADERS, body: 'Method not allowed.' }
    }
    const rawUrl = String(request.url ?? '')
    if (!isArtifactPreviewUrl(rawUrl)) {
      return { status: 404, headers: DENY_HEADERS, body: 'Preview not found.' }
    }
    const token = new URL(rawUrl).pathname.slice(1)
    const entry = docs.get(token)
    if (!entry) {
      return { status: 404, headers: DENY_HEADERS, body: 'Preview not found.' }
    }
    return {
      status: 200,
      headers: {
        'Content-Type': 'text/html; charset=utf-8',
        'Content-Security-Policy': ARTIFACT_PREVIEW_CSP,
        'Referrer-Policy': 'no-referrer',
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'no-store',
      },
      body: entry.body,
    }
  }

  const handleProtocolRequest = (request: { method?: string; url: string }): Response => {
    const resolved = resolveResponse(request)
    return new Response(resolved.body, { status: resolved.status, headers: resolved.headers })
  }

  return { create, release, clear, size, totalBytes, resolveResponse, handleProtocolRequest }
}

export function registerArtifactPreviewProtocol(
  sessionLike: Pick<typeof sessionType, 'defaultSession'> | undefined,
  previewStore: ArtifactPreviewStore,
): void {
  const protocol = sessionLike?.defaultSession?.protocol
  if (!protocol?.handle) return
  protocol.handle(ARTIFACT_PREVIEW_SCHEME, (request) => previewStore.handleProtocolRequest(request))
}

export function registerArtifactPreviewIpc(deps: {
  handle(channel: string, listener: (event: IpcMainInvokeEvent, ...args: any[]) => any): void
  requireSecurityRole(role: 'operator', action: string): void
  previewStore: ArtifactPreviewStore
}): void {
  deps.handle('artifactPreview:create', (_event, input: { source: string; kind: PreviewArtifactKind }) => {
    deps.requireSecurityRole('operator', 'preview generated artifacts')
    return deps.previewStore.create(input)
  })
  deps.handle('artifactPreview:release', (_event, token: string) => {
    deps.requireSecurityRole('operator', 'release artifact previews')
    deps.previewStore.release(token)
  })
}
