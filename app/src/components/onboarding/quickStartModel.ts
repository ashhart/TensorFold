import type { EngineInstalledModel, EngineSnapshot, PullProgress, SuggestedModel } from '../../lib/types'

const GIB = 1024 ** 3
const DEFAULT_BUDGET_RATIO = 0.7
const RAISED_POLICY_RATIO = 0.85
const TIGHT_RAM_THRESHOLD_BYTES = 16 * GIB
const EASY_HEADROOM_MIN_BYTES = 2 * GIB
const EASY_SMALL_HEADROOM_BYTES = 1 * GIB
const MAX_MESSAGE_CHARS = 180

export type QuickStartLocale = 'en' | 'es'
export type QuickStartFitLevel = 'easy' | 'tight' | 'needs-ram' | 'unknown'
export type QuickStartActionState = 'ready-installed' | 'download' | 'downloading' | 'retry' | 'offline-blocked' | 'engine-unavailable'
export type CodingAgentId = 'claude-code' | 'codex' | 'cursor' | 'opencode'

export interface CodingAgentCommand {
  id: CodingAgentId
  label: string
  command: string
  statusText: string
  ready: boolean
}

export interface QuickStartHardware {
  chip: string
  totalMemoryBytes: number | null
  qualificationPoolBytes: number | null
  budgetBytes: number | null
  loweredQualification: boolean
  known: boolean
  tightRam: boolean
  summary: string
}

export interface QuickStartCandidate {
  repo: string
  revision: string | null
  title: string
  alias: string
  note: string
  estimatedMemoryBytes: number
  estimatedMemoryLabel: string
  fitLevel: QuickStartFitLevel
  fitBadge: string
  fitReason: string
  requiresPolicyChange: boolean
  installed: boolean
  pull: PullProgress | null
  pullPercent: number | null
  actionState: QuickStartActionState
  ctaLabel: string
  canAct: boolean
  score: number
}

export interface QuickStartPlan {
  locale: QuickStartLocale
  hardware: QuickStartHardware
  recommended: QuickStartCandidate
  alternatives: QuickStartCandidate[]
  agents: CodingAgentCommand[]
  offline: boolean
  engineAvailable: boolean
  tightRamNotice: string | null
  unknownHardwareNotice: string | null
  offlineNotice: string | null
  pullFailureNotice: string | null
}

interface CuratedProfile {
  repo: string
  revision: string | null
  title: string
  alias: string
  note: string
  estimatedMemoryBytes: number
  capabilityRank: number
}

const CURATED_PROFILES: readonly CuratedProfile[] = [
  { repo: 'mlx-community/Qwen3.5-2B-MLX-4bit', revision: '93760be4f1f69842a46bc13dbdc0f19e291392a3', title: 'Qwen3.5-2B', alias: 'qwen3.5-2b', note: 'Fast 4-bit checkpoint for everyday chat and coding on most machines.', estimatedMemoryBytes: Math.round(2.8 * GIB), capabilityRank: 1 },
  { repo: 'TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit', revision: null, title: 'Nemotron 3.5 Lightning 30B-A3B', alias: 'nemotron-3.5-lightning', note: 'High-speed coding and tool model with built-in drafting.', estimatedMemoryBytes: Math.round(20.5 * GIB), capabilityRank: 2 },
  { repo: 'TensorFold/Qwen3.8-27B-MLX-4bit', revision: null, title: 'Qwen3.8-27B', alias: 'qwen3.8-27b', note: '27B chat, code, and vision checkpoint with DFlash2 drafting.', estimatedMemoryBytes: Math.round(23.0 * GIB), capabilityRank: 3 },
  { repo: 'TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP', revision: null, title: 'Qwen3.8 Flash Next', alias: 'qwen3.8-flash-next', note: '6-bit flagship checkpoint with multi-token drafting for 256 GB workstations.', estimatedMemoryBytes: Math.round(158.0 * GIB), capabilityRank: 4 },
]

export const CODING_AGENTS: readonly { id: CodingAgentId; label: string; command: string }[] = [
  { id: 'claude-code', label: 'Claude Code', command: 'tensorfold setup claude-code' },
  { id: 'codex', label: 'Codex', command: 'tensorfold setup codex' },
  { id: 'cursor', label: 'Cursor', command: 'tensorfold setup cursor' },
  { id: 'opencode', label: 'OpenCode', command: 'tensorfold setup opencode' },
]

export const QUICKSTART_STRINGS = {
  en: {
    kicker: '#1 Recommended for your hardware',
    estimatedMemory: 'Estimated memory',
    fitAria: 'Hardware fit: {badge}',
    fitEasy: 'Fits easily',
    fitTight: 'Tight fit',
    fitNeedsRam: 'Needs more RAM',
    fitUnknown: 'Compact default',
    reasonInstalledTooBig: 'Needs about {est} of memory, above this machine\x27s engine admission limit.',
    reasonUnknown: 'Estimated {est} memory use; sized conservatively until hardware RAM is reported.',
    reasonEasy: 'Uses ~{est} within your {limit} engine admission limit with room for context.',
    reasonTight: 'Uses ~{est} within your {limit} engine admission limit; runs with shorter context and light background apps.',
    reasonNeedsPolicy: 'Needs ~{est}, above your current {limit} admission limit (would require raising the engine memory limit in Settings).',
    reasonNeedsQual: 'Needs ~{est}, above the active {limit} qualification admission limit.',
    reasonNeedsRam: 'Needs ~{est}, which exceeds this machine\x27s {limit} engine admission limit.',
    ctaDownloadChat: 'Download & Start Chatting',
    ctaStartChat: 'Start Chatting',
    ctaDownloadServer: 'Download & Open Server',
    ctaOpenServer: 'Open Server',
    ctaRetry: 'Retry Download',
    ctaVerifying: 'Verifying download...',
    ctaQueued: 'Queued for download...',
    ctaDownloadingPct: 'Downloading... {pct}%',
    ctaDownloading: 'Downloading...',
    ctaOfflineRetry: 'Offline — connect to retry',
    ctaOfflineBlocked: 'Offline — download unavailable',
    ctaUnavailable: 'Built-in engine unavailable',
    cancel: 'Cancel',
    browseAll: 'Browse all models',
    progressAria: 'Downloading {title}',
    agentsHeading: '1-Click Connect Coding Agents',
    agentsSubheading: 'Run in your terminal after setup to connect instantly',
    agentsListAria: 'Coding agent setup commands',
    agentReady: 'Ready to connect',
    agentCopyHint: 'Copy CLI setup',
    copy: 'Copy',
    copied: 'Copied',
    copyAria: 'Copy {label} setup command: {command}',
    copiedAnnouncement: 'Copied {label} setup command: {command}',
    manualCopyAnnouncement: 'Select and copy {label} setup command manually: {command}',
    thisMachine: 'This machine',
    unknownSize: 'Unknown',
    hwSummaryRam: '{chip} · {ram} RAM ({limit} limit)',
    hwSummaryQual: '{chip} · {pool} qualification budget ({limit} limit)',
    hwSummaryLimit: '{chip} · {limit} model limit',
    hwSummaryDetecting: '{chip} · Memory detecting',
    noticeTightRam: 'Under 16 GB RAM detected: prioritizing a lightweight 4-bit checkpoint for responsive local chat.',
    noticeUnknownHw: 'Hardware memory was not reported yet. Starting with a compact checkpoint that runs on most machines.',
    noticeOffline: 'Offline mode detected. Reconnect to download new models, or use a model already stored on this machine.',
    noticeCancelledPartial: 'Download was cancelled ({received} received). Click Retry Download to resume.',
    noticeCancelled: 'Download was cancelled. Click Retry Download to try again.',
    noticeFailed: 'Download failed. Click Retry Download to try again.',
    noticeFailedDetail: 'Download failed ({diagnostic}: {detail}). Click Retry Download to try again.',
    diagnosticLabel: 'Diagnostic, original text',
    errDownloadStart: 'Download could not start.',
    errDownloadCancel: 'Download could not be cancelled.',
    noteInstalled: 'Already downloaded on this machine.',
  },
  es: {
    kicker: '#1 recomendado para tu equipo',
    estimatedMemory: 'Memoria estimada',
    fitAria: 'Ajuste de hardware: {badge}',
    fitEasy: 'Cabe con holgura',
    fitTight: 'Ajuste justo',
    fitNeedsRam: 'Necesita más RAM',
    fitUnknown: 'Opción compacta',
    reasonInstalledTooBig: 'Necesita unos {est} de memoria, por encima del límite de admisión del motor en este equipo.',
    reasonUnknown: 'Uso estimado de {est}; se elige un modelo compacto hasta detectar la memoria del equipo.',
    reasonEasy: 'Usa ~{est} dentro de tu límite de admisión de {limit}, con margen para el contexto.',
    reasonTight: 'Usa ~{est} dentro de tu límite de admisión de {limit}; funciona con contexto corto y pocas apps abiertas.',
    reasonNeedsPolicy: 'Necesita ~{est}, por encima de tu límite de admisión actual de {limit} (requeriría subir el límite del motor en Ajustes).',
    reasonNeedsQual: 'Necesita ~{est}, por encima del límite de admisión de calificación activo de {limit}.',
    reasonNeedsRam: 'Necesita ~{est}, por encima del límite de admisión de {limit} en este equipo.',
    ctaDownloadChat: 'Descargar y empezar a chatear',
    ctaStartChat: 'Empezar a chatear',
    ctaDownloadServer: 'Descargar y abrir servidor',
    ctaOpenServer: 'Abrir servidor',
    ctaRetry: 'Reintentar descarga',
    ctaVerifying: 'Verificando descarga...',
    ctaQueued: 'En cola para descargar...',
    ctaDownloadingPct: 'Descargando... {pct}%',
    ctaDownloading: 'Descargando...',
    ctaOfflineRetry: 'Sin conexión — conéctate para reintentar',
    ctaOfflineBlocked: 'Sin conexión — descarga no disponible',
    ctaUnavailable: 'Motor integrado no disponible',
    cancel: 'Cancelar',
    browseAll: 'Ver todos los modelos',
    progressAria: 'Descargando {title}',
    agentsHeading: 'Conectar agentes de código en 1 clic',
    agentsSubheading: 'Ejecútalo en tu terminal tras configurar para conectar al instante',
    agentsListAria: 'Comandos de configuración de agentes de código',
    agentReady: 'Listo para conectar',
    agentCopyHint: 'Copiar comando CLI',
    copy: 'Copiar',
    copied: 'Copiado',
    copyAria: 'Copiar comando de {label}: {command}',
    copiedAnnouncement: 'Se copió el comando de {label}: {command}',
    manualCopyAnnouncement: 'Selecciona y copia manualmente el comando de {label}: {command}',
    thisMachine: 'Este equipo',
    unknownSize: 'Desconocida',
    hwSummaryRam: '{chip} · {ram} RAM (límite {limit})',
    hwSummaryQual: '{chip} · {pool} presupuesto de calificación (límite {limit})',
    hwSummaryLimit: '{chip} · límite de modelo {limit}',
    hwSummaryDetecting: '{chip} · Detectando memoria',
    noticeTightRam: 'Se detectaron menos de 16 GB de RAM: se prioriza un modelo ligero de 4 bits para chatear con fluidez.',
    noticeUnknownHw: 'Aún no se informó la memoria del equipo. Se inicia con un modelo compacto compatible con la mayoría de equipos.',
    noticeOffline: 'Modo sin conexión detectado. Vuelve a conectarte para descargar modelos nuevos o usa uno ya guardado en este equipo.',
    noticeCancelledPartial: 'La descarga se canceló ({received} recibidos). Pulsa Reintentar descarga para continuar.',
    noticeCancelled: 'La descarga se canceló. Pulsa Reintentar descarga para intentarlo de nuevo.',
    noticeFailed: 'La descarga falló. Pulsa Reintentar descarga para intentarlo de nuevo.',
    noticeFailedDetail: 'La descarga falló ({diagnostic}: {detail}). Pulsa Reintentar descarga para intentarlo de nuevo.',
    diagnosticLabel: 'Diagnóstico, texto original',
    errDownloadStart: 'No se pudo iniciar la descarga.',
    errDownloadCancel: 'No se pudo cancelar la descarga.',
    noteInstalled: 'Ya descargado en este equipo.',
  },
} as const

export type QuickStartTextKey = keyof typeof QUICKSTART_STRINGS.en

export function normalizeQuickStartLocale(locale?: string | null): QuickStartLocale {
  return typeof locale === 'string' && /^es(?:[-_]|$)/i.test(locale.trim()) ? 'es' : 'en'
}

function isolateParam(value: string | number): string {
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : ''
  return value.replace(/[\u0000-\u001f\u202a-\u202e\u2066-\u2069]/g, ' ').slice(0, 400)
}

export function quickStartText(
  locale: string | null | undefined,
  key: QuickStartTextKey,
  params: Record<string, string | number> = {},
): string {
  const lang = normalizeQuickStartLocale(locale)
  const template: string = QUICKSTART_STRINGS[lang][key]
  return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (match, name) => (
    Object.hasOwn(params, name) ? isolateParam(params[name]) : match
  ))
}

export function sanitizeMemoryBytes(value: number | null | undefined): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value > Number.MAX_SAFE_INTEGER) {
    return null
  }
  return Math.floor(value)
}

export function formatMemoryGiB(bytes: number | null | undefined, locale?: string | null): string {
  const safe = sanitizeMemoryBytes(bytes)
  if (safe === null) return quickStartText(locale, 'unknownSize')
  const gib = safe / GIB
  if (gib >= 100) return `${Math.round(gib)} GB`
  return `${gib.toFixed(1)} GB`
}

function cleanText(raw: string | null | undefined, fallback: string): string {
  if (typeof raw !== 'string') return fallback
  const collapsed = raw.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim()
  if (!collapsed) return fallback
  return collapsed.length > MAX_MESSAGE_CHARS ? `${collapsed.slice(0, MAX_MESSAGE_CHARS - 3)}...` : collapsed
}

function deriveAlias(repo: string): string {
  const known = CURATED_PROFILES.find((item) => item.repo === repo)
  if (known) return known.alias
  const tail = repo.split('/').pop() ?? repo
  const slug = tail.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '')
  return slug || 'default'
}

function safePullPercent(pull: PullProgress | null): number | null {
  if (!pull) return null
  const total = sanitizeMemoryBytes(pull.totalBytes)
  if (total === null) return null
  const receivedRaw = typeof pull.receivedBytes === 'number' && Number.isFinite(pull.receivedBytes)
    ? Math.max(0, pull.receivedBytes)
    : 0
  const pct = Math.max(0, Math.min(100, Math.round((receivedRaw / total) * 100)))
  if (receivedRaw < total && pull.state !== 'verifying' && pull.state !== 'done') return Math.min(99, pct)
  return pct
}

export function resolveQuickStartHardware(
  engine: EngineSnapshot | null | undefined,
  locale?: string | null,
): QuickStartHardware {
  const status = engine?.status
  const chip = cleanText(status?.hardware?.chip, quickStartText(locale, 'thisMachine'))
  const totalMemoryBytes = sanitizeMemoryBytes(status?.totalMemoryBytes)
  const rawQualification = sanitizeMemoryBytes(status?.memoryBudgetBytes)
  const qualificationPoolBytes = rawQualification !== null && totalMemoryBytes !== null
    ? Math.min(rawQualification, totalMemoryBytes)
    : rawQualification
  const effectivePoolBytes = qualificationPoolBytes ?? totalMemoryBytes
  const loweredQualification = qualificationPoolBytes !== null
    && totalMemoryBytes !== null
    && qualificationPoolBytes < totalMemoryBytes

  // Prefer the engine\x27s admission limit (memoryLimitBytes) over the raw qualification pool (memoryBudgetBytes).
  const rawLimit = sanitizeMemoryBytes(status?.memoryLimitBytes)
  const capBound = loweredQualification ? qualificationPoolBytes : totalMemoryBytes
  const clampedLimit = rawLimit !== null && capBound !== null ? Math.min(rawLimit, capBound) : rawLimit
  const budgetBytes = clampedLimit ?? (effectivePoolBytes !== null ? Math.floor(effectivePoolBytes * DEFAULT_BUDGET_RATIO) : null)
  const known = budgetBytes !== null
  const tightRam = effectivePoolBytes !== null
    ? effectivePoolBytes < TIGHT_RAM_THRESHOLD_BYTES
    : budgetBytes !== null && budgetBytes < Math.floor(TIGHT_RAM_THRESHOLD_BYTES * DEFAULT_BUDGET_RATIO)

  const summary = loweredQualification && qualificationPoolBytes !== null && budgetBytes !== null
    ? quickStartText(locale, 'hwSummaryQual', { chip, pool: formatMemoryGiB(qualificationPoolBytes, locale), limit: formatMemoryGiB(budgetBytes, locale) })
    : totalMemoryBytes !== null && budgetBytes !== null
      ? quickStartText(locale, 'hwSummaryRam', { chip, ram: formatMemoryGiB(totalMemoryBytes, locale), limit: formatMemoryGiB(budgetBytes, locale) })
      : budgetBytes !== null
        ? quickStartText(locale, 'hwSummaryLimit', { chip, limit: formatMemoryGiB(budgetBytes, locale) })
        : quickStartText(locale, 'hwSummaryDetecting', { chip })

  return { chip, totalMemoryBytes, qualificationPoolBytes, budgetBytes, loweredQualification, known, tightRam, summary }
}

function evaluateFit(
  estimatedMemoryBytes: number,
  hardware: QuickStartHardware,
  installed: EngineInstalledModel | null,
  locale: QuickStartLocale,
): { fitLevel: QuickStartFitLevel; fitBadge: string; fitReason: string; requiresPolicyChange: boolean } {
  const est = formatMemoryGiB(estimatedMemoryBytes, locale)
  if (installed?.fitsMemory === false) {
    return {
      fitLevel: 'needs-ram',
      fitBadge: quickStartText(locale, 'fitNeedsRam'),
      fitReason: quickStartText(locale, 'reasonInstalledTooBig', { est }),
      requiresPolicyChange: false,
    }
  }
  if (!hardware.known || hardware.budgetBytes === null) {
    return {
      fitLevel: 'unknown',
      fitBadge: quickStartText(locale, 'fitUnknown'),
      fitReason: quickStartText(locale, 'reasonUnknown', { est }),
      requiresPolicyChange: false,
    }
  }
  const limit = hardware.budgetBytes
  const limitLabel = formatMemoryGiB(limit, locale)
  if (estimatedMemoryBytes <= limit) {
    const headroom = limit - estimatedMemoryBytes
    const easy = (headroom >= EASY_HEADROOM_MIN_BYTES && estimatedMemoryBytes <= limit * 0.9)
      || (headroom >= EASY_SMALL_HEADROOM_BYTES && estimatedMemoryBytes <= limit * 0.78)
    if (easy) {
      return {
        fitLevel: 'easy',
        fitBadge: quickStartText(locale, 'fitEasy'),
        fitReason: quickStartText(locale, 'reasonEasy', { est, limit: limitLabel }),
        requiresPolicyChange: false,
      }
    }
    return {
      fitLevel: 'tight',
      fitBadge: quickStartText(locale, 'fitTight'),
      fitReason: quickStartText(locale, 'reasonTight', { est, limit: limitLabel }),
      requiresPolicyChange: false,
    }
  }
  const pool = hardware.qualificationPoolBytes ?? hardware.totalMemoryBytes
  const policyChangePossible = !hardware.loweredQualification
    && pool !== null
    && estimatedMemoryBytes <= Math.floor(pool * RAISED_POLICY_RATIO)
  return {
    fitLevel: 'needs-ram',
    fitBadge: quickStartText(locale, 'fitNeedsRam'),
    fitReason: hardware.loweredQualification
      ? quickStartText(locale, 'reasonNeedsQual', { est, limit: limitLabel })
      : policyChangePossible
        ? quickStartText(locale, 'reasonNeedsPolicy', { est, limit: limitLabel })
        : quickStartText(locale, 'reasonNeedsRam', { est, limit: limitLabel }),
    requiresPolicyChange: policyChangePossible,
  }
}

function resolveAction(
  installed: boolean,
  pull: PullProgress | null,
  percent: number | null,
  offline: boolean,
  engineAvailable: boolean,
  minimal: boolean,
  locale: QuickStartLocale,
): { actionState: QuickStartActionState; ctaLabel: string; canAct: boolean } {
  if (installed) {
    return {
      actionState: engineAvailable ? 'ready-installed' : 'engine-unavailable',
      ctaLabel: engineAvailable
        ? quickStartText(locale, minimal ? 'ctaOpenServer' : 'ctaStartChat')
        : quickStartText(locale, 'ctaUnavailable'),
      canAct: engineAvailable,
    }
  }
  if (pull && (pull.state === 'queued' || pull.state === 'running' || pull.state === 'verifying')) {
    const label = pull.state === 'verifying'
      ? quickStartText(locale, 'ctaVerifying')
      : pull.state === 'queued'
        ? quickStartText(locale, 'ctaQueued')
        : percent !== null
          ? quickStartText(locale, 'ctaDownloadingPct', { pct: percent })
          : quickStartText(locale, 'ctaDownloading')
    return { actionState: 'downloading', ctaLabel: label, canAct: false }
  }
  if (!engineAvailable) {
    return { actionState: 'engine-unavailable', ctaLabel: quickStartText(locale, 'ctaUnavailable'), canAct: false }
  }
  if (pull && (pull.state === 'failed' || pull.state === 'cancelled')) {
    if (offline) {
      return { actionState: 'offline-blocked', ctaLabel: quickStartText(locale, 'ctaOfflineRetry'), canAct: false }
    }
    return { actionState: 'retry', ctaLabel: quickStartText(locale, 'ctaRetry'), canAct: true }
  }
  if (offline) {
    return { actionState: 'offline-blocked', ctaLabel: quickStartText(locale, 'ctaOfflineBlocked'), canAct: false }
  }
  return {
    actionState: 'download',
    ctaLabel: quickStartText(locale, minimal ? 'ctaDownloadServer' : 'ctaDownloadChat'),
    canAct: true,
  }
}

function fitPriority(level: QuickStartFitLevel): number {
  if (level === 'easy') return 4
  if (level === 'tight') return 3
  if (level === 'unknown') return 2
  return 1
}

function mergeCandidates(engine: EngineSnapshot | null | undefined, locale: QuickStartLocale) {
  const installedMap = new Map<string, EngineInstalledModel>()
  for (const item of engine?.installed ?? []) if (item.repo) installedMap.set(item.repo, item)
  const suggestionMap = new Map<string, SuggestedModel>()
  for (const item of engine?.suggestions ?? []) if (item.repo) suggestionMap.set(item.repo, item)
  const seen = new Set<string>()
  const merged: Array<{
    repo: string; revision: string | null; title: string; alias: string; note: string
    estimatedMemoryBytes: number; capabilityRank: number; installed: EngineInstalledModel | null
  }> = []

  for (const profile of CURATED_PROFILES) {
    seen.add(profile.repo)
    const inst = installedMap.get(profile.repo) ?? null
    const sugg = suggestionMap.get(profile.repo) ?? null
    const weights = sanitizeMemoryBytes(inst?.weightsBytes)
    const est = sanitizeMemoryBytes(inst?.memoryFloorBytes)
      ?? (weights !== null ? Math.round(weights * 1.25) : null)
      ?? profile.estimatedMemoryBytes
    merged.push({
      repo: profile.repo,
      revision: sugg?.revision ?? profile.revision,
      title: cleanText(inst?.title ?? sugg?.title, profile.title),
      alias: profile.alias,
      note: cleanText(sugg?.note, profile.note),
      estimatedMemoryBytes: est,
      capabilityRank: profile.capabilityRank,
      installed: inst,
    })
  }
  for (const inst of engine?.installed ?? []) {
    if (!inst.repo || seen.has(inst.repo)) continue
    seen.add(inst.repo)
    const weights = sanitizeMemoryBytes(inst.weightsBytes)
    const est = sanitizeMemoryBytes(inst.memoryFloorBytes) ?? (weights !== null ? Math.round(weights * 1.25) : null) ?? Math.round(4.0 * GIB)
    merged.push({
      repo: inst.repo,
      revision: null,
      title: cleanText(inst.title, inst.repo),
      alias: deriveAlias(inst.repo),
      note: quickStartText(locale, 'noteInstalled'),
      estimatedMemoryBytes: est,
      capabilityRank: 2,
      installed: inst,
    })
  }
  return merged
}

export function buildQuickStartPlan(input: {
  engine: EngineSnapshot | null | undefined
  offline?: boolean
  modelReady?: boolean
  minimal?: boolean
  locale?: string | null
  diagnosticLabel?: string
}): QuickStartPlan {
  const locale = normalizeQuickStartLocale(input.locale)
  const offline = Boolean(input.offline)
  const minimal = Boolean(input.minimal)
  const engineAvailable = input.engine?.status.available !== false
  const hardware = resolveQuickStartHardware(input.engine, locale)
  const pullsByRepo = new Map<string, PullProgress>()
  for (const pull of input.engine?.pulls ?? []) {
    if (pull.repo && !pullsByRepo.has(pull.repo)) pullsByRepo.set(pull.repo, pull)
  }

  const candidates: QuickStartCandidate[] = mergeCandidates(input.engine, locale).map((entry) => {
    const fit = evaluateFit(entry.estimatedMemoryBytes, hardware, entry.installed, locale)
    const pull = pullsByRepo.get(entry.repo) ?? null
    const percent = safePullPercent(pull)
    const installed = entry.installed !== null
    const action = resolveAction(installed, pull, percent, offline, engineAvailable, minimal, locale)
    const fitRank = fitPriority(fit.fitLevel)
    const installedBonus = installed && fit.fitLevel !== 'needs-ram' ? 100 : 0
    // Prefer the strongest permitted checkpoint; when nothing fits or hardware is unknown, prefer the smallest.
    const tierScore = fit.fitLevel === 'easy' || fit.fitLevel === 'tight'
      ? entry.capabilityRank * 10
      : -entry.capabilityRank * 10
    const score = fitRank * 1000 + installedBonus + tierScore
    return {
      repo: entry.repo,
      revision: entry.revision,
      title: entry.title,
      alias: entry.alias,
      note: entry.note,
      estimatedMemoryBytes: entry.estimatedMemoryBytes,
      estimatedMemoryLabel: formatMemoryGiB(entry.estimatedMemoryBytes, locale),
      fitLevel: fit.fitLevel,
      fitBadge: fit.fitBadge,
      fitReason: fit.fitReason,
      requiresPolicyChange: fit.requiresPolicyChange,
      installed,
      pull,
      pullPercent: percent,
      actionState: action.actionState,
      ctaLabel: action.ctaLabel,
      canAct: action.canAct,
      score,
    }
  })

  candidates.sort((a, b) => b.score - a.score || a.estimatedMemoryBytes - b.estimatedMemoryBytes || a.repo.localeCompare(b.repo))
  const recommended = candidates[0]
  const alternatives = candidates.slice(1, 3)

  const agentReady = Boolean(input.modelReady || input.engine?.status.state === 'ready' || recommended.installed)
  const agents: CodingAgentCommand[] = CODING_AGENTS.map((agent) => ({
    ...agent,
    ready: agentReady,
    statusText: quickStartText(locale, agentReady ? 'agentReady' : 'agentCopyHint'),
  }))

  const tightRamNotice = hardware.tightRam ? quickStartText(locale, 'noticeTightRam') : null
  const unknownHardwareNotice = !hardware.known ? quickStartText(locale, 'noticeUnknownHw') : null
  const offlineNotice = offline && !recommended.installed ? quickStartText(locale, 'noticeOffline') : null

  let pullFailureNotice: string | null = null
  if (recommended.pull && !recommended.installed) {
    if (recommended.pull.state === 'cancelled') {
      const partial = sanitizeMemoryBytes(recommended.pull.receivedBytes)
      pullFailureNotice = partial !== null
        ? quickStartText(locale, 'noticeCancelledPartial', { received: formatMemoryGiB(partial, locale) })
        : quickStartText(locale, 'noticeCancelled')
    } else if (recommended.pull.state === 'failed') {
      const detail = cleanText(recommended.pull.message, '')
      const diag = cleanText(input.diagnosticLabel, quickStartText(locale, 'diagnosticLabel'))
      pullFailureNotice = detail
        ? quickStartText(locale, 'noticeFailedDetail', { diagnostic: diag, detail })
        : quickStartText(locale, 'noticeFailed')
    }
  }

  return { locale, hardware, recommended, alternatives, agents, offline, engineAvailable, tightRamNotice, unknownHardwareNotice, offlineNotice, pullFailureNotice }
}
