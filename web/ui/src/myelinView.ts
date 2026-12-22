// Pure view-model helpers for the Myelin screens: no React, DOM or network imports.

export type HiveConfigView = {
  registry_url: string
  auto_pull: boolean
  auto_publish: boolean
  auto_activate_verified: boolean
  idle_cadence_s: number
  thermal_budget_ms_per_min: number
}

type HardwareInput = { chip?: string | null; chip_norm?: string | null; backend?: string | null } | null
type TargetInput = {
  kind?: string | null
  arch?: string | null
  role?: string | null
  phase?: string | null
  n?: number | null
  k?: number | null
  bits?: number | null
  group?: number | null
} | null
type ProofInput = {
  bit_exact?: boolean | null
  baseline_us?: number | null
  active_us?: number | null
  gain_pct?: number | null
  active_tgem?: number | null
  active_occ?: number | null
  witness_calls?: number | null
  receipt_hash?: string | null
  bundle_sha256?: string | null
} | null

export type HiveGenomeInput = {
  genome_id?: string | null
  published_at?: number | null
  publisher_pubkey?: string | null
  signed?: boolean | null
  hardware?: HardwareInput
  target?: TargetInput
  dna?: string | null
  code_sha256?: string | null
  proof?: ProofInput
  verifications?: number | null
  source_origin?: string | null
  matches_live?: boolean | null
  live_target?: { kind?: string | null; id?: number | null } | null
}

export type HiveDaemonView = {
  running: boolean
  ticks: number
  last_tick_ts: number
  last_sync_ts: number
  auto_activated: number
  auto_published: number
  budget_used_ms_last_60s: number
  budget_cap_ms_per_min: number
  budget_throttled: boolean
  last_error: string
  last_model_key: string
}

export type HiveStatusInput = {
  enabled?: boolean | null
  message?: string | null
  publisher_pubkey?: string | null
  pinned_publishers?: Array<string | null> | null
  config?: Partial<HiveConfigView> | null
  daemon?: Partial<HiveDaemonView> | null
  peers_connected?: number | null
  total_genomes?: number | null
  matched_genomes?: number | null
  genomes?: Array<HiveGenomeInput | null> | null
  recent_verifications?: unknown[] | null
}

export type HiveGenomeView = {
  genome_id: string
  chip: string
  backend: string
  chipLabel: string
  publisherPubkey: string
  publisherShort: string
  sourceOrigin: string
  signed: boolean
  signedLabel: string
  role: string
  targetLabel: string
  dna: string
  gainLabel: string
  timingLabel: string
  verifications: number
  consensusLabel: string
  bundleSha256: string
  bundleShort: string
  matchesLive: boolean
  liveTargetLabel: string
  verifyLabel: string
}

export type HiveView = {
  enabled: boolean
  message: string
  settingsHint: string
  statusLabel: string
  config: HiveConfigView
  daemon: HiveDaemonView
  publisherPubkey: string
  publisherShort: string
  pinnedPublishers: string[]
  peersConnected: number
  totalGenomes: number
  matchedGenomes: number
  genomes: HiveGenomeView[]
  registryUrl: string
  canConfigure: boolean
  canSync: boolean
  canPublish: boolean
  canVerify: boolean
  canTick: boolean
}

export type RuntimeView = {
  chip: string
  backend: string
  chipLabel: string
  synthesizerNote: string
}

export const HIVE_OFF_FALLBACK = 'the Myelin Hive is off: turn it on in Settings (Myelin Hive) to publish, pull or activate genomes'

const text = (value: unknown): string => (typeof value === 'string' ? value.trim() : '')

const finite = (value: unknown, fallback: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback

const whole = (value: unknown, fallback: number): number => Math.trunc(finite(value, fallback))

export const inspectGraphPayload = (): Record<string, never> => ({})

export function formatEpochMs(ms: number | null | undefined): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) return 'never'
  return `${new Date(ms).toISOString().slice(0, 19).replace('T', ' ')} UTC`
}

export function normalizeHiveConfig(cfg?: Partial<HiveConfigView> | null): HiveConfigView {
  return {
    registry_url: text(cfg?.registry_url),
    auto_pull: cfg?.auto_pull === true,
    auto_publish: cfg?.auto_publish === true,
    auto_activate_verified: cfg?.auto_activate_verified === true,
    idle_cadence_s: finite(cfg?.idle_cadence_s, 30),
    thermal_budget_ms_per_min: finite(cfg?.thermal_budget_ms_per_min, 5000),
  }
}

export function normalizeHiveDaemon(daemon?: Partial<HiveDaemonView> | null): HiveDaemonView {
  return {
    running: daemon?.running === true,
    ticks: whole(daemon?.ticks, 0),
    last_tick_ts: whole(daemon?.last_tick_ts, 0),
    last_sync_ts: whole(daemon?.last_sync_ts, 0),
    auto_activated: whole(daemon?.auto_activated, 0),
    auto_published: whole(daemon?.auto_published, 0),
    budget_used_ms_last_60s: finite(daemon?.budget_used_ms_last_60s, 0),
    budget_cap_ms_per_min: finite(daemon?.budget_cap_ms_per_min, 5000),
    budget_throttled: daemon?.budget_throttled === true,
    last_error: text(daemon?.last_error),
    last_model_key: text(daemon?.last_model_key),
  }
}

export function normalizeHiveGenome(g?: HiveGenomeInput | null): HiveGenomeView {
  const hw = g?.hardware && typeof g.hardware === 'object' ? g.hardware : null
  const target = g?.target && typeof g.target === 'object' ? g.target : null
  const proof = g?.proof && typeof g.proof === 'object' ? g.proof : null
  const chip = text(hw?.chip) || text(hw?.chip_norm) || 'unknown chip'
  const backend = text(hw?.backend)
  const pubkey = text(g?.publisher_pubkey)
  const role = text(target?.role) || 'kernel'
  const kind = text(target?.kind)
  const phase = text(target?.phase)
  const targetBits = kind === 'matmul'
    ? `${target?.n ?? '?'}×${target?.k ?? '?'} q${target?.bits ?? '?'}g${target?.group ?? '?'}${phase ? ` ${phase}` : ''}`
    : kind ? `K=${target?.k ?? '?'}` : 'shape not reported'
  const gain = typeof proof?.gain_pct === 'number' && Number.isFinite(proof.gain_pct) ? proof.gain_pct : null
  const baselineUs = typeof proof?.baseline_us === 'number' && Number.isFinite(proof.baseline_us) ? proof.baseline_us : null
  const activeUs = typeof proof?.active_us === 'number' && Number.isFinite(proof.active_us) ? proof.active_us : null
  const bundle = text(proof?.bundle_sha256)
  const verifications = whole(g?.verifications, 0)
  const matchesLive = g?.matches_live === true
  const signed = g?.signed === true
  const liveKind = text(g?.live_target?.kind)
  const liveId = g?.live_target?.id
  const liveTargetLabel = liveKind && typeof liveId === 'number' ? `${liveKind}#${liveId}` : ''
  return {
    genome_id: text(g?.genome_id) || 'unknown-genome',
    chip,
    backend,
    chipLabel: backend ? `${chip} · ${backend}` : chip,
    publisherPubkey: pubkey,
    publisherShort: pubkey.length > 12 ? `${pubkey.slice(0, 12)}…` : pubkey,
    sourceOrigin: text(g?.source_origin) || 'local',
    signed,
    signedLabel: signed ? 'Ed25519 ✓' : 'unsigned',
    role,
    targetLabel: `${role} · ${targetBits}`,
    dna: text(g?.dna) || '—',
    gainLabel: gain === null ? '—' : `${gain >= 0 ? '+' : ''}${gain.toFixed(1)}%`,
    timingLabel: baselineUs !== null && activeUs !== null ? `${baselineUs.toFixed(1)}→${activeUs.toFixed(1)} µs` : '—',
    verifications,
    consensusLabel: `✓ ${verifications} node${verifications === 1 ? '' : 's'}`,
    bundleSha256: bundle,
    bundleShort: bundle ? bundle.slice(0, 12) : '—',
    matchesLive,
    liveTargetLabel,
    verifyLabel: matchesLive ? 'Verify & Activate' : 'Different Chip/Shape',
  }
}

export function normalizeHiveStatus(h?: HiveStatusInput | null): HiveView {
  const enabled = h?.enabled === true
  const config = normalizeHiveConfig(h?.config)
  const daemon = normalizeHiveDaemon(h?.daemon)
  const genomes = Array.isArray(h?.genomes) ? h.genomes.map((g) => normalizeHiveGenome(g)) : []
  const message = text(h?.message) || (enabled ? '' : HIVE_OFF_FALLBACK)
  const publisherPubkey = text(h?.publisher_pubkey)
  const pinnedPublishers = Array.isArray(h?.pinned_publishers)
    ? h.pinned_publishers.map((key) => text(key)).filter(Boolean)
    : []
  return {
    enabled,
    message,
    settingsHint: enabled ? '' : 'Enable Myelin Hive and pin publisher keys in Settings → Engine.',
    statusLabel: enabled ? 'Hive on' : 'Hive off',
    config,
    daemon,
    publisherPubkey,
    publisherShort: publisherPubkey.length > 12 ? `${publisherPubkey.slice(0, 12)}…` : publisherPubkey,
    pinnedPublishers,
    peersConnected: whole(h?.peers_connected, 0),
    totalGenomes: whole(h?.total_genomes, genomes.length),
    matchedGenomes: whole(h?.matched_genomes, 0),
    genomes,
    registryUrl: config.registry_url,
    canConfigure: enabled,
    canSync: enabled,
    canPublish: enabled,
    canVerify: enabled,
    canTick: enabled,
  }
}

export function runtimeView(status?: { chip?: string | null; backend?: string | null } | null): RuntimeView {
  const chip = text(status?.chip) || 'unknown chip'
  const rawBackend = text(status?.backend).toLowerCase()
  const namedBackend = rawBackend.startsWith('metal') ? 'metal'
    : rawBackend.startsWith('cuda') ? 'cuda'
      : rawBackend === 'hip' || rawBackend.startsWith('rocm') ? 'rocm'
        : rawBackend
  const chipLower = chip.toLowerCase()
  const inferredBackend = /apple|\bm[1-9]\b|iphone|ipad|\bmac/.test(chipLower) ? 'metal'
    : /nvidia|geforce|rtx|gtx|tesla|quadro|dgx|gb10|blackwell|hopper|ada/.test(chipLower) ? 'cuda'
      : /amd|instinct|radeon|\bmi[0-9]+\b/.test(chipLower) ? 'rocm'
        : ''
  const backend = namedBackend || inferredBackend
  const chipLabel = chip === 'unknown chip' ? (backend || chip) : (backend ? `${chip} · ${backend}` : chip)
  const synthesizerNote = backend === 'cuda' || backend === 'rocm'
    ? `Metal-only synthesizer: kernel self-synthesis is unavailable on ${backend.toUpperCase()}; Day-0 and byte-checked Hive activation still use the engine's exactness check.`
    : ''
  return { chip, backend, chipLabel, synthesizerNote }
}
