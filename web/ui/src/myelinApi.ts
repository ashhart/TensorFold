// Client types and /engine + /api calls for TensorFold Myelin Open-Kernel Sandbox & Self-Synthesizer.
import { authHeaders } from './api'
import { inspectGraphPayload } from './myelinView'

export type MyelinShape = {
  id: number
  role: string
  phase: 'decode' | 'prefill'
  n: number
  k: number
  bits: number
  group: number
  sk: number
  calls: number
  last_rows: number
  weight_mb: number
  state: 'discovered' | 'compiling' | 'benchmarking' | 'evolved' | 'optimal' | 'foraging' | 'proven'
  stage: number
  gen?: number
  explored?: number
  space?: number
  tested: number
  promotions: number
  bit_exact: boolean
  baseline_us: number
  active_us: number
  roofline_us: number
  achieved_gbs: number
  bw_pct: number
  ai?: number
  base_gflops?: number
  active_gflops?: number
  base_occ?: number
  active_occ?: number
  base_tgem?: number
  active_tgem?: number
  gain_pct: number
  compile_ms: number
  has_source: boolean
  custom?: boolean
  witness_calls?: number
  witness_proven?: boolean
  journal_depth?: number
  tx_id?: number
  code_sha256?: string
  baseline_dna: string
  active_dna: string
}

export type MyelinOpenKernel = {
  id: number
  kind: string
  entry: string
  k: number
  n: number
  xs: boolean
  calls: number
  evolved: boolean
  custom: boolean
  witness_calls: number
  witness_proven: boolean
  journal_depth: number
  tx_id: number
  code_sha256: string
  baseline_us: number
  active_us: number
  gain_pct: number
  base_tgem: number
  active_tgem: number
  base_occ: number
  active_occ: number
  bit_exact: boolean
  label: string
}

export type MyelinModelProfile = {
  sampled: boolean
  rounds: number
  ts: number
  total_us: number
  buckets: {
    matmuls_us: number
    matmuls_pct: number
    deltanet_us: number
    deltanet_pct: number
    attention_us: number
    attention_pct: number
    norm_mlp_us: number
    norm_mlp_pct: number
    glue_us: number
    glue_pct: number
  }
  classes: { name: string; calls: number; us: number; pct: number }[]
}

export type MyelinEvent = {
  seq: number
  ts: number
  kind: 'discovered' | 'compiled' | 'promoted' | 'rejected' | 'cached' | 'policy' | 'mode_change' | 'reset' | 'transfer' | 'breed' | 'forage'
  shape_id: number
  donor_id?: number
  label: string
  dna: string
  compile_ms: number
  baseline_us: number
  candidate_us: number
  gain_pct: number
  bit_exact: boolean
  message: string
}

export type MyelinSpeedPoint = {
  ts: number
  decode_tps?: number
  prefill_tps?: number
  evolved: number
  mode: 'myelin' | 'baseline'
}

export type MyelinStatus = {
  enabled: boolean
  mode: 'myelin' | 'baseline'
  continuous?: boolean
  message?: string
  paused?: boolean
  uptime_ms?: number
  activity?: string
  chip?: string
  backend?: string
  live?: { shape_id: number; origin: string; dna: string }
  model?: string
  chip_gbs?: number
  chip_tflops?: number
  peak_gbs?: number
  cache_hits?: number
  commit_every?: number
  commit_baseline?: number
  commit_gain_pct?: number
  summary?: {
    shapes: number
    evolved: number
    proven?: number
    max_gen?: number
    explored?: number
    space_total?: number
    compiled: number
    promoted: number
    rejected: number
    transfers?: number
    breeds?: number
    forage_wins?: number
    exact_checks: number
    exact_passes: number
    overall_gain_pct: number
    baseline_decode_tps: number
    latest_decode_tps: number
    peak_decode_tps?: number
    baseline_prefill_tps: number
    latest_prefill_tps: number
    peak_prefill_tps?: number
  }
  shapes?: MyelinShape[]
  open_kernels?: MyelinOpenKernel[]
  model_profile?: MyelinModelProfile
  receipts?: { verified: boolean; total_tx: number; retained: number; head_hash: string }
  speed?: MyelinSpeedPoint[]
  prefill_speed?: MyelinSpeedPoint[]
  events?: MyelinEvent[]
}

export type MyelinLineageStep = {
  gen: number
  origin: string
  us: number
  gain_pct: number
  donor_id?: number
  dna: string
}

export type MyelinSource = {
  id: number
  target_kind?: 'matmul' | 'open'
  role: string
  entry?: string
  phase?: string
  dna: string
  baseline_dna?: string
  baseline_us?: number
  active_us?: number
  base_occ?: number
  active_occ?: number
  base_tgem?: number
  active_tgem?: number
  launch_tg?: [number, number, number]
  launch_tgem?: number
  gen?: number
  bit_exact: boolean
  gain_pct: number
  custom?: boolean
  witness_calls?: number
  journal_depth?: number
  tx_id?: number
  code_sha256?: string
  row_mult?: number
  tile_mult?: number
  sg_m?: number
  compact_m1?: boolean
  inline_sums?: boolean
  lineage?: MyelinLineageStep[]
  source: string
}

export type MyelinInstallResult = {
  ok: boolean
  installed: boolean
  outcome: string
  tx_id: number
  target_kind: 'matmul' | 'open'
  target_id: number
  target: string
  label: string
  code_sha256: string
  compile_ms: number
  total_ms: number
  passed_exact: boolean
  bit_exact: boolean
  max_abs_err: number
  baseline_us: number
  candidate_us: number
  gain_pct: number
  base_tgem: number
  cand_tgem: number
  base_occ: number
  cand_occ: number
  journal_depth: number
  compiler_log: string
}

export type MyelinUninstallResult = {
  ok: boolean
  target_kind: 'matmul' | 'open'
  target_id: number
  tx_id: number
  restored_tx_id: number
  restored_sha256: string
  restored_dna: string
  undo_ms: number
  journal_depth: number
  message: string
}

export type MyelinCheckResult = {
  ok: boolean
  target_kind: 'matmul' | 'open'
  target_id: number
  target: string
  active_dna: string
  code_sha256: string
  custom: boolean
  evolved: boolean
  bit_exact: boolean
  witness_calls: number
  witness_status: 'proven' | 'zero_witness' | 'baseline'
  proven: boolean
  journal_depth: number
  baseline_us: number
  active_us: number
  gain_pct: number
  active_tgem: number
  active_occ: number
}

export type MyelinReceipt = {
  tx_id: number
  ts: number
  action: string
  target_kind: string
  target_id: number
  target: string
  origin: string
  dna: string
  code_sha256: string
  prev_hash: string
  hash: string
  compile_ms: number
  baseline_us: number
  candidate_us: number
  gain_pct: number
  bit_exact: boolean
  max_abs_err: number
  witness_calls: number
  tgem: number
  occ: number
  compiler_log: string
  note: string
}

export type MyelinReceiptsResponse = {
  verified: boolean
  total_tx: number
  retained: number
  head_hash: string
  receipts: MyelinReceipt[]
}

export type SynthAttempt = {
  iter: number
  ts: number
  target_kind: string
  target_id: number
  target_name: string
  model: string
  hypothesis: string
  label: string
  outcome: string
  installed: boolean
  tx_id: number
  compile_ms: number
  total_ms: number
  baseline_us: number
  candidate_us: number
  gain_pct: number
  bit_exact: boolean
  max_abs_err: number
  cand_tgem: number
  cand_occ: number
  code_sha256: string
  compiler_log: string
  diff_preview: string
}

export type SynthStatus = {
  config: {
    enabled: boolean
    target_kind: 'auto' | 'matmul' | 'open'
    target_id: number
    cadence_s: number
    endpoint_url: string
    model_name: string
    temperature: number
    force_if_exact: boolean
    has_api_key: boolean
  }
  busy: boolean
  phase: string
  live_target: string
  live_hypothesis: string
  last_error: string
  stats: { iterations: number; wins: number; compile_errors: number; exact_fails: number; best_gain_pct: number }
  attempts: SynthAttempt[]
}

export type BlockGraphNode = {
  id: number
  name: string
  op: string
  in: number
  out: number
  dram_kb: number
  fusible_with: string
  oracle: string
}

export type BlockGraphTemplate = {
  name: string
  mixer: string
  pos: string
  ffn: string
  layer_count: number
  nodes: BlockGraphNode[]
}

export type BlockGraphFusion = {
  id: string
  title: string
  ops: string
  dram_saved_kb_per_layer: number
  dram_saved_mb_per_tok: number
  layers_applied: number
  executable_pass: string
  status: string
  verified_oracle_us: number
  verified_fused_us: number
  verified_gain_pct: number
  bit_exact: boolean
}

export type MyelinBlockGraph = {
  valid: boolean
  error?: string
  day0_supported?: boolean
  day0_coverage_pct?: number
  arch?: string
  model_type?: string
  source_dir?: string
  layers?: number
  hidden?: number
  intermediate?: number
  vocab?: number
  heads?: number
  kv_heads?: number
  head_dim?: number
  experts?: number
  active_experts?: number
  quant_bits?: number
  quant_group?: number
  safetensors_indexed?: boolean
  safetensors_keys?: number
  inherited_capabilities?: string[]
  templates?: BlockGraphTemplate[]
  fusions?: BlockGraphFusion[]
}

export type FusionProofResult = {
  ok: boolean
  error?: string
  pass_id?: string
  width?: number
  compile_ms?: number
  oracle_dispatches?: number
  fused_dispatches?: number
  oracle_us?: number
  fused_us?: number
  gain_pct?: number
  bit_exact?: boolean
  oracle_tgem?: number
  fused_tgem?: number
  fused_occ?: number
  tx_id?: number
  code_sha256?: string
  note?: string
}

export type HiveConfig = {
  registry_url: string
  auto_pull: boolean
  auto_publish: boolean
  auto_activate_verified: boolean
  idle_cadence_s: number
  thermal_budget_ms_per_min: number
}

export type HiveDaemonStatus = {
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

export type HiveGenomeSummary = {
  genome_id: string
  published_at: number
  publisher_pubkey: string
  signed: boolean
  hardware?: { chip?: string; chip_norm?: string; backend?: string; bandwidth_gbs?: number; tflops?: number } | null
  target?: { kind?: string; arch?: string; role?: string; phase?: string; n?: number; k?: number; bits?: number; group?: number } | null
  dna?: string
  code_sha256?: string
  proof?: { bit_exact?: boolean; baseline_us?: number; active_us?: number; gain_pct?: number; active_tgem?: number; active_occ?: number; witness_calls?: number; receipt_hash?: string; bundle_sha256?: string } | null
  verifications: number
  source_origin: string
  matches_live: boolean
  live_target?: { kind: string; id: number } | null
}

export type HiveVerification = {
  ts?: number
  genome_id?: string
  target?: string
  outcome?: string
  installed?: boolean
  bit_exact?: boolean
  compile_ms?: number
  total_ms?: number
  gain_pct?: number
  tx_id?: number
}

export type HiveStatus = {
  enabled: boolean
  message?: string
  publisher_pubkey?: string
  pinned_publishers?: string[]
  config?: HiveConfig
  daemon?: HiveDaemonStatus
  peers_connected?: number
  total_genomes: number
  matched_genomes?: number
  genomes: HiveGenomeSummary[]
  recent_verifications?: HiveVerification[]
}

export type HiveConfigResult = HiveStatus | { ok: false; error: string }

export type HiveTickResult = {
  ok: boolean
  error?: string
  skipped?: string
  idle?: boolean
  chip?: string
  backend?: string
  synced?: unknown
  auto_activated?: string[]
  auto_published?: string[]
  budget_throttled?: boolean
  budget_used_ms?: number
}

async function call<T>(url: string, init?: RequestInit, timeoutMs = 25000): Promise<T> {
  const r = await fetch(url, {
    ...init,
    cache: 'no-store',
    signal: AbortSignal.timeout(timeoutMs),
    headers: { 'content-type': 'application/json', ...authHeaders(), ...(init?.headers ?? {}) },
  })
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
  return r.json() as Promise<T>
}

export const myelinApi = {
  status: () => call<MyelinStatus>('/engine/v1/myelin/status'),
  source: (id: number) => call<MyelinSource>(`/engine/v1/myelin/source?id=${id}`),
  sourceOpen: (openId: number) => call<MyelinSource>(`/engine/v1/myelin/source?open_id=${openId}`),
  receipts: () => call<MyelinReceiptsResponse>('/engine/v1/myelin/receipts'),
  install: (body: Record<string, unknown>) => call<MyelinInstallResult>('/engine/v1/myelin/install', { method: 'POST', body: JSON.stringify(body) }, 35000),
  uninstall: (body: { shape_id?: number; open_id?: number }) => call<MyelinUninstallResult>('/engine/v1/myelin/uninstall', { method: 'POST', body: JSON.stringify(body) }),
  check: (body: { shape_id?: number; open_id?: number }) => call<MyelinCheckResult>('/engine/v1/myelin/check', { method: 'POST', body: JSON.stringify(body) }),
  profile: () => call<{ ok: boolean; armed: boolean }>('/engine/v1/myelin/profile', { method: 'POST', body: '{}' }),
  setMode: (mode: 'myelin' | 'baseline') => call<{ ok: boolean }>('/engine/v1/myelin/mode', { method: 'POST', body: JSON.stringify({ mode }) }),
  setContinuous: (continuous: boolean) => call<{ ok: boolean }>('/engine/v1/myelin/mode', { method: 'POST', body: JSON.stringify({ continuous }) }),
  rollback: (rollback_id: number) => call<{ ok: boolean }>('/engine/v1/myelin/mode', { method: 'POST', body: JSON.stringify({ rollback_id }) }),
  step: () => call<{ ok: boolean }>('/engine/v1/myelin/step', { method: 'POST', body: '{}' }),
  reset: (clear_cache = false) => call<{ ok: boolean }>('/engine/v1/myelin/reset', { method: 'POST', body: JSON.stringify({ clear_cache }) }),
  synthStatus: () => call<SynthStatus>('/api/myelin/synth/status'),
  synthConfig: (patch: Record<string, unknown>) => call<SynthStatus>('/api/myelin/synth/config', { method: 'POST', body: JSON.stringify(patch) }),
  synthStep: (body?: { target_kind?: string; target_id?: number }) => call<{ ok: boolean; attempt?: SynthAttempt; error?: string; status: SynthStatus }>('/api/myelin/synth/step', { method: 'POST', body: JSON.stringify(body ?? {}) }, 120000),
  graph: () => call<MyelinBlockGraph>('/engine/v1/myelin/graph'),
  inspectGraph: () => call<MyelinBlockGraph>('/engine/v1/myelin/graph/inspect', { method: 'POST', body: JSON.stringify(inspectGraphPayload()) }),
  fuseGraph: (pass: string, width = 0) => call<FusionProofResult>('/engine/v1/myelin/graph/fuse', { method: 'POST', body: JSON.stringify({ pass, width }) }, 35000),
  hiveStatus: () => call<HiveStatus>('/api/myelin/hive/status'),
  hiveConfig: (patch: Record<string, unknown>) => call<HiveConfigResult>('/api/myelin/hive/config', { method: 'POST', body: JSON.stringify(patch) }),
  hivePublish: (body: { shape_id?: number; open_id?: number; all?: boolean }) => call<{ ok: boolean; published_count?: number; genome_id?: string; error?: string }>('/api/myelin/hive/publish', { method: 'POST', body: JSON.stringify(body) }),
  hiveVerify: (genome_id: string, force_if_exact = false) => call<{ ok: boolean; error?: string; verification?: { outcome: string; installed: boolean; bit_exact: boolean; total_ms: number; gain_pct: number; tx_id: number } }>('/api/myelin/hive/verify', { method: 'POST', body: JSON.stringify({ genome_id, force_if_exact }) }, 35000),
  hiveSync: (chip?: string) => call<{ ok: boolean; imported: number; rejected_tampered: number; sources_checked: string[] }>('/api/myelin/hive/sync', { method: 'POST', body: JSON.stringify({ chip: chip ?? '' }) }),
  hiveTick: (force_sync = false) => call<HiveTickResult>('/api/myelin/hive/tick', { method: 'POST', body: JSON.stringify({ force_sync }) }),
}
