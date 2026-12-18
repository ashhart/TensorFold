export type SpeculativePayload = {
  tokens_per_round?: number | null; accepted_per_round?: number | null
  acceptance_ratio?: number | null; acceptance_pct?: number | null
  accepted_tokens?: number | null; drafted_tokens?: number | null
  decode_rounds?: number | null; generated_tokens?: number | null
}

export type PrefixCachePayload = {
  hit_ratio?: number | null; hit_pct?: number | null
  cached_tokens?: number | null; prompt_tokens?: number | null; computed_tokens?: number | null
  retained_states?: number | null; retained_bytes?: number | null; budget_bytes?: number | null
}

export type PhaseQueuePayload = {
  requests_prefilling?: number | null; requests_decoding?: number | null
  requests_waiting?: number | null; requests_paused?: number | null
  requests_running?: number | null; active_total?: number | null
}

export type ServingTelemetryPayload = {
  model?: string | null
  speculative?: SpeculativePayload | null
  prefix_cache?: PrefixCachePayload | null
  phase_queue?: PhaseQueuePayload | null
}

export type ServingTelemetryFallback = {
  model?: string | null
  draftAcceptance?: number | null
  promptCache?: { restored?: number | null; prompt?: number | null } | null
  streams?: { decoding?: number | null; prefilling?: number | null; paused?: number | null } | null
  waiting?: number | null; connections?: number | null; keptPrompts?: number | null
}

export type Tone = 'good' | 'accent' | 'warn' | 'muted'

export type SpeculativeHudModel = {
  available: boolean
  tokensPerRound: number | null; acceptedPerRound: number | null
  acceptanceRatio: number | null; acceptancePct: number | null
  acceptedTokens: number | null; draftedTokens: number | null
  decodeRounds: number | null; generatedTokens: number | null
  tokensPerRoundLabel: string; acceptanceLabel: string
  barPct: number; tone: Tone; detail: string; ariaLabel: string
}

export type PrefixCacheHudModel = {
  available: boolean
  hitRatio: number | null; hitPct: number | null
  cachedTokens: number | null; promptTokens: number | null; computedTokens: number | null
  retainedStates: number | null; retainedBytes: number | null; budgetBytes: number | null
  hitLabel: string; barPct: number; tone: Tone; detail: string; ariaLabel: string
}

export type PhaseQueueHudModel = {
  available: boolean
  prefilling: number | null; decoding: number | null; waiting: number | null
  paused: number | null; running: number | null; activeTotal: number | null
  prefillingLabel: string; decodingLabel: string; waitingLabel: string; pausedLabel: string
  headlineLabel: string; prefillingPct: number; decodingPct: number; waitingPct: number
  stateLabel: string; stateTone: Tone; detail: string; barAriaLabel: string
}

export type ServingTelemetryHudModel = {
  available: boolean; modelLabel: string; fallbackNote: string
  speculative: SpeculativeHudModel; prefixCache: PrefixCacheHudModel; phaseQueue: PhaseQueueHudModel
}

const MAX_SAFE_COUNT = Number.MAX_SAFE_INTEGER
const MAX_QUEUE_COUNT = 1_000_000_000
const MAX_TOKENS_PER_ROUND = 1024
const GIB = 1024 ** 3
const MIB = 1024 ** 2
const INVALID = Symbol('invalid')
const SAMPLE_RE = /^(?:tensorfold:)?([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?[ \t]+(\S+)(?:[ \t]+[+-]?\d+)?[ \t]*$/
const MODE_RE = /(?:^|[{,\s])mode="([^"]+)"/
const PROM_FLOAT_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/
const SCHED_MODES: Record<string, string> = {
  prefill_cache: 'scheduler_prefill_cache_tokens_total',
  prefill_compute: 'scheduler_prefill_compute_tokens_total',
  decode: 'scheduler_decode_tokens_total',
}

type Bag = Record<string, unknown>
const isRecord = (v: unknown): v is Bag => Boolean(v && typeof v === 'object' && !Array.isArray(v))
const asBag = (v: unknown): Bag => (isRecord(v) ? v : {})
const hasOwn = (obj: Bag, key: string): boolean => Object.prototype.hasOwnProperty.call(obj, key)

function cleanLabel(v: unknown, limit = 128): string {
  if (typeof v !== 'string') return ''
  let out = ''
  for (let i = 0; i < v.length; i++) {
    const code = v.charCodeAt(i)
    if (code >= 32 && code !== 127) out += v[i]
  }
  return out.trim().slice(0, limit)
}

function strictNonNegFloat(v: unknown, maxVal = MAX_SAFE_COUNT): number | null {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > maxVal) return null
  return v === 0 ? 0 : v
}

function strictNonNegInt(v: unknown, maxVal = MAX_SAFE_COUNT): number | null {
  if (typeof v !== 'number' || !Number.isFinite(v) || !Number.isInteger(v) || v < 0 || v > maxVal) return null
  return v === 0 ? 0 : v
}

const strictRatio = (v: unknown): number | null => strictNonNegFloat(v, 1)
const strictPctAsRatio = (v: unknown): number | null => {
  const pct = strictNonNegFloat(v, 100)
  return pct === null ? null : pct / 100
}

function safeRatio(num: number | null, den: number | null): number | null {
  if (num === null || den === null || den <= 0 || num > den) return null
  const r = num / den
  return Number.isFinite(r) && r >= 0 && r <= 1 ? r : null
}

function safeTokPerRound(tokens: number | null, rounds: number | null): number | null {
  if (tokens === null || rounds === null || rounds <= 0) return null
  const val = tokens / rounds
  return Number.isFinite(val) && val >= 0 && val <= MAX_TOKENS_PER_ROUND ? val : null
}

function pickField<T>(groups: readonly (readonly [Bag, readonly string[]])[], parse: (v: unknown) => T | null): { saw: boolean; value: T | null } {
  let saw = false
  for (const [bag, keys] of groups) {
    for (const key of keys) {
      if (!hasOwn(bag, key)) continue
      const raw = bag[key]
      if (raw === null || raw === undefined) { saw = true; continue }
      if (raw === INVALID) return { saw: true, value: null }
      return { saw: true, value: parse(raw) }
    }
  }
  return { saw, value: null }
}

function proportionalTenths(values: readonly [number, number, number]): [number, number, number] {
  const maxVal = Math.max(values[0], values[1], values[2])
  if (!Number.isFinite(maxVal) || maxVal <= 0) return [0, 0, 0]
  const scaled = values.map((v) => v / maxVal)
  const sum = scaled[0] + scaled[1] + scaled[2]
  if (!Number.isFinite(sum) || sum <= 0) return [0, 0, 0]
  const exact = scaled.map((v) => (v / sum) * 1000)
  const floors = exact.map((e) => Math.floor(e))
  let rem = 1000 - (floors[0] + floors[1] + floors[2])
  const order = [0, 1, 2].sort((a, b) => (exact[b] - floors[b]) - (exact[a] - floors[a]))
  for (let i = 0; i < order.length && rem > 0; i++) { floors[order[i]] += 1; rem -= 1 }
  return [floors[0] / 10, floors[1] / 10, floors[2] / 10]
}

export function escapeHtml(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;')
}

export function formatTokPerRound(val: number | null | undefined): string {
  const clean = strictNonNegFloat(val, MAX_TOKENS_PER_ROUND)
  return clean === null ? '—' : `${clean.toFixed(2)} tok/round`
}

export function formatRatioPct(ratio: number | null | undefined): string {
  const clean = strictRatio(ratio)
  return clean === null ? '—' : `${(clean * 100).toFixed(1)}%`
}

export function formatCompactCount(n: number | null | undefined): string {
  const clean = strictNonNegInt(n)
  if (clean === null) return '—'
  if (clean >= 1e12) return `${(clean / 1e12).toFixed(1)}T`
  if (clean >= 1e9) return `${(clean / 1e9).toFixed(1)}B`
  if (clean >= 1e6) return `${(clean / 1e6).toFixed(1)}M`
  if (clean >= 1e4) return `${(clean / 1e3).toFixed(1)}k`
  return clean.toLocaleString('en-US')
}

export function formatQueueCount(n: number | null | undefined): string {
  const clean = strictNonNegInt(n, MAX_QUEUE_COUNT)
  if (clean === null) return '—'
  if (clean >= 1e6) return `${(clean / 1e6).toFixed(1)}M`
  if (clean >= 1e4) return `${(clean / 1e3).toFixed(1)}k`
  return clean.toLocaleString('en-US')
}

export function formatBytesBrief(bytes: number | null | undefined): string {
  const clean = strictNonNegInt(bytes)
  if (clean === null) return '—'
  if (clean >= GIB) return `${(clean / GIB).toFixed(1)} GiB`
  if (clean >= MIB) return `${(clean / MIB).toFixed(1)} MiB`
  if (clean >= 1024) return `${Math.round(clean / 1024)} KiB`
  return `${clean} B`
}

export function parsePrometheusMetricsText(text: unknown): Bag {
  if (typeof text !== 'string' || !text) return {}
  const out: Bag = {}
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue
    const match = SAMPLE_RE.exec(trimmed)
    if (!match) continue
    const [, name, labels, rawVal] = match
    const hasLabels = Boolean(labels && labels.slice(1, -1).trim())
    let target = name
    if (hasLabels) {
      if (name !== 'scheduler_tokens_total') continue
      const modeMatch = MODE_RE.exec(labels)
      if (!modeMatch || !hasOwn(SCHED_MODES, modeMatch[1])) continue
      target = SCHED_MODES[modeMatch[1]]
    }
    if (!PROM_FLOAT_RE.test(rawVal)) {
      out[target] = INVALID
      continue
    }
    const parsed = Number(rawVal)
    if (!Number.isFinite(parsed) || parsed < 0 || parsed > MAX_SAFE_COUNT) {
      out[target] = INVALID
      continue
    }
    const clean = parsed === 0 ? 0 : parsed
    if (hasLabels) {
      const prev = out[target]
      if (prev === INVALID || !Number.isInteger(clean)) out[target] = INVALID
      else if (typeof prev === 'number') out[target] = clean > MAX_SAFE_COUNT - prev ? INVALID : prev + clean
      else out[target] = clean
    } else {
      out[target] = clean
    }
  }
  return out
}

function parseSpeculative(root: Bag, m: Bag, fallback?: ServingTelemetryFallback): SpeculativeHudModel {
  const spec = asBag(root.speculative)
  const dec = asBag(root.decode)
  const fbDraft = fallback && fallback.draftAcceptance !== undefined ? { draft_acceptance: fallback.draftAcceptance } : {}
  const acc = pickField([[spec, ['accepted_tokens', 'accepted']], [root, ['mtp_accepted_total', 'spec_decode_num_accepted_tokens_total', 'accepted_total', 'spec_accepted_tokens']], [m, ['mtp_accepted_total', 'spec_decode_num_accepted_tokens_total']]], strictNonNegInt)
  const drf = pickField([[spec, ['drafted_tokens', 'drafted']], [root, ['mtp_drafted_total', 'spec_decode_num_draft_tokens_total', 'drafted_total', 'spec_drafted_tokens']], [m, ['mtp_drafted_total', 'spec_decode_num_draft_tokens_total']]], strictNonNegInt)
  const rnd = pickField([[spec, ['decode_rounds', 'rounds']], [root, ['decode_rounds_total', 'spec_decode_rounds_total', 'spec_rounds_total', 'draft_rounds_total', 'decode_rounds']], [m, ['decode_rounds_total', 'spec_decode_rounds_total', 'spec_rounds_total', 'draft_rounds_total']]], strictNonNegInt)
  const gen = pickField([[spec, ['generated_tokens', 'completion_tokens']], [root, ['generation_tokens_total', 'completion_tokens_total']], [m, ['generation_tokens_total', 'completion_tokens_total']]], strictNonNegInt)
  const tpr = pickField([[spec, ['tokens_per_round', 'spec_tokens_per_round']], [dec, ['tokens_per_round']], [root, ['spec_tokens_per_round', 'spec_accept_tokens_per_round', 'accepted_tokens_per_round', 'tokens_per_round', 'spec_tok_per_round']], [m, ['spec_tokens_per_round', 'spec_accept_tokens_per_round', 'spec_decode_tokens_per_round', 'tokens_per_round']]], (v) => strictNonNegFloat(v, MAX_TOKENS_PER_ROUND))
  const ratio = pickField([[spec, ['acceptance_ratio', 'acceptance_rate']], [dec, ['spec_accept_ratio']], [root, ['spec_accept_ratio', 'spec_acceptance_ratio', 'draft_acceptance', 'acceptance_rate']], [m, ['spec_accept_ratio', 'spec_acceptance_ratio']], [fbDraft, ['draft_acceptance']]], strictRatio)
  const pct = pickField([[spec, ['acceptance_pct']], [root, ['spec_accept_pct', 'spec_acceptance_pct']], [m, ['spec_accept_pct']]], strictPctAsRatio)
  const available = acc.saw || drf.saw || rnd.saw || tpr.saw || ratio.saw || pct.saw
  let tokensPerRound: number | null = null
  if (tpr.saw) tokensPerRound = tpr.value
  else if (gen.saw) tokensPerRound = safeTokPerRound(gen.value, rnd.value)
  else if (acc.value !== null && rnd.value !== null && rnd.value > 0) {
    const derived = 1 + acc.value / rnd.value
    tokensPerRound = Number.isFinite(derived) && derived <= MAX_TOKENS_PER_ROUND ? derived : null
  }
  const acceptedPerRound = safeTokPerRound(acc.value, rnd.value)
  const acceptanceRatio = ratio.saw ? ratio.value : pct.saw ? pct.value : safeRatio(acc.value, drf.value)
  const acceptancePct = acceptanceRatio === null ? null : acceptanceRatio * 100
  const barPct = acceptancePct === null ? 0 : Math.min(100, Math.max(0, Math.round(acceptancePct * 10) / 10))
  const tone: Tone = acceptancePct === null ? 'muted' : acceptancePct >= 65 ? 'good' : acceptancePct >= 35 ? 'accent' : 'warn'
  const parts: string[] = []
  if (acc.value !== null && drf.value !== null) parts.push(`${formatCompactCount(acc.value)} / ${formatCompactCount(drf.value)} drafts`)
  if (rnd.value !== null) parts.push(`${formatCompactCount(rnd.value)} rounds`)
  const detail = parts.length ? parts.join(' · ') : (available ? 'Waiting for verified decode rounds' : 'Speculative metrics not reported')
  const tokensPerRoundLabel = formatTokPerRound(tokensPerRound)
  const acceptanceLabel = formatRatioPct(acceptanceRatio)
  return {
    available, tokensPerRound, acceptedPerRound, acceptanceRatio, acceptancePct,
    acceptedTokens: acc.value, draftedTokens: drf.value, decodeRounds: rnd.value, generatedTokens: gen.value,
    tokensPerRoundLabel, acceptanceLabel, barPct, tone, detail,
    ariaLabel: `Speculative acceptance: ${tokensPerRoundLabel}, accept ratio ${acceptanceLabel}`,
  }
}

function parsePrefixCache(root: Bag, m: Bag, fallback?: ServingTelemetryFallback): PrefixCacheHudModel {
  const pc = asBag(root.prefix_cache)
  const reuse = asBag(root.prefill_reuse)
  const promptCache = asBag(root.prompt_cache)
  const fbCache = fallback?.promptCache ? { restored: fallback.promptCache.restored, prompt: fallback.promptCache.prompt } : {}
  const fbStates = fallback && fallback.keptPrompts !== undefined ? { kept_prompts: fallback.keptPrompts } : {}
  const ratio = pickField([[pc, ['hit_ratio', 'ratio']], [reuse, ['ratio']], [root, ['prefix_cache_hit_ratio', 'prefix_cache_reuse_ratio']], [m, ['prefix_cache_hit_ratio', 'prefix_cache_reuse_ratio']]], strictRatio)
  const pct = pickField([[pc, ['hit_pct']], [root, ['prefix_cache_hit_pct', 'prompt_cache_hit_pct']], [m, ['prefix_cache_hit_pct']]], strictPctAsRatio)
  const cached = pickField([[pc, ['cached_tokens', 'hits_tokens']], [promptCache, ['restored']], [root, ['prompt_tokens_cached_total', 'prefix_cache_hits_total', 'cached_tokens_total']], [m, ['prompt_tokens_cached_total', 'prefix_cache_hits_total']], [fbCache, ['restored']]], strictNonNegInt)
  const prompt = pickField([[pc, ['prompt_tokens', 'queries_tokens']], [promptCache, ['prompt']], [root, ['prompt_tokens_total', 'prefix_cache_queries_total']], [m, ['prompt_tokens_total', 'prefix_cache_queries_total']], [fbCache, ['prompt']]], strictNonNegInt)
  const sc = pickField([[reuse, ['prefill_cache']], [m, ['scheduler_prefill_cache_tokens_total']]], strictNonNegInt)
  const sp = pickField([[reuse, ['prefill_compute']], [m, ['scheduler_prefill_compute_tokens_total']]], strictNonNegInt)
  const hits = pickField([[promptCache, ['hits']], [pc, ['hits']]], strictNonNegInt)
  const misses = pickField([[promptCache, ['misses']], [pc, ['misses']]], strictNonNegInt)
  const states = pickField([[pc, ['retained_states']], [promptCache, ['states']], [root, ['prompt_cache_states', 'kept_prompts']], [m, ['prompt_cache_states']], [fbStates, ['kept_prompts']]], strictNonNegInt)
  const heldBytes = pickField([[pc, ['retained_bytes']], [promptCache, ['bytes']], [root, ['prompt_cache_bytes']], [m, ['prompt_cache_bytes']]], strictNonNegInt)
  const budgetBytes = pickField([[pc, ['budget_bytes']], [promptCache, ['budget_bytes']], [root, ['prompt_cache_budget_bytes']], [m, ['prompt_cache_budget_bytes']]], strictNonNegInt)
  const available = ratio.saw || pct.saw || cached.saw || (sc.saw && sp.saw) || (hits.saw && misses.saw) || states.saw || heldBytes.saw || budgetBytes.saw
  let cachedTokens = cached.value
  let promptTokens = prompt.value
  let computedTokens: number | null = null
  if (cached.saw) {
    if (cachedTokens !== null && promptTokens !== null && cachedTokens <= promptTokens) computedTokens = promptTokens - cachedTokens
  } else if (sc.saw || sp.saw) {
    cachedTokens = sc.value
    computedTokens = sp.value
    promptTokens = sc.value !== null && sp.value !== null && sc.value + sp.value <= MAX_SAFE_COUNT ? sc.value + sp.value : null
  }
  let hitRatio: number | null = null
  if (ratio.saw) hitRatio = ratio.value
  else if (pct.saw) hitRatio = pct.value
  else if (cached.saw || (sc.saw && sp.saw)) hitRatio = safeRatio(cachedTokens, promptTokens)
  else if (hits.saw && misses.saw && hits.value !== null && misses.value !== null) {
    const total = hits.value + misses.value
    hitRatio = safeRatio(hits.value, total <= MAX_SAFE_COUNT ? total : null)
  }
  const hitPct = hitRatio === null ? null : hitRatio * 100
  const barPct = hitPct === null ? 0 : Math.min(100, Math.max(0, Math.round(hitPct * 10) / 10))
  const tone: Tone = hitPct === null ? 'muted' : hitPct >= 60 ? 'good' : hitPct >= 25 ? 'accent' : 'warn'
  const parts: string[] = []
  if (cachedTokens !== null && promptTokens !== null) parts.push(`${formatCompactCount(cachedTokens)} / ${formatCompactCount(promptTokens)} prompt tok`)
  if (states.value !== null) parts.push(`${formatCompactCount(states.value)} states`)
  if (heldBytes.value !== null && budgetBytes.value !== null) parts.push(`${formatBytesBrief(heldBytes.value)} / ${formatBytesBrief(budgetBytes.value)}`)
  const detail = parts.length ? parts.join(' · ') : (available ? 'No prompt lookups recorded yet' : 'Prefix cache metrics not reported')
  const hitLabel = formatRatioPct(hitRatio)
  return {
    available, hitRatio, hitPct, cachedTokens, promptTokens, computedTokens,
    retainedStates: states.value, retainedBytes: heldBytes.value, budgetBytes: budgetBytes.value,
    hitLabel, barPct, tone, detail, ariaLabel: `Prefix-cache hit ratio: ${hitLabel}`,
  }
}

function parsePhaseQueue(root: Bag, m: Bag, fallback?: ServingTelemetryFallback): PhaseQueueHudModel {
  const pq = asBag(root.phase_queue)
  const q = Object.keys(pq).length ? pq : asBag(root.queue)
  const streams = asBag(root.streams)
  const live = asBag(root.live)
  const fbStreams = fallback?.streams ? { prefilling: fallback.streams.prefilling, decoding: fallback.streams.decoding, paused: fallback.streams.paused } : {}
  const fbQueue: Bag = {}
  if (fallback && fallback.waiting !== undefined) fbQueue.waiting = fallback.waiting
  if (fallback && fallback.connections !== undefined) fbQueue.running = fallback.connections
  const parseQ = (v: unknown) => strictNonNegInt(v, MAX_QUEUE_COUNT)
  const pre = pickField([[q, ['requests_prefilling', 'prefilling']], [root, ['requests_prefilling', 'num_requests_prefilling']], [m, ['requests_prefilling', 'num_requests_prefilling']], [live, ['requests_prefilling', 'prefilling']], [streams, ['prefilling', 'filling']], [fbStreams, ['prefilling']]], parseQ)
  const dec = pickField([[q, ['requests_decoding', 'decoding']], [root, ['requests_decoding', 'num_requests_decoding']], [m, ['requests_decoding', 'num_requests_decoding']], [live, ['requests_decoding', 'decoding']], [streams, ['decoding']], [fbStreams, ['decoding']]], parseQ)
  const wait = pickField([[q, ['requests_waiting', 'waiting']], [root, ['requests_waiting', 'num_requests_waiting']], [m, ['requests_waiting', 'num_requests_waiting']], [live, ['waiting']], [fbQueue, ['waiting']]], parseQ)
  const pause = pickField([[q, ['requests_paused', 'paused']], [root, ['requests_paused']], [m, ['requests_paused']], [streams, ['paused']], [fbStreams, ['paused']]], parseQ)
  const run = pickField([[q, ['requests_running', 'running']], [root, ['requests_running', 'num_requests_running']], [m, ['requests_running', 'num_requests_running']], [fbQueue, ['running']]], parseQ)
  const available = pre.saw || dec.saw || wait.saw || pause.saw || run.saw
  const activeTotal = pre.value !== null && dec.value !== null ? pre.value + dec.value + (pause.value ?? 0) : run.value
  const [prefillingPct, decodingPct, waitingPct] = proportionalTenths([pre.value ?? 0, dec.value ?? 0, wait.value ?? 0])
  const prefillingLabel = formatQueueCount(pre.value)
  const decodingLabel = formatQueueCount(dec.value)
  const waitingLabel = formatQueueCount(wait.value)
  const pausedLabel = formatQueueCount(pause.value)
  const headlineLabel = pre.value === null && dec.value === null ? '—' : `${prefillingLabel} prefill · ${decodingLabel} decode`
  let stateLabel = 'Unavailable'
  let stateTone: Tone = 'muted'
  if (pre.value !== null || dec.value !== null) {
    const p = pre.value ?? 0
    const d = dec.value ?? 0
    const w = wait.value ?? 0
    if (p === 0 && d === 0 && w === 0) { stateLabel = 'Idle'; stateTone = 'muted' }
    else if (p > d) { stateLabel = 'Prefill-heavy'; stateTone = 'accent' }
    else if (d > 0) { stateLabel = 'Decoding'; stateTone = 'good' }
    else { stateLabel = 'Queued'; stateTone = 'warn' }
  } else if (available) {
    stateLabel = 'Partial'
  }
  const detailParts = [`Waiting ${waitingLabel}`]
  if (pause.value !== null && pause.value > 0) detailParts.push(`Paused ${pausedLabel}`)
  if (activeTotal !== null) detailParts.push(`Active ${formatQueueCount(activeTotal)}`)
  const detail = available ? detailParts.join(' · ') : 'Per-phase queue gauges not reported'
  return {
    available, prefilling: pre.value, decoding: dec.value, waiting: wait.value, paused: pause.value,
    running: run.value, activeTotal, prefillingLabel, decodingLabel, waitingLabel, pausedLabel,
    headlineLabel, prefillingPct, decodingPct, waitingPct, stateLabel, stateTone, detail,
    barAriaLabel: `Per-phase queue: prefilling ${prefillingLabel}, decoding ${decodingLabel}, waiting ${waitingLabel}`,
  }
}

export function buildServingTelemetryModel(raw: unknown, fallback?: ServingTelemetryFallback): ServingTelemetryHudModel {
  const fromText = typeof raw === 'string' ? parsePrometheusMetricsText(raw) : {}
  const obj = isRecord(raw) ? raw : {}
  const root = isRecord(obj.serving_telemetry) ? obj.serving_telemetry : obj
  const metricsBag = Object.keys(fromText).length ? fromText : asBag(obj.metrics)
  const legacyFallback = raw === null || raw === undefined ? fallback : undefined
  const speculative = parseSpeculative(root, metricsBag, legacyFallback)
  const prefixCache = parsePrefixCache(root, metricsBag, legacyFallback)
  const phaseQueue = parsePhaseQueue(root, metricsBag, legacyFallback)
  const available = speculative.available || prefixCache.available || phaseQueue.available
  const modelLabel = cleanLabel(root.model || obj.model || fallback?.model, 128)
  return {
    available, modelLabel,
    fallbackNote: available ? '' : 'Speculative acceptance, prefix-cache reuse, and per-phase queue gauges are not reported by this engine.',
    speculative, prefixCache, phaseQueue,
  }
}

export function renderServingTelemetryHtml(raw: unknown, fallback?: ServingTelemetryFallback): string {
  const hud = buildServingTelemetryModel(raw, fallback)
  if (!hud.available) {
    return `<section class="card serving-hud serving-hud-idle" data-hud="serving-telemetry"><div class="serving-hud-head"><b>Serving Phase &amp; Reuse</b><div class="serving-hud-pills"><span class="live-hud-pill muted">Unavailable</span></div></div><p class="small muted">${escapeHtml(hud.fallbackNote)}</p></section>`
  }
  const modelTag = hud.modelLabel ? `<span class="live-hud-tag serving-hud-model">${escapeHtml(hud.modelLabel)}</span>` : ''
  const phasePill = `<span class="live-hud-pill ${hud.phaseQueue.stateTone}" data-hud-phase-state="${escapeHtml(hud.phaseQueue.stateLabel.toLowerCase())}">${escapeHtml(hud.phaseQueue.stateLabel)}</span>`
  const specPill = hud.speculative.tokensPerRound !== null ? `<span class="live-hud-pill mono" data-hud-spec-pill>${escapeHtml(hud.speculative.tokensPerRoundLabel)}</span>` : ''
  const cachePill = hud.prefixCache.hitRatio !== null ? `<span class="live-hud-pill mono" data-hud-cache-pill>${escapeHtml(hud.prefixCache.hitLabel)} prefix hit</span>` : ''
  const specTile = `<div class="serving-hud-tile" data-hud-metric="speculative"><div class="serving-hud-tile-head"><span>Speculative Acceptance</span><span class="mono small">${escapeHtml(hud.speculative.acceptanceLabel)}</span></div><div class="serving-hud-val mono">${escapeHtml(hud.speculative.tokensPerRoundLabel)}</div><div class="serving-hud-track" role="img" aria-label="${escapeHtml(hud.speculative.ariaLabel)}"><i class="serving-hud-fill tone-${hud.speculative.tone}" style="width:${hud.speculative.barPct}%"></i></div><div class="serving-hud-cap small muted">${escapeHtml(hud.speculative.detail)}</div></div>`
  const cacheTile = `<div class="serving-hud-tile" data-hud-metric="prefix-cache"><div class="serving-hud-tile-head"><span>Prefix-Cache Hit Ratio</span><span class="mono small">${hud.prefixCache.retainedStates !== null ? `${escapeHtml(formatCompactCount(hud.prefixCache.retainedStates))} states` : '—'}</span></div><div class="serving-hud-val mono">${escapeHtml(hud.prefixCache.hitLabel)}</div><div class="serving-hud-track" role="img" aria-label="${escapeHtml(hud.prefixCache.ariaLabel)}"><i class="serving-hud-fill tone-${hud.prefixCache.tone}" style="width:${hud.prefixCache.barPct}%"></i></div><div class="serving-hud-cap small muted">${escapeHtml(hud.prefixCache.detail)}</div></div>`
  const phaseTile = `<div class="serving-hud-tile" data-hud-metric="phase-queue"><div class="serving-hud-tile-head"><span>Per-Phase Queue</span><span class="mono small">wait ${escapeHtml(hud.phaseQueue.waitingLabel)}</span></div><div class="serving-hud-val mono">${escapeHtml(hud.phaseQueue.headlineLabel)}</div><div class="bar3 serving-phase-bar" role="img" aria-label="${escapeHtml(hud.phaseQueue.barAriaLabel)}"><i class="phase-prefill" style="width:${hud.phaseQueue.prefillingPct}%"></i><i class="phase-decode" style="width:${hud.phaseQueue.decodingPct}%"></i><i class="phase-wait" style="width:${hud.phaseQueue.waitingPct}%"></i></div><div class="legend small serving-hud-legend"><span><i class="phase-prefill"></i> Prefill ${escapeHtml(hud.phaseQueue.prefillingLabel)}</span><span><i class="phase-decode"></i> Decode ${escapeHtml(hud.phaseQueue.decodingLabel)}</span><span><i class="phase-wait"></i> Wait ${escapeHtml(hud.phaseQueue.waitingLabel)}</span></div></div>`
  return `<section class="card serving-hud" data-hud="serving-telemetry"><div class="serving-hud-head"><div class="live-hud-title"><b>Serving Phase &amp; Reuse</b>${modelTag}</div><div class="serving-hud-pills">${phasePill}${specPill}${cachePill}</div></div><div class="serving-hud-grid">${specTile}${cacheTile}${phaseTile}</div></section>`
}
