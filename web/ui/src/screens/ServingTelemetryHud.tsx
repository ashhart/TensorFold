import type { EngineInfo } from '../api'
import {
  buildServingTelemetryModel,
  formatCompactCount,
  type ServingTelemetryFallback,
  type ServingTelemetryPayload,
} from '../servingTelemetryHud'

type Props = {
  engine?: EngineInfo | null
  telemetry?: ServingTelemetryPayload | Record<string, unknown> | string | null
}

function fallbackFromEngine(
  engine: EngineInfo | null | undefined,
  includeLegacyMetrics: boolean,
): ServingTelemetryFallback | undefined {
  if (!engine) return undefined
  const out: ServingTelemetryFallback = {
    model: engine.model_name ?? engine.model,
  }
  if (!includeLegacyMetrics) return out
  if (engine.draft_acceptance != null) out.draftAcceptance = engine.draft_acceptance
  if (engine.prompt_cache != null) out.promptCache = engine.prompt_cache
  if (engine.streams != null) {
    out.streams = engine.streams
    out.waiting = engine.waiting
  }
  if (engine.kept_prompts != null) out.keptPrompts = engine.kept_prompts
  return out
}

export default function ServingTelemetryHud({ engine, telemetry }: Props) {
  const source = telemetry !== undefined ? telemetry : (engine?.serving_telemetry ?? null)
  const includeLegacyMetrics = telemetry === undefined && source == null
  const hud = buildServingTelemetryModel(source, fallbackFromEngine(engine, includeLegacyMetrics))

  if (!hud.available) {
    return (
      <section className="card serving-hud serving-hud-idle" data-hud="serving-telemetry">
        <div className="serving-hud-head">
          <b>Serving Phase &amp; Reuse</b>
          <div className="serving-hud-pills">
            <span className="live-hud-pill muted">Unavailable</span>
          </div>
        </div>
        <p className="small muted" style={{ margin: '6px 0 0' }}>{hud.fallbackNote}</p>
      </section>
    )
  }

  return (
    <section className="card serving-hud" data-hud="serving-telemetry">
      <div className="serving-hud-head">
        <div className="live-hud-title">
          <b>Serving Phase &amp; Reuse</b>
          {hud.modelLabel && <span className="live-hud-tag serving-hud-model">{hud.modelLabel}</span>}
        </div>
        <div className="serving-hud-pills">
          <span
            className={`live-hud-pill ${hud.phaseQueue.stateTone}`}
            data-hud-phase-state={hud.phaseQueue.stateLabel.toLowerCase()}
          >
            {hud.phaseQueue.stateLabel}
          </span>
          {hud.speculative.tokensPerRound !== null && (
            <span className="live-hud-pill mono" data-hud-spec-pill="">
              {hud.speculative.tokensPerRoundLabel}
            </span>
          )}
          {hud.prefixCache.hitRatio !== null && (
            <span className="live-hud-pill mono" data-hud-cache-pill="">
              {hud.prefixCache.hitLabel} prefix hit
            </span>
          )}
        </div>
      </div>

      <div className="serving-hud-grid">
        <div className="serving-hud-tile" data-hud-metric="speculative">
          <div className="serving-hud-tile-head">
            <span>Speculative Acceptance</span>
            <span className="mono small">{hud.speculative.acceptanceLabel}</span>
          </div>
          <div className="serving-hud-val mono">{hud.speculative.tokensPerRoundLabel}</div>
          <div className="serving-hud-track" role="img" aria-label={hud.speculative.ariaLabel}>
            <i
              className={`serving-hud-fill tone-${hud.speculative.tone}`}
              style={{ width: `${hud.speculative.barPct}%` }}
            />
          </div>
          <div className="serving-hud-cap small muted">{hud.speculative.detail}</div>
        </div>

        <div className="serving-hud-tile" data-hud-metric="prefix-cache">
          <div className="serving-hud-tile-head">
            <span>Prefix-Cache Hit Ratio</span>
            <span className="mono small">
              {hud.prefixCache.retainedStates !== null
                ? `${formatCompactCount(hud.prefixCache.retainedStates)} states`
                : '—'}
            </span>
          </div>
          <div className="serving-hud-val mono">{hud.prefixCache.hitLabel}</div>
          <div className="serving-hud-track" role="img" aria-label={hud.prefixCache.ariaLabel}>
            <i
              className={`serving-hud-fill tone-${hud.prefixCache.tone}`}
              style={{ width: `${hud.prefixCache.barPct}%` }}
            />
          </div>
          <div className="serving-hud-cap small muted">{hud.prefixCache.detail}</div>
        </div>

        <div className="serving-hud-tile" data-hud-metric="phase-queue">
          <div className="serving-hud-tile-head">
            <span>Per-Phase Queue</span>
            <span className="mono small">wait {hud.phaseQueue.waitingLabel}</span>
          </div>
          <div className="serving-hud-val mono">{hud.phaseQueue.headlineLabel}</div>
          <div className="bar3 serving-phase-bar" role="img" aria-label={hud.phaseQueue.barAriaLabel}>
            <i className="phase-prefill" style={{ width: `${hud.phaseQueue.prefillingPct}%` }} />
            <i className="phase-decode" style={{ width: `${hud.phaseQueue.decodingPct}%` }} />
            <i className="phase-wait" style={{ width: `${hud.phaseQueue.waitingPct}%` }} />
          </div>
          <div className="legend small serving-hud-legend">
            <span><i className="phase-prefill" /> Prefill {hud.phaseQueue.prefillingLabel}</span>
            <span><i className="phase-decode" /> Decode {hud.phaseQueue.decodingLabel}</span>
            <span><i className="phase-wait" /> Wait {hud.phaseQueue.waitingLabel}</span>
          </div>
        </div>
      </div>
    </section>
  )
}
