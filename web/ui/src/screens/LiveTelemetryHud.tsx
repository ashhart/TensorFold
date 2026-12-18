import type { EngineInfo } from '../api'
import {
  buildLiveHudModel,
  formatDurationMs,
  type LiveHudPayload,
  type LiveTelemetryFallback,
} from '../liveTelemetryHud'

type Props = {
  engine?: EngineInfo | null
  telemetry?: LiveHudPayload | Record<string, unknown> | null
}

function fallbackFromEngine(engine: EngineInfo | null | undefined): LiveTelemetryFallback | undefined {
  if (!engine) return undefined
  const tiers = engine.tier_residency?.active ? engine.tier_residency.tiers : null
  return {
    model: engine.model_name ?? engine.model,
    decodeTps: engine.decode_tps,
    tierBytes: tiers ? { vram: tiers.vram_bytes, ram: tiers.ram_bytes, nvme: tiers.ssd_bytes } : null,
  }
}

export default function LiveTelemetryHud({ engine, telemetry }: Props) {
  const source = telemetry !== undefined ? telemetry : (engine?.live_hud ?? null)
  const hud = buildLiveHudModel(source, fallbackFromEngine(engine))

  if (!hud.available) {
    return (
      <section className="card live-hud live-hud-idle" data-hud="live-telemetry" data-exactness-sealed="false">
        <div className="live-hud-head">
          <b>Live Inference Telemetry</b>
          <div className="live-hud-pills">
            {hud.decode.available && <span className="live-hud-pill mono" data-hud-speed="">{hud.decode.label}</span>}
            <span className="live-hud-pill muted">Unavailable</span>
          </div>
        </div>
        <p className="small muted" style={{ margin: '6px 0 0' }}>{hud.fallbackNote}</p>
      </section>
    )
  }

  return (
    <section
      className="card live-hud"
      data-hud="live-telemetry"
      data-exactness-sealed={hud.exactness.sealed ? 'true' : 'false'}
    >
      <div className="live-hud-head">
        <div className="live-hud-title">
          <b>Live Inference Telemetry</b>
          {hud.modelLabel && <span className="live-hud-tag">{hud.modelLabel}</span>}
          {hud.quantLabel && <span className="live-hud-tag mono">{hud.quantLabel}</span>}
        </div>
        <div className="live-hud-pills">
          <span className={`live-hud-pill ${hud.exactness.sealTone}`} data-hud-seal={hud.exactness.status}>
            {hud.exactness.sealLabel}
          </span>
          {hud.exactness.showAutoTuneBadge && hud.exactness.autoTuneLabel && (
            <span className="live-hud-pill accent" data-auto-tune-badge="true">
              {hud.exactness.autoTuneLabel}
            </span>
          )}
          {hud.decode.available && (
            <span className="live-hud-pill mono" data-hud-speed="">
              {hud.decode.label}
              {hud.decode.specAcceptPct ? ` · ${hud.decode.specAcceptPct}` : ''}
            </span>
          )}
        </div>
      </div>

      {hud.ttft.available ? (
        <div className="live-hud-block" data-hud-section="ttft">
          <div className="live-hud-subhead">
            <span>Split TTFT</span>
            <span className="mono">
              {formatDurationMs(hud.ttft.totalMs)}
              {hud.ttft.cacheHitPct !== null ? ` · ${hud.ttft.cacheHitPct.toFixed(1)}% cache hit` : ''}
            </span>
          </div>
          <div className="bar3 live-ttft-bar" role="img" aria-label={hud.ttft.barAriaLabel}>
            <i className="ttft-cache" style={{ width: `${hud.ttft.cacheRestorePct}%` }} />
            <i className="ttft-prefill" style={{ width: `${hud.ttft.prefillComputePct}%` }} />
            <i className="ttft-queue" style={{ width: `${hud.ttft.queueWaitPct}%` }} />
          </div>
          <div className="legend small live-hud-legend">
            <span>
              <i className="ttft-cache" /> Cache Restore {formatDurationMs(hud.ttft.cacheRestoreMs)} ({hud.ttft.cacheRestorePct.toFixed(1)}%)
            </span>
            <span>
              <i className="ttft-prefill" /> Prefill Compute {formatDurationMs(hud.ttft.prefillComputeMs)} ({hud.ttft.prefillComputePct.toFixed(1)}%)
            </span>
            <span>
              <i className="ttft-queue" /> Queue Wait {formatDurationMs(hud.ttft.queueWaitMs)} ({hud.ttft.queueWaitPct.toFixed(1)}%)
            </span>
          </div>
        </div>
      ) : (
        <div className="live-hud-block live-hud-empty" data-hud-section="ttft">
          <span className="small muted">Split TTFT timing not reported by this engine.</span>
        </div>
      )}

      {hud.residency.available ? (
        <div className="live-hud-block" data-hud-section="residency">
          <div className="live-hud-subhead">
            <span>3-Tier Memory Residency</span>
            <span className="small muted">Usage &amp; headroom</span>
          </div>
          <div className="live-tier-grid">
            {hud.residency.tiers.map((tier) => (
              <div className="live-tier-row" key={tier.id} data-tier={tier.id}>
                <div className="live-tier-head">
                  <span>{tier.label}</span>
                  <span className="mono small">
                    {tier.usedLabel}{tier.hasBudget ? ` / ${tier.budgetLabel}` : ''} · {tier.headroomLabel}
                  </span>
                </div>
                <div className="live-tier-track" role="img" aria-label={tier.ariaLabel}>
                  <i className={`live-tier-used tone-${tier.pressure}`} style={{ width: `${tier.usagePct}%` }} />
                  <i className="live-tier-headroom" style={{ width: `${tier.headroomPct}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="live-hud-block live-hud-empty" data-hud-section="residency">
          <span className="small muted">3-tier memory residency budgets not reported.</span>
        </div>
      )}
    </section>
  )
}
