import { buildTierHudModel, type TierResidencyStatus } from '../tierResidency'

export default function TierResidencyHud({ residency }: { residency: TierResidencyStatus | null | undefined }) {
  const hud = buildTierHudModel(residency)
  if (!hud.active) {
    return (
      <div className="card tier-hud tier-hud-idle">
        <div className="membar-head">
          <b>Tiered Expert Residency</b>
          <span className="tier-pill muted">Inactive</span>
        </div>
        <p className="small muted" style={{ margin: '6px 0 0' }}>{hud.fallbackNote}</p>
      </div>
    )
  }

  return (
    <div className="card tier-hud">
      <div className="membar-head">
        <div className="tier-title">
          <b>Tiered Expert Residency</b>
          {hud.fitCard && (
            <span className={`tier-rating tier-rating-${hud.fitCard.rating.toLowerCase()}`}>
              Fit {hud.fitCard.rating}
            </span>
          )}
          {hud.fitCard?.bwLimited && <span className="tier-pill muted">BW limited</span>}
        </div>
        <span className={`tier-pill ${hud.engram.tone}`}>{hud.engram.badge}</span>
      </div>

      {hud.fitCard && (
        <div className={`tier-fit-card${hud.fitCard.fits ? '' : ' warn'}`}>
          <div className="tier-fit-headline">{hud.fitCard.headline}</div>
          <div className="small muted">{hud.fitCard.probeLine}</div>
        </div>
      )}

      <div className="bar3 tier-bar" role="img" aria-label={hud.bar.ariaLabel}>
        <i className="tier-vram" style={{ width: `${hud.bar.vramPct}%` }} />
        <i className="tier-ram" style={{ width: `${hud.bar.ramPct}%` }} />
        <i className="tier-ssd" style={{ width: `${hud.bar.ssdPct}%` }} />
      </div>

      <div className="legend small tier-legend">
        <span><i className="tier-vram" /> Hot VRAM {hud.bar.vramPct}% ({hud.counts.vram} · {hud.bytes.vram})</span>
        <span><i className="tier-ram" /> Warm RAM {hud.bar.ramPct}% ({hud.counts.ram} · {hud.bytes.ram})</span>
        <span><i className="tier-ssd" /> Cold NVMe {hud.bar.ssdPct}% ({hud.counts.ssd} · {hud.bytes.ssd})</span>
      </div>

      <dl className="tier-metrics">
        <div><dt>VRAM hit rate</dt><dd>{hud.telemetry.vramHitRate}</dd></div>
        <div><dt>RAM hit rate</dt><dd>{hud.telemetry.ramHitRate}</dd></div>
        <div><dt>NVMe cold hit</dt><dd>{hud.telemetry.ssdHitRate}</dd></div>
        <div><dt>Promotions</dt><dd>{hud.telemetry.promotionsPerSec} <small>({hud.telemetry.promotions.toLocaleString()} total)</small></dd></div>
        <div><dt>Bytes moved</dt><dd>{hud.telemetry.bytesMoved}</dd></div>
        <div><dt>Engram table</dt><dd>{hud.engram.detail}</dd></div>
      </dl>

      {hud.heteroGpus.length > 0 && (
        <div className="tier-hetero">
          <div className="small muted" style={{ marginBottom: 6 }}>Heterogeneous multi-GPU split</div>
          <div style={{ overflowX: 'auto' }}>
            <table className="tbl">
              <thead>
                <tr><th>Rank</th><th>GPU</th><th>VRAM</th><th>Headroom</th><th>PCIe</th><th>Experts</th><th>KV</th></tr>
              </thead>
              <tbody>
                {hud.heteroGpus.map((g) => (
                  <tr key={g.rank}>
                    <td>{g.rank}</td>
                    <td>{g.name}</td>
                    <td>{g.vram}</td>
                    <td>{g.headroom}</td>
                    <td>{g.pcie}</td>
                    <td>{g.experts}</td>
                    <td>{g.kv}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
