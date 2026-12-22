import { useCallback, useEffect, useState } from 'react'
import { myelinApi, type MyelinReceiptsResponse, type MyelinStatus, type SynthStatus } from '../myelinApi'
import { runtimeView } from '../myelinView'

const nf = new Intl.NumberFormat()
const fmtTime = (ms: number) => new Date(ms).toTimeString().slice(0, 8)

type Props = {
  status: MyelinStatus | null
  onInspectOpen: (openId: number) => void
  onRefreshStatus: () => void
  toast: (msg: string, tone?: 'ok' | 'bad') => void
}

export default function MyelinOpenLab({ status, onInspectOpen, onRefreshStatus, toast }: Props) {
  const [synth, setSynth] = useState<SynthStatus | null>(null)
  const [receipts, setReceipts] = useState<MyelinReceiptsResponse | null>(null)
  const [stepBusy, setStepBusy] = useState(false)
  const [targetVal, setTargetVal] = useState('auto:0')
  const [showReceipts, setShowReceipts] = useState(false)

  const refreshLab = useCallback(async () => {
    try {
      const [sy, rc] = await Promise.all([
        myelinApi.synthStatus().catch(() => null),
        status?.enabled ? myelinApi.receipts().catch(() => null) : Promise.resolve(null),
      ])
      if (sy) setSynth(sy)
      if (rc) setReceipts(rc)
    } catch { /* ignore transient offline polls */ }
  }, [status?.enabled])

  useEffect(() => {
    refreshLab()
    const id = setInterval(refreshLab, 2200)
    return () => clearInterval(id)
  }, [refreshLab])

  const parseTarget = () => {
    const [kind, idStr] = targetVal.split(':')
    return { target_kind: kind || 'auto', target_id: Number(idStr || 0) }
  }

  const toggleSynth = async () => {
    const next = !(synth?.config.enabled ?? false)
    try {
      const updated = await myelinApi.synthConfig({ enabled: next, ...parseTarget() })
      setSynth(updated)
      toast(next ? 'Autonomous Self-Synthesizer ON (rewriting hot Metal 4 kernels while idle)' : 'Autonomous Self-Synthesizer paused')
    } catch (e) {
      toast(`Self-synth config failed: ${e}`, 'bad')
    }
  }

  const runSynthOnce = async () => {
    setStepBusy(true)
    try {
      const res = await myelinApi.synthStep(parseTarget())
      if (res.status) setSynth(res.status)
      if (res.ok && res.attempt) {
        const a = res.attempt
        toast(a.installed
          ? `Self-Synth BREAKTHROUGH on ${a.target_name}: ${a.gain_pct >= 0 ? '+' : ''}${a.gain_pct.toFixed(1)}% (0-ULP, tx #${a.tx_id})`
          : `Self-Synth iter #${a.iter} (${a.target_name}): ${a.outcome.replace(/_/g, ' ')}`)
        onRefreshStatus()
        refreshLab()
      } else {
        toast(res.error || 'Self-synth did not produce a candidate', 'bad')
      }
    } catch (e) {
      toast(`Self-synth error: ${e}`, 'bad')
    } finally {
      setStepBusy(false)
    }
  }

  const triggerProfile = async () => {
    try {
      await myelinApi.profile()
      toast('Armed 1-token real GPU hardware profiler for next decode step')
      onRefreshStatus()
    } catch (e) {
      toast(`Profile trigger failed: ${e}`, 'bad')
    }
  }

  const prof = status?.model_profile
  const opens = status?.open_kernels ?? []
  const shapes = status?.shapes ?? []
  const syOn = synth?.config.enabled ?? false
  const syBusy = (synth?.busy ?? false) || stepBusy
  const recMeta = receipts ?? status?.receipts
  const runtime = runtimeView(status)

  return (
    <>
      <div className="my-panel">
        <div className="my-phead">
          <h2>Full-Model Live GPU Profile &amp; Open Non-Matmul Kernels</h2>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <span>{prof?.sampled ? `${(prof.total_us / 1000).toFixed(2)} ms/tok across ${prof.classes.length} GPU op classes` : 'Auto-samples on decode #6'}</span>
            {status?.enabled && <button className="my-btn" style={{ padding: '4px 9px', fontSize: 11 }} onClick={triggerProfile}>Profile Next Token</button>}
          </div>
        </div>
        <div className="my-cwrap">
          {prof?.sampled ? (
            <>
              <div className="my-prof-bar" aria-label="Full-Model GPU Time Breakdown">
                <i style={{ width: `${prof.buckets.matmuls_pct}%`, background: 'var(--my-accent)' }} title={`Matmuls: ${prof.buckets.matmuls_pct.toFixed(1)}%`} />
                <i style={{ width: `${prof.buckets.deltanet_pct}%`, background: 'var(--my-cyan)' }} title={`DeltaNet: ${prof.buckets.deltanet_pct.toFixed(1)}%`} />
                <i style={{ width: `${prof.buckets.attention_pct}%`, background: 'var(--my-violet)' }} title={`Attention: ${prof.buckets.attention_pct.toFixed(1)}%`} />
                <i style={{ width: `${prof.buckets.norm_mlp_pct}%`, background: 'var(--my-warm)' }} title={`Norm + MLP SiLU: ${prof.buckets.norm_mlp_pct.toFixed(1)}%`} />
                <i style={{ width: `${prof.buckets.glue_pct}%`, background: '#64748b' }} title={`Glue: ${prof.buckets.glue_pct.toFixed(1)}%`} />
              </div>
              <div className="my-legend" style={{ marginTop: 8 }}>
                <span><i style={{ background: 'var(--my-accent)' }} />Matmuls <b>{prof.buckets.matmuls_pct.toFixed(1)}%</b> ({(prof.buckets.matmuls_us / 1000).toFixed(2)} ms)</span>
                <span><i style={{ background: 'var(--my-cyan)' }} />DeltaNet <b>{prof.buckets.deltanet_pct.toFixed(1)}%</b> ({(prof.buckets.deltanet_us / 1000).toFixed(2)} ms)</span>
                <span><i style={{ background: 'var(--my-violet)' }} />Attention <b>{prof.buckets.attention_pct.toFixed(1)}%</b> ({(prof.buckets.attention_us / 1000).toFixed(2)} ms)</span>
                <span><i style={{ background: 'var(--my-warm)' }} />Norm + MLP SiLU <b>{prof.buckets.norm_mlp_pct.toFixed(1)}%</b> ({(prof.buckets.norm_mlp_us / 1000).toFixed(2)} ms)</span>
                <span><i style={{ background: '#64748b' }} />Glue <b>{prof.buckets.glue_pct.toFixed(1)}%</b></span>
              </div>
            </>
          ) : (
            <div style={{ color: 'var(--my-muted)', font: '12px var(--my-mono)' }}>
              Send a short chat or click <b>Profile Next Token</b> to capture real Metal 4 per-op GPU timing across Matmuls, DeltaNet, Attention, RMSNorm, and MLP SiLU.
            </div>
          )}
        </div>

        <div className="my-twrap">
          <table className="my-table">
            <thead>
              <tr><th>Open Non-Matmul Kernel</th><th>Geometry</th><th>Calls</th><th>TGEM / Occ</th><th>Latency &amp; Gain</th><th>Witness Proof</th><th>Workbench</th></tr>
            </thead>
            <tbody>
              {!opens.length ? (
                <tr><td colSpan={7} style={{ textAlign: 'center', padding: 16, color: 'var(--my-muted)' }}>Non-matmul Metal 4 kernels (norm_xs, norm_input, mlp_xs) appear automatically on first token.</td></tr>
              ) : opens.map((o) => (
                <tr key={o.id}>
                  <td><span className="my-role">{o.kind}</span><span className="my-phase prefill">OPEN #{o.id}</span></td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>K={o.k}{o.n > 0 ? ` · N=${o.n}` : ''} {o.xs ? '· XS' : ''}</td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>{nf.format(o.calls)}</td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>{o.active_tgem} B · {o.active_occ} th</td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>
                    {o.active_us > 0 ? `${o.baseline_us.toFixed(1)} → ${o.active_us.toFixed(1)} µs (${o.gain_pct >= 0 ? '+' : ''}${o.gain_pct.toFixed(1)}%)` : o.label}
                  </td>
                  <td>
                    <span className={`my-pill ${o.witness_proven ? 'ok' : o.evolved ? 'forage' : ''}`}>
                      {o.witness_proven ? `PROVEN · ${nf.format(o.witness_calls)}` : o.evolved ? 'ZERO WITNESS' : 'BASELINE'}
                    </span>
                    {o.journal_depth > 0 && <span className="my-gen">Journal {o.journal_depth} · sha:{o.code_sha256.slice(0, 8)}</span>}
                  </td>
                  <td><button className="my-btn" style={{ padding: '5px 9px', fontSize: 11 }} onClick={() => onInspectOpen(o.id)}>Edit Metal 4</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="my-panel">
        <div className="my-phead">
          <h2>Autonomous Metal 4 Self-Synthesizer (Model Optimizes Its Own Kernels)</h2>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <select
              className="my-select"
              aria-label="Self-Synthesizer Target"
              value={targetVal}
              onChange={(e) => {
                setTargetVal(e.target.value)
                const [k, idS] = e.target.value.split(':')
                myelinApi.synthConfig({ target_kind: k, target_id: Number(idS) }).then(setSynth).catch(() => {})
              }}
            >
              <option value="auto:0">Auto-Pick Hottest Bottleneck</option>
              {opens.map((o) => <option key={`o${o.id}`} value={`open:${o.id}`}>Open #{o.id}: {o.kind} (K={o.k})</option>)}
              {shapes.map((sh) => <option key={`m${sh.id}`} value={`matmul:${sh.id}`}>Matmul #{sh.id}: {sh.role} ({sh.phase})</option>)}
            </select>
            <button className={`my-btn ${syOn ? 'cont-on' : ''}`} disabled={!status?.enabled} onClick={toggleSynth}>
              Self-Synth: {syOn ? 'ON (IDLE)' : 'OFF'}
            </button>
            <button className="my-btn shoot" disabled={!status?.enabled || syBusy} onClick={runSynthOnce}>
              {syBusy ? `${(synth?.phase || 'synthesizing').toUpperCase()}…` : 'Synthesize 1 Iteration'}
            </button>
          </div>
        </div>
        {runtime.synthesizerNote && (
          <div className="my-banner">{runtime.synthesizerNote}</div>
        )}
        <div className="my-hwbar">
          <span>Status: <b className={syBusy || syOn ? 'good' : ''}>{syBusy ? synth?.phase.toUpperCase() : syOn ? 'ARMED (WAITING IDLE)' : 'STANDBY'}</b></span>
          <span>Iterations: <b>{synth?.stats.iterations ?? 0}</b></span>
          <span>0-ULP Wins: <b className="good">{synth?.stats.wins ?? 0}</b></span>
          <span>Compile Repairs: <b>{synth?.stats.compile_errors ?? 0}</b></span>
          <span>Best Gain: <b className="good">+{synth?.stats.best_gain_pct.toFixed(1) ?? '0.0'}%</b></span>
          {synth?.live_target && <span>Focus: <b>{synth.live_target}</b></span>}
        </div>
        {synth?.live_hypothesis && (
          <div className="my-synth-live">
            <span className="my-ptag">HYPOTHESIS</span>
            <span>{synth.live_hypothesis}</span>
          </div>
        )}
        <div className="my-feed" style={{ maxHeight: 230 }}>
          {!(synth?.attempts.length) ? (
            <div style={{ padding: 14, textAlign: 'center', color: 'var(--my-muted)' }}>
              Click <b>Synthesize 1 Iteration</b> or toggle <b>Self-Synth ON</b> to have the running model inspect its own live Metal 4 source, synthesize an optimization, and hot-test it through the ~150ms 0-ULP sandbox.
            </div>
          ) : [...synth.attempts].reverse().map((a) => (
            <div className="my-ev" key={a.iter} style={{ flexDirection: 'column', gap: 3 }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <span className="my-ev-t">#{a.iter} · {fmtTime(a.ts)}</span>
                <span className={`my-tag ${a.installed ? 'promoted' : a.outcome === 'compile_error' || a.outcome === 'exactness_failed' ? 'rejected' : 'compiled'}`}>
                  {a.installed ? `INSTALLED +${a.gain_pct.toFixed(1)}%` : a.outcome.toUpperCase()}
                </span>
                <b>{a.target_name}</b>
                <span style={{ color: 'var(--my-muted)' }}>
                  {a.baseline_us > 0 ? `${a.baseline_us.toFixed(1)} → ${a.candidate_us.toFixed(1)} µs` : ''} · {a.compile_ms.toFixed(0)} ms compile · {a.model}
                </span>
              </div>
              <div style={{ color: '#cbd5e1', fontSize: 11.5 }}>{a.hypothesis}</div>
              {a.compiler_log && <div className="my-synth-err">{a.compiler_log}</div>}
            </div>
          ))}
        </div>
      </div>

      <div className="my-panel">
        <div className="my-phead">
          <h2>SHA-256 Hash-Chained Immutable Receipt Ledger</h2>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
            <span className={`my-pill ${recMeta?.verified ? 'ok' : ''}`}>
              {recMeta?.verified ? 'CHAIN VERIFIED' : 'EMPTY'} · {recMeta?.total_tx ?? 0} tx
            </span>
            {recMeta?.head_hash && <span style={{ fontFamily: 'var(--my-mono)', fontSize: 11 }}>head:{recMeta.head_hash.slice(0, 12)}</span>}
            <button className="my-btn" style={{ padding: '4px 9px', fontSize: 11 }} onClick={() => { setShowReceipts((v) => !v); refreshLab() }}>
              {showReceipts ? 'Hide Ledger' : 'Inspect Ledger'}
            </button>
          </div>
        </div>
        {showReceipts && (
          <div className="my-twrap">
            <table className="my-table">
              <thead><tr><th>TX</th><th>Action</th><th>Target</th><th>DNA / Label</th><th>Timing</th><th>0-ULP</th><th>Code SHA-256</th><th>Chain Hash</th></tr></thead>
              <tbody>
                {!(receipts?.receipts.length) ? (
                  <tr><td colSpan={8} style={{ textAlign: 'center', padding: 14, color: 'var(--my-muted)' }}>No kernel mutation receipts recorded yet.</td></tr>
                ) : [...receipts.receipts].reverse().map((r) => (
                  <tr key={r.tx_id}>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>#{r.tx_id}</td>
                    <td><span className={`my-tag ${r.action === 'install' || r.action === 'promote' || r.action === 'open_install' ? 'promoted' : r.action === 'uninstall' || r.action === 'open_undo' ? 'policy' : 'rejected'}`}>{r.action}</span></td>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>{r.target} <span style={{ color: 'var(--my-dim)' }}>({r.target_kind})</span></td>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>{r.dna}</td>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>{r.baseline_us > 0 ? `${r.baseline_us.toFixed(1)}→${r.candidate_us.toFixed(1)}µs (${r.gain_pct >= 0 ? '+' : ''}${r.gain_pct.toFixed(1)}%)` : `${r.compile_ms.toFixed(0)}ms`}</td>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5, color: r.bit_exact ? 'var(--my-accent)' : 'var(--my-hot)' }}>{r.bit_exact ? 'EXACT' : 'FAIL'}</td>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11, color: 'var(--my-muted)' }}>{r.code_sha256.slice(0, 12)}</td>
                    <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11, color: 'var(--my-cyan)' }}>{r.hash.slice(0, 12)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  )
}
