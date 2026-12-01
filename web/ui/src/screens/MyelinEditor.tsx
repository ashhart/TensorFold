import { useEffect, useState } from 'react'
import { myelinApi, type MyelinCheckResult, type MyelinInstallResult, type MyelinSource } from '../myelinApi'

type Props = {
  source: MyelinSource
  onClose: () => void
  onMutated: () => void
  onReload: (kind: 'matmul' | 'open', id: number) => Promise<void>
  onRollbackBaseline: (id: number, role: string) => Promise<void>
  toast: (msg: string, tone?: 'ok' | 'bad') => void
}

export default function MyelinEditor({ source, onClose, onMutated, onReload, onRollbackBaseline, toast }: Props) {
  const kind: 'matmul' | 'open' = source.target_kind === 'open' ? 'open' : 'matmul'
  const [code, setCode] = useState(source.source)
  const [label, setLabel] = useState('CUSTOM_V1')
  const [forceSwap, setForceSwap] = useState(false)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<MyelinInstallResult | null>(null)
  const [witness, setWitness] = useState<MyelinCheckResult | null>(null)

  useEffect(() => {
    setCode(source.source)
    setResult(null)
    setWitness(null)
  }, [source.id, source.target_kind, source.source])

  const inject = async () => {
    setBusy(true)
    setResult(null)
    try {
      const body: Record<string, unknown> = {
        source: code,
        label: label.trim() || 'CUSTOM',
        force_if_exact: forceSwap,
      }
      if (kind === 'open') {
        body.open_id = source.id
      } else {
        body.shape_id = source.id
        body.row_mult = source.row_mult ?? 1
        body.tile_mult = source.tile_mult ?? 1
        body.sg_m = source.sg_m ?? 1
        body.compact_m1 = source.compact_m1 ?? false
        body.inline_sums = source.inline_sums ?? false
      }
      const res = await myelinApi.install(body)
      setResult(res)
      if (res.installed) {
        toast(`Hot-injected ${res.label} in ${res.total_ms.toFixed(0)} ms (${res.gain_pct >= 0 ? '+' : ''}${res.gain_pct.toFixed(1)}%, 0-ULP)`)
        await onReload(kind, source.id)
        onMutated()
      } else if (res.outcome === 'compile_error') {
        toast('Fail-closed: Metal 4 compiler error (live traffic untouched)', 'bad')
      } else if (res.outcome === 'exactness_failed') {
        toast('Refused: output bytes differ from the active kernel on the test inputs (live traffic untouched)', 'bad')
      } else {
        toast(`0-ULP verified but slower than incumbent (${res.gain_pct.toFixed(1)}%)`)
      }
    } catch (e) {
      toast(`Hot-inject error: ${e}`, 'bad')
    } finally {
      setBusy(false)
    }
  }

  const undo = async () => {
    setBusy(true)
    try {
      const u = await myelinApi.uninstall(kind === 'open' ? { open_id: source.id } : { shape_id: source.id })
      if (u.ok) {
        toast(`Journal undo in ${u.undo_ms.toFixed(2)} ms -> ${u.restored_dna} (zero recompile)`)
        await onReload(kind, source.id)
        onMutated()
      } else {
        toast(u.message || 'Journal stack empty', 'bad')
      }
    } catch (e) {
      toast(`Undo failed: ${e}`, 'bad')
    } finally {
      setBusy(false)
    }
  }

  const verifyWitness = async () => {
    try {
      const c = await myelinApi.check(kind === 'open' ? { open_id: source.id } : { shape_id: source.id })
      setWitness(c)
      toast(c.proven ? `Witness PROVEN (${c.witness_calls} live GPU calls)` : `Witness status: ${c.witness_status}`)
    } catch (e) {
      toast(`Witness check failed: ${e}`, 'bad')
    }
  }

  const wCalls = witness ? witness.witness_calls : (source.witness_calls ?? 0)
  const jDepth = witness ? witness.journal_depth : (source.journal_depth ?? 0)
  const sha = (witness?.code_sha256 || source.code_sha256 || '').slice(0, 12)
  const wStatus = witness ? witness.witness_status : (source.custom || (source.gain_pct ?? 0) > 0 ? (wCalls > 0 ? 'proven' : 'zero_witness') : 'baseline')

  return (
    <div className="my-modal-veil" onClick={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="my-modal my-modal-wide" role="dialog" aria-modal="true" aria-label="Live Metal 4 Hot-Inject Workbench">
        <div className="my-mhead">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <b>{source.role} · Live Metal 4 Workbench</b>
            <span className="my-chip">{kind.toUpperCase()} #{source.id} · {source.dna} · {source.gain_pct >= 0 ? '+' : ''}{source.gain_pct.toFixed(1)}%</span>
            {sha && sha !== '000000000000' && <span className="my-chip">sha256:{sha}</span>}
            <span className={`my-pill ${wStatus === 'proven' ? 'ok' : wStatus === 'zero_witness' ? 'forage' : ''}`}>
              {wStatus === 'proven' ? `WITNESS PROVEN · ${wCalls} calls` : wStatus === 'zero_witness' ? 'ZERO WITNESS (run 1 tok)' : 'BASELINE'}
            </span>
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="my-btn" disabled={busy} onClick={verifyWitness}>Check Witness</button>
            {jDepth > 0 && <button className="my-btn" disabled={busy} onClick={undo}>&lt;1ms Undo ({jDepth})</button>}
            {kind === 'matmul' && (source.gain_pct > 0 || source.custom) && (
              <button className="my-btn danger" disabled={busy} onClick={() => onRollbackBaseline(source.id, source.role)}>Revert Baseline</button>
            )}
            <button className="my-btn" onClick={() => navigator.clipboard?.writeText(code).then(() => toast('Copied Metal 4 source'))}>Copy</button>
            <button className="my-btn" onClick={onClose}>Close</button>
          </div>
        </div>

        <div className="my-hwbar">
          <span>TGEM SRAM: <b>{source.base_tgem ?? 0} B → {source.active_tgem ?? 0} B</b>{(source.base_tgem ?? 0) > 0 && (source.active_tgem ?? 0) < (source.base_tgem ?? 0) && <b className="good"> (-{Math.round(((source.base_tgem! - source.active_tgem!) / source.base_tgem!) * 100)}%)</b>}</span>
          <span>Occupancy: <b>{source.base_occ ?? 0} → {source.active_occ ?? 0} th/TG</b></span>
          <span>Latency: <b>{source.baseline_us ? `${source.baseline_us.toFixed(1)} → ${(source.active_us ?? source.baseline_us).toFixed(1)} µs` : '—'}</b></span>
          {kind === 'open' && (
            <span>Launch Override: <b>{source.launch_tg && source.launch_tg[0] > 0 ? `// MYELIN_TG: ${source.launch_tg.join(',')}` : 'default (add // MYELIN_TG: X)'}</b></span>
          )}
          <span>Journal Stack: <b>{jDepth} / 8 cached</b></span>
          <span>Gate: <b className="good">{source.bit_exact ? 'OUTPUT BYTES EQUAL ON TEST INPUTS' : 'NOT INSTALLABLE'}</b></span>
        </div>

        {(source.lineage?.length ?? 0) > 0 && (
          <div className="my-lineage">
            <div className="my-lstep">
              <div>Baseline</div>
              <div>{source.baseline_dna ?? 'RM1·TN1·PF1'} · {source.baseline_us ? `${source.baseline_us.toFixed(1)} µs` : '—'}</div>
            </div>
            {(source.lineage ?? []).map((st, idx) => (
              <span key={idx} style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <span style={{ color: 'var(--my-dim)' }}>→</span>
                <div className={`my-lstep ${idx === (source.lineage?.length ?? 1) - 1 ? 'win' : ''}`}>
                  <div><b>G{st.gen}</b> · {st.origin.toUpperCase()} · <b>{st.gain_pct >= 0 ? '+' : ''}{st.gain_pct.toFixed(1)}%</b></div>
                  <div>{st.dna} · {st.us.toFixed(1)} µs</div>
                </div>
              </span>
            ))}
          </div>
        )}

        <div className="my-edbar">
          <label className="my-edlbl">
            Tag:
            <input className="my-edinput" value={label} onChange={(e) => setLabel(e.target.value)} maxLength={24} />
          </label>
          <label className="my-edchk">
            <input type="checkbox" checked={forceSwap} onChange={(e) => setForceSwap(e.target.checked)} />
            Install even at speed parity if its output bytes match
          </label>
          <button className="my-btn shoot" disabled={busy} onClick={inject}>
            {busy ? 'Compiling & comparing output bytes…' : 'Hot-Inject Live (~150ms)'}
          </button>
        </div>

        {result && (
          <div className={`my-edres ${result.installed ? 'ok' : result.outcome === 'slower_than_incumbent' ? 'warn' : 'bad'}`}>
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
              <b>
                {result.installed ? `HOT-SWAPPED LIVE (tx #${result.tx_id})` : result.outcome.toUpperCase().replace(/_/g, ' ')}
              </b>
              <span>
                Compile {result.compile_ms.toFixed(1)} ms · Total {result.total_ms.toFixed(1)} ms · {result.bit_exact ? '0-ULP EXACT' : `max_err ${result.max_abs_err.toFixed(5)}`}
                {result.baseline_us > 0 ? ` · ${result.baseline_us.toFixed(1)} → ${result.candidate_us.toFixed(1)} µs (${result.gain_pct >= 0 ? '+' : ''}${result.gain_pct.toFixed(1)}%)` : ''}
              </span>
            </div>
            {result.compiler_log && <pre className="my-edlog">{result.compiler_log}</pre>}
          </div>
        )}

        <textarea
          className="my-mcode my-editor"
          value={code}
          onChange={(e) => setCode(e.target.value)}
          spellCheck={false}
          aria-label="Metal 4 Shader Editor"
        />
      </div>
    </div>
  )
}
