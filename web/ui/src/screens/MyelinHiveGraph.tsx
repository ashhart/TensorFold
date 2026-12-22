import { useCallback, useEffect, useRef, useState } from 'react'
import { myelinApi, type FusionProofResult, type MyelinBlockGraph, type MyelinStatus } from '../myelinApi'
import { formatEpochMs, normalizeHiveConfig, normalizeHiveStatus, type HiveConfigView } from '../myelinView'

type Props = {
  status: MyelinStatus | null
  onRefreshStatus: () => void
  toast: (msg: string, tone?: 'ok' | 'bad') => void
}

export default function MyelinHiveGraph({ status, onRefreshStatus, toast }: Props) {
  const [graph, setGraph] = useState<MyelinBlockGraph | null>(null)
  const [hive, setHive] = useState(() => normalizeHiveStatus(null))
  const [draft, setDraft] = useState<HiveConfigView>(() => normalizeHiveConfig())
  const configLoaded = useRef(false)
  const [fuseBusy, setFuseBusy] = useState<string | null>(null)
  const [lastFuse, setLastFuse] = useState<FusionProofResult | null>(null)
  const [hiveBusy, setHiveBusy] = useState(false)
  const [verifyingId, setVerifyingId] = useState<string | null>(null)

  const refreshAll = useCallback(async () => {
    try {
      const [g, h] = await Promise.all([
        status?.enabled ? myelinApi.graph().catch(() => null) : Promise.resolve(null),
        myelinApi.hiveStatus().catch(() => null),
      ])
      if (g) setGraph(g)
      if (h) {
        const view = normalizeHiveStatus(h)
        setHive(view)
        if (!view.enabled) {
          configLoaded.current = false
        } else if (!configLoaded.current) {
          setDraft(view.config)
          configLoaded.current = true
        }
      }
    } catch { /* ignore transient poll failures */ }
  }, [status?.enabled])

  useEffect(() => {
    refreshAll()
    const id = setInterval(refreshAll, 4000)
    return () => clearInterval(id)
  }, [refreshAll])

  const runInspect = async () => {
    try {
      const g = await myelinApi.inspectGraph()
      if (!g.valid) {
        toast(`Checkpoint inspect failed: ${g.error || 'served checkpoint could not be inspected'}`, 'bad')
        return
      }
      setGraph(g)
      toast(`Day-0 Block Graph built for ${g.arch} (${g.layers} layers, ${g.templates?.length ?? 0} block templates)`)
    } catch (e) {
      toast(`Inspect failed: ${e}`, 'bad')
    }
  }

  const runFusion = async (pass: string) => {
    setFuseBusy(pass)
    setLastFuse(null)
    try {
      const res = await myelinApi.fuseGraph(pass)
      setLastFuse(res)
      if (res.ok && res.bit_exact) {
        toast(`Fused ${pass} verified 0-ULP vs Day-0 Oracle: ${res.oracle_us?.toFixed(1)} → ${res.fused_us?.toFixed(1)} µs (+${res.gain_pct?.toFixed(1)}%)`)
        refreshAll()
        onRefreshStatus()
      } else {
        toast(res.error || res.note || 'Fusion verification failed', 'bad')
      }
    } catch (e) {
      toast(`Fusion pass error: ${e}`, 'bad')
    } finally {
      setFuseBusy(null)
    }
  }

  const publishAll = async () => {
    if (!hive.enabled) return
    setHiveBusy(true)
    try {
      const res = await myelinApi.hivePublish({ all: true })
      if (res.ok) {
        toast(`Published ${res.published_count ?? 0} Proof-Carrying Kernel Genomes (0-ULP) to Myelin Hive`)
        refreshAll()
      } else {
        toast(res.error || 'Publish failed', 'bad')
      }
    } catch (e) {
      toast(`Hive publish error: ${e}`, 'bad')
    } finally {
      setHiveBusy(false)
    }
  }

  const syncHive = async () => {
    if (!hive.enabled) return
    setHiveBusy(true)
    try {
      const res = await myelinApi.hiveSync(status?.chip)
      toast(`Hive sync: ${res.imported} imported, ${res.rejected_tampered} tampered rejected (${res.sources_checked.length} sources)`)
      refreshAll()
    } catch (e) {
      toast(`Hive sync error: ${e}`, 'bad')
    } finally {
      setHiveBusy(false)
    }
  }

  const saveConfig = async () => {
    if (!hive.enabled) return
    setHiveBusy(true)
    try {
      const res = await myelinApi.hiveConfig({
        ...draft,
        registry_url: draft.registry_url.trim().replace(/\/+$/, ''),
      })
      if (!('enabled' in res)) {
        toast(res.error || 'Hive config refused', 'bad')
        return
      }
      const view = normalizeHiveStatus(res)
      setHive(view)
      setDraft(view.config)
      configLoaded.current = true
      toast('Hive config saved')
      refreshAll()
    } catch (e) {
      toast(`Hive config error: ${e}`, 'bad')
    } finally {
      setHiveBusy(false)
    }
  }

  const runTick = async () => {
    if (!hive.enabled) return
    setHiveBusy(true)
    try {
      const res = await myelinApi.hiveTick()
      if (!res.ok) {
        toast(res.error || (res.skipped ? `Hive tick skipped: ${res.skipped}` : 'Hive tick failed'), 'bad')
        return
      }
      const detail = res.skipped
        ? `skipped (${res.skipped})`
        : `idle=${res.idle ? 'yes' : 'no'} · activated ${res.auto_activated?.length ?? 0} · published ${res.auto_published?.length ?? 0}${res.budget_throttled ? ' · budget throttled' : ''}`
      toast(`Hive tick: ${detail}`)
      refreshAll()
      onRefreshStatus()
    } catch (e) {
      toast(`Hive tick error: ${e}`, 'bad')
    } finally {
      setHiveBusy(false)
    }
  }

  const verifyGenome = async (gid: string) => {
    if (!hive.enabled) return
    setVerifyingId(gid)
    try {
      const res = await myelinApi.hiveVerify(gid, false)
      if (res.ok && res.verification) {
        const v = res.verification
        toast(v.installed
          ? `Hive PCKG locally verified 0-ULP & ACTIVATED in ${v.total_ms.toFixed(0)} ms (+${v.gain_pct.toFixed(1)}%, tx #${v.tx_id})`
          : `Hive PCKG verified ${v.bit_exact ? '0-ULP' : 'FAILED'} in ${v.total_ms.toFixed(0)} ms (${v.outcome})`)
        refreshAll()
        onRefreshStatus()
      } else {
        toast(res.error || 'Local verification refused PCKG', 'bad')
      }
    } catch (e) {
      toast(`Local verify error: ${e}`, 'bad')
    } finally {
      setVerifyingId(null)
    }
  }

  const copyText = (value: string, label: string) => {
    if (!value) return
    if (!navigator.clipboard?.writeText) {
      toast('Clipboard unavailable', 'bad')
      return
    }
    navigator.clipboard.writeText(value)
      .then(() => toast(`${label} copied`))
      .catch(() => toast(`Could not copy ${label}`, 'bad'))
  }

  const daemon = hive.daemon

  return (
    <>
      <div className="my-panel">
        <div className="my-phead">
          <h2>Self-Synthesizing Model Compiler · Day-0 Block Graph → Autonomous Turbo</h2>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <span className="my-gen" title="POST /v1/myelin/graph/inspect describes the served checkpoint only; a request that names a dir is refused with 400.">
              Served checkpoint only — no directory is sent; a request naming a dir is refused with 400.
            </span>
            <button className="my-btn" style={{ padding: '5px 10px', fontSize: 11 }} disabled={!status?.enabled} onClick={runInspect}>
              Rebuild served Day-0 graph
            </button>
          </div>
        </div>

        {graph?.valid ? (
          <>
            <div className="my-hwbar">
              <span>Arch: <b>{graph.arch}</b> ({graph.model_type})</span>
              <span>Geometry: <b>{graph.layers}L · H={graph.hidden} · I={graph.intermediate}</b></span>
              <span>Quant: <b>{graph.quant_bits}b g{graph.quant_group || 0}</b></span>
              <span>Safetensors Keys: <b>{graph.safetensors_indexed ? graph.safetensors_keys : 'config-only'}</b></span>
              <span>Day-0 Coverage: <b className="good">{graph.day0_coverage_pct?.toFixed(0)}% UNIVERSAL</b></span>
            </div>

            <div className="my-cwrap">
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
                {(graph.inherited_capabilities ?? []).map((cap) => (
                  <span key={cap} className="my-gene hot">{cap.replace(/_/g, ' ')}</span>
                ))}
              </div>
              <div className="my-bg-list">
                {(graph.templates ?? []).map((tpl, ti) => (
                  <div key={ti} className="my-bg-tpl">
                    <div className="my-bg-head">
                      <b>{tpl.name}</b>
                      <span className="my-chip">×{tpl.layer_count} layers · {tpl.mixer.toUpperCase()} · {tpl.pos.toUpperCase()} · {tpl.ffn.toUpperCase()}</span>
                    </div>
                    <div className="my-bg-flow">
                      {tpl.nodes.map((nd, ni) => (
                        <span key={nd.id} className="my-bg-chain">
                          {ni > 0 && <span className="my-bg-arr">→</span>}
                          <span className={`my-bg-node ${nd.oracle.startsWith('open_') ? 'open' : nd.oracle === 'matmul' ? 'mm' : ''}`} title={`${nd.op} (${nd.in}→${nd.out}) · ${nd.dram_kb.toFixed(1)} KB`}>
                            <b>{nd.name}</b>
                            <small>{nd.op}</small>
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {lastFuse && (
              <div className={`my-edres ${lastFuse.ok && lastFuse.bit_exact ? 'ok' : 'bad'}`}>
                <b>{lastFuse.ok && lastFuse.bit_exact ? `FUSION VERIFIED 0-ULP (tx #${lastFuse.tx_id})` : 'FUSION FAILED'}</b>
                {' · '}
                {lastFuse.note}
                {lastFuse.code_sha256 ? ` · sha256:${lastFuse.code_sha256.slice(0, 12)}` : ''}
              </div>
            )}

            <div className="my-twrap">
              <table className="my-table">
                <thead>
                  <tr><th>Discovered Op Fusion</th><th>Merged Primitives</th><th>DRAM Saved / Tok</th><th>Oracle → Fused GPU</th><th>Status</th><th>Action</th></tr>
                </thead>
                <tbody>
                  {(graph.fusions ?? []).map((f) => {
                    const runnable = f.executable_pass === 'fuse_add_norm_xs' || f.executable_pass === 'fuse_silu_mul_xs'
                    return (
                      <tr key={f.id}>
                        <td><span className="my-role">{f.title}</span></td>
                        <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>{f.ops}</td>
                        <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12, color: 'var(--my-cyan)' }}>{f.dram_saved_mb_per_tok.toFixed(2)} MB ({f.layers_applied}×)</td>
                        <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>
                          {f.verified_oracle_us > 0
                            ? `${f.verified_oracle_us.toFixed(1)} → ${f.verified_fused_us.toFixed(1)} µs (+${f.verified_gain_pct.toFixed(1)}%)`
                            : 'Click to verify live on GPU'}
                        </td>
                        <td>
                          <span className={`my-pill ${f.status === 'fused_verified' || f.status === 'tier1_active' || f.status === 'kernel_active' ? 'ok' : ''}`}>
                            {f.status.toUpperCase().replace(/_/g, ' ')}
                          </span>
                        </td>
                        <td>
                          {runnable ? (
                            <button className="my-btn shoot" style={{ padding: '4px 9px', fontSize: 11 }} disabled={fuseBusy !== null} onClick={() => runFusion(f.executable_pass)}>
                              {fuseBusy === f.executable_pass ? 'Proving 0-ULP…' : 'Prove 0-ULP Fusion'}
                            </button>
                          ) : (
                            <span style={{ fontFamily: 'var(--my-mono)', fontSize: 11, color: 'var(--my-muted)' }}>Active in runtime</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="my-cwrap" style={{ color: 'var(--my-muted)', font: '12px var(--my-mono)' }}>
            Start an engine with <code>--myelin</code> to auto-construct its Day-0 Declarative Block Graph and prove adjacent-op Metal 4 megakernel fusions against the unfused Block Oracle.
          </div>
        )}
      </div>

      <div className="my-panel">
        <div className="my-phead">
          <h2>Global Myelin Hive · Crowdsourced Proof-Carrying Kernel Genomes (PCKG v2)</h2>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <button className="my-btn" style={{ padding: '5px 10px', fontSize: 11 }} disabled={!hive.enabled || hiveBusy} onClick={syncHive}>
              Sync Fleet &amp; Hive
            </button>
            <button className="my-btn shoot" style={{ padding: '5px 10px', fontSize: 11 }} disabled={!hive.enabled || hiveBusy} onClick={publishAll}>
              Publish All 0-ULP Winners
            </button>
            <button className="my-btn" style={{ padding: '5px 10px', fontSize: 11 }} disabled={!hive.enabled || hiveBusy} onClick={runTick}>
              Run one Hive tick now
            </button>
          </div>
        </div>

        {!hive.enabled && (
          <div className="my-banner">
            <b>Hive off.</b> {hive.message} {hive.settingsHint} <a href="#settings/engine">Open Settings → Engine</a>
          </div>
        )}

        <div className="my-hwbar">
          <span>Status: <b className={hive.enabled ? 'good' : ''}>{hive.statusLabel}</b></span>
          <span>
            Publisher key:{' '}
            {hive.publisherPubkey
              ? <>
                <code style={{ wordBreak: 'break-all' }}>{hive.publisherPubkey}</code>{' '}
                <button className="my-btn" style={{ padding: '2px 6px', fontSize: 10 }} onClick={() => copyText(hive.publisherPubkey, 'Publisher key')}>Copy</button>
              </>
              : <b>—</b>}
          </span>
          <span title={hive.pinnedPublishers.join(', ')}>Pinned Publishers: <b>{hive.pinnedPublishers.length}</b></span>
          <span>Fleet Peers: <b>{hive.peersConnected}</b></span>
          <span>Hive Genomes: <b>{hive.totalGenomes}</b></span>
          <span>Matching This Silicon: <b className="good">{hive.matchedGenomes}</b></span>
          <span>Trust Model: <b className="good">PINNED ED25519 PUBLISHERS · ENGINE RE-CHECKS OUTPUT BYTES</b></span>
        </div>

        <div className="my-hwbar" style={{ alignItems: 'center' }}>
          <span>Hive controls <b>(owner-only, this machine)</b>:</span>
          <input
            className="my-edinput"
            style={{ width: 240 }}
            placeholder="https://registry.example"
            aria-label="Hive registry URL"
            value={draft.registry_url}
            disabled={!hive.enabled || hiveBusy}
            onChange={(e) => setDraft({ ...draft, registry_url: e.target.value })}
          />
          <label><input type="checkbox" checked={draft.auto_pull} disabled={!hive.enabled || hiveBusy} onChange={(e) => setDraft({ ...draft, auto_pull: e.target.checked })} /> Auto-pull</label>
          <label><input type="checkbox" checked={draft.auto_publish} disabled={!hive.enabled || hiveBusy} onChange={(e) => setDraft({ ...draft, auto_publish: e.target.checked })} /> Auto-publish</label>
          <label><input type="checkbox" checked={draft.auto_activate_verified} disabled={!hive.enabled || hiveBusy} onChange={(e) => setDraft({ ...draft, auto_activate_verified: e.target.checked })} /> Auto-activate verified (with auto-pull)</label>
          <label>
            Idle cadence (2–600 s){' '}
            <input className="my-edinput" type="number" min={2} max={600} step={1} style={{ width: 80 }} value={draft.idle_cadence_s} disabled={!hive.enabled || hiveBusy} onChange={(e) => setDraft({ ...draft, idle_cadence_s: Number(e.target.value) })} />
          </label>
          <label>
            Thermal budget (200–60000 ms/min){' '}
            <input className="my-edinput" type="number" min={200} max={60000} step={100} style={{ width: 100 }} value={draft.thermal_budget_ms_per_min} disabled={!hive.enabled || hiveBusy} onChange={(e) => setDraft({ ...draft, thermal_budget_ms_per_min: Number(e.target.value) })} />
          </label>
          <button className="my-btn shoot" style={{ padding: '5px 10px', fontSize: 11 }} disabled={!hive.enabled || hiveBusy} onClick={saveConfig}>
            Save Hive config
          </button>
        </div>

        <div className="my-hwbar">
          <span>Daemon: <b className={daemon.running ? 'good' : ''}>{daemon.running ? 'running' : 'stopped'}</b></span>
          <span>Ticks: <b>{daemon.ticks}</b></span>
          <span>Last sync: <b>{formatEpochMs(daemon.last_sync_ts)}</b></span>
          <span>Auto-activated: <b>{daemon.auto_activated}</b></span>
          <span>Auto-published: <b>{daemon.auto_published}</b></span>
          <span>Thermal budget: <b>{daemon.budget_used_ms_last_60s.toFixed(0)} ms last 60s / {daemon.budget_cap_ms_per_min.toFixed(0)} ms per min cap</b></span>
          <span>Budget throttled: <b>{daemon.budget_throttled ? 'yes' : 'no'}</b></span>
          <span>Last error: <b className={daemon.last_error ? 'bad' : ''}>{daemon.last_error || 'none'}</b></span>
        </div>

        <div className="my-twrap">
          <table className="my-table">
            <thead>
              <tr><th>Silicon Partition</th><th>Target &amp; Geometry</th><th>Kernel DNA</th><th>Claimed Gain</th><th>Consensus</th><th>Bundle SHA-256</th><th>Local Re-Verify</th></tr>
            </thead>
            <tbody>
              {!hive.genomes.length ? (
                <tr>
                  <td colSpan={7} style={{ textAlign: 'center', padding: 18, color: 'var(--my-muted)' }}>
                    {hive.enabled
                      ? <>No Proof-Carrying Kernel Genomes in local Hive yet. Click <b>Publish All 0-ULP Winners</b> to mint &amp; share your silicon breakthroughs, or <b>Sync Fleet &amp; Hive</b> to pull from peers.</>
                      : <>Myelin Hive is off; no genomes are listed until it is enabled in Settings.</>}
                  </td>
                </tr>
              ) : hive.genomes.map((g) => (
                <tr key={g.genome_id}>
                  <td>
                    <span className="my-role">{g.chipLabel}</span>
                    <span className="my-gen" title={g.publisherPubkey}>
                      {g.sourceOrigin} · pub:{g.publisherShort || '—'}{g.liveTargetLabel ? ` · live:${g.liveTargetLabel}` : ''}
                    </span>
                  </td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>
                    <b>{g.role}</b> <span style={{ color: 'var(--my-muted)' }}>{g.targetLabel}</span>
                  </td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11.5 }}>{g.dna}</td>
                  <td>
                    <span className={`my-gain ${g.gainLabel.startsWith('+') ? 'pos' : ''}`}>{g.gainLabel}</span>
                    <span className="my-gen">{g.timingLabel}</span>
                  </td>
                  <td><span className="my-pill ok">{g.consensusLabel}</span></td>
                  <td style={{ fontFamily: 'var(--my-mono)', fontSize: 11, color: 'var(--my-cyan)' }} title={g.bundleSha256}>
                    {g.bundleShort}
                    {g.signed && <span className="my-gen" style={{ color: 'var(--my-green)' }}>{g.signedLabel}</span>}
                  </td>
                  <td>
                    <button
                      className={`my-btn ${g.matchesLive ? 'shoot' : ''}`}
                      style={{ padding: '4px 9px', fontSize: 11 }}
                      disabled={!hive.enabled || !g.matchesLive || verifyingId !== null}
                      onClick={() => verifyGenome(g.genome_id)}
                    >
                      {verifyingId === g.genome_id ? 'Verifying 0-ULP…' : g.verifyLabel}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  )
}
