import { useCallback, useEffect, useRef, useState } from 'react'
import { authHeaders } from '../api'
import type { Ctx } from '../ctx'
import { myelinApi, type MyelinEvent, type MyelinSource, type MyelinSpeedPoint, type MyelinStatus } from '../myelinApi'
import { runtimeView } from '../myelinView'
import { sseEvents } from '../sse'
import MyelinCanvas from './MyelinCanvas'
import MyelinEditor from './MyelinEditor'
import MyelinHiveGraph from './MyelinHiveGraph'
import MyelinOpenLab from './MyelinOpenLab'
import MyelinRoofline from './MyelinRoofline'

const nf = new Intl.NumberFormat()
const fmtTime = (ms: number) => new Date(ms).toTimeString().slice(0, 8)

function drawPlot(
  cv: HTMLCanvasElement | null,
  pts: MyelinSpeedPoint[],
  getVal: (p: MyelinSpeedPoint) => number,
  color: string,
  rgbaPrefix: string,
  emptyMsg: string,
  baseRef: number,
) {
  if (!cv) return
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const w = cv.clientWidth || 540
  const h = cv.clientHeight || 220
  cv.width = Math.round(w * dpr)
  cv.height = Math.round(h * dpr)
  const g = cv.getContext('2d')
  if (!g) return
  g.scale(dpr, dpr)
  g.clearRect(0, 0, w, h)

  const pad = { l: 48, r: 16, t: 18, b: 22 }
  const pw = w - pad.l - pad.r
  const ph = h - pad.t - pad.b
  let maxV = baseRef > 0 ? baseRef * 1.25 : 40
  let minV = Infinity
  for (const p of pts) {
    const v = getVal(p)
    if (v > maxV) maxV = v * 1.15
    if (v < minV) minV = v
  }
  const loV = pts.length >= 2 && Number.isFinite(minV) ? Math.max(0, Math.min(minV, baseRef || minV) * 0.78) : 0
  const span = Math.max(1, maxV - loV)

  g.strokeStyle = '#1f2938'
  g.lineWidth = 1
  g.fillStyle = '#8b98ae'
  g.font = '11px ui-monospace, monospace'
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ph * (1 - i / 4)
    g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke()
    const val = loV + (span * i) / 4
    g.fillText(val >= 100 ? Math.round(val).toString() : val.toFixed(1), 6, y + 4)
  }
  if (!pts.length) {
    g.fillStyle = '#8b98ae'
    g.font = '12.5px system-ui, sans-serif'
    g.fillText(emptyMsg, pad.l + 14, pad.t + ph / 2)
    return
  }
  const yAt = (v: number) => pad.t + ph * (1 - Math.max(0, Math.min(1, (v - loV) / span)))
  const xAt = (i: number) => (pts.length === 1 ? pad.l + pw * 0.5 : pad.l + (i / (pts.length - 1)) * pw)

  if (baseRef > 0) {
    const yb = yAt(baseRef)
    g.save()
    g.strokeStyle = 'rgba(255, 190, 70, .42)'; g.lineWidth = 1; g.setLineDash([4, 4])
    g.beginPath(); g.moveTo(pad.l, yb); g.lineTo(w - pad.r, yb); g.stroke()
    g.restore()
  }
  if (pts.length >= 2) {
    const grad = g.createLinearGradient(0, pad.t, 0, pad.t + ph)
    grad.addColorStop(0, `${rgbaPrefix}0.26)`)
    grad.addColorStop(1, `${rgbaPrefix}0.0)`)
    g.fillStyle = grad
    g.beginPath()
    g.moveTo(xAt(0), pad.t + ph)
    pts.forEach((p, i) => g.lineTo(xAt(i), yAt(getVal(p))))
    g.lineTo(xAt(pts.length - 1), pad.t + ph)
    g.closePath()
    g.fill()
  }
  let prevEvo = pts[0].evolved
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i]
    if (b.evolved > prevEvo) {
      const x = xAt(i)
      g.strokeStyle = `${rgbaPrefix}0.45)`; g.lineWidth = 1.2
      g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, pad.t + ph); g.stroke()
      g.fillStyle = color; g.font = '700 9.5px ui-monospace, monospace'
      g.fillText('SWAP', x + 3, pad.t + 10)
      prevEvo = b.evolved
    }
    g.strokeStyle = b.mode === 'myelin' ? color : '#ffbe46'
    g.lineWidth = 2.6
    g.beginPath()
    g.moveTo(xAt(i - 1), yAt(getVal(a)))
    g.lineTo(xAt(i), yAt(getVal(b)))
    g.stroke()
  }
  const last = pts[pts.length - 1]
  const lx = xAt(pts.length - 1), ly = yAt(getVal(last))
  const lc = last.mode === 'myelin' ? color : '#ffbe46'
  g.fillStyle = lc; g.shadowColor = lc; g.shadowBlur = 12
  g.beginPath(); g.arc(lx, ly, 4.2, 0, Math.PI * 2); g.fill()
  g.shadowBlur = 0
  g.font = '700 11px ui-monospace, monospace'
  const lv = getVal(last)
  const lbl = lv >= 100 ? `${Math.round(lv)} tok/s` : `${lv.toFixed(1)} tok/s`
  g.fillText(lbl, Math.min(w - pad.r - 68, Math.max(pad.l + 4, lx - 24)), Math.max(pad.t + 12, ly - 9))
}

function geneClass(tok: string, evolved: boolean): string {
  if (!evolved) return 'my-gene'
  if (tok === 'M1' || tok === 'IXS' || tok === 'MTG' || tok === 'PF0' || tok === 'PF2' || tok.startsWith('U')) return 'my-gene hot'
  if (tok === 'TN2' || (tok.startsWith('RM') && tok !== 'RM1') || tok.startsWith('SGM') || tok.startsWith('SWZ') || tok === 'LONG') return 'my-gene tile'
  if (tok.startsWith('SK')) return 'my-gene sk'
  return 'my-gene'
}

type Verdict = { baseTps: number; baseDt: number; myelinTps: number; myelinDt: number; gain: number; exact: boolean }
type FeedFilter = 'all' | 'wins' | 'genetics' | 'forage'

const FUEL_PROMPTS = [
  { text: 'List 5 hardware limits of unified memory GPU decoding in concise bullets.', max: 112 },
  { text: `${'Metal 4 simdgroup matrix operations, register-resident dequantization, L2 cache swizzling, and threadgroup memory compaction on unified memory silicon. '.repeat(20)}\nSummarize the top three optimization levers in 4 bullets.`, max: 80 },
  { text: 'Explain how partial-sum reduction trades threadgroup occupancy against barrier synchronization latency.', max: 112 },
  { text: `${'Autoregressive token decoding is DRAM bandwidth-bound while long-context prefill transitions toward tensor-core compute saturation across wide projections. '.repeat(24)}\nGive a 3-sentence synthesis.`, max: 80 },
]

export default function Myelin({ engine, settings, saveSettings, toast }: Ctx) {
  const [status, setStatus] = useState<MyelinStatus | null>(null)
  const [events, setEvents] = useState<MyelinEvent[]>([])
  const [feedFilter, setFeedFilter] = useState<FeedFilter>('all')
  const [sseState, setSseState] = useState('connecting…')
  const [source, setSource] = useState<MyelinSource | null>(null)
  const [shootout, setShootout] = useState<{ busy: boolean; note: string; verdict: Verdict | null }>({ busy: false, note: '', verdict: null })
  const [fuelBusy, setFuelBusy] = useState(false)
  const fuelCtl = useRef<AbortController | null>(null)
  const lastSeq = useRef(0)
  const decCv = useRef<HTMLCanvasElement>(null)
  const preCv = useRef<HTMLCanvasElement>(null)

  const refresh = useCallback(async () => {
    try {
      const d = await myelinApi.status()
      setStatus(d)
      if (d.events?.length) {
        const fresh = d.events.filter((e) => e.seq > lastSeq.current)
        if (fresh.length) {
          lastSeq.current = fresh[fresh.length - 1].seq
          setEvents((prev) => [...prev, ...fresh].slice(-140))
        }
      }
    } catch {
      setStatus(null)
    }
  }, [])

  useEffect(() => {
    refresh()
    const id = setInterval(refresh, 1400)
    return () => clearInterval(id)
  }, [refresh])

  // Streaming SSE via fetch so x-studio-token auth headers work even on token-protected TensorFold Web hosts.
  useEffect(() => {
    const ctl = new AbortController()
    let alive = true
    ;(async () => {
      while (alive) {
        try {
          const r = await fetch(`/engine/v1/myelin/events?after=${lastSeq.current}`, { headers: authHeaders(), signal: ctl.signal })
          if (!r.ok || !r.body) { setSseState('offline'); await new Promise((res) => setTimeout(res, 2500)); continue }
          setSseState('SSE live')
          const reader = r.body.getReader()
          const dec = new TextDecoder()
          let buf = ''
          while (alive) {
            const { value, done } = await reader.read()
            if (done) break
            buf += dec.decode(value, { stream: true })
            const parsed = sseEvents(buf)
            buf = parsed.rest
            for (const raw of parsed.events) {
              try {
                const ev = JSON.parse(raw) as MyelinEvent
                if (typeof ev.seq === 'number' && ev.seq > lastSeq.current) {
                  lastSeq.current = ev.seq
                  setEvents((prev) => [...prev, ev].slice(-140))
                  refresh()
                }
              } catch { /* ignore heartbeat/disabled frames */ }
            }
          }
        } catch {
          if (!alive) break
          setSseState('reconnecting…')
          await new Promise((res) => setTimeout(res, 2000))
        }
      }
    })()
    return () => { alive = false; ctl.abort() }
  }, [refresh])

  useEffect(() => {
    const draw = () => {
      const decPts = (status?.speed ?? []).filter((p) => (p.decode_tps ?? 0) > 0)
      const prePts = (status?.prefill_speed ?? status?.speed ?? []).filter((p) => (p.prefill_tps ?? 0) > 0)
      drawPlot(decCv.current, decPts, (p) => p.decode_tps ?? 0, '#2ef2a2', 'rgba(46,242,162,', 'Send a chat or click Live A/B Shootout to plot Decode tok/s…', status?.summary?.baseline_decode_tps ?? 0)
      drawPlot(preCv.current, prePts, (p) => p.prefill_tps ?? 0, '#38d6ff', 'rgba(56,214,255,', 'Send a longer prompt to plot Prefill tok/s…', status?.summary?.baseline_prefill_tps ?? 0)
    }
    draw()
    addEventListener('resize', draw)
    return () => removeEventListener('resize', draw)
  }, [status])

  const switchMode = async (m: 'myelin' | 'baseline') => {
    try { await myelinApi.setMode(m); refresh() } catch (e) { toast(String(e), 'bad') }
  }
  const toggleContinuous = async () => {
    const next = !(status?.continuous ?? true)
    try { await myelinApi.setContinuous(next); toast(next ? 'Continuous evolution ON' : 'Continuous evolution paused'); refresh() } catch (e) { toast(String(e), 'bad') }
  }
  const triggerStep = async () => {
    try { await myelinApi.step(); toast('Triggered Myelin evolution pass'); refresh() } catch (e) { toast(String(e), 'bad') }
  }
  const reset = async () => {
    try { await myelinApi.reset(false); toast('Reset myelinated kernels to baseline'); refresh() } catch (e) { toast(String(e), 'bad') }
  }
  const inspect = async (id: number) => {
    try { setSource(await myelinApi.source(id)) } catch (e) { toast(String(e), 'bad') }
  }
  const inspectOpen = async (openId: number) => {
    try { setSource(await myelinApi.sourceOpen(openId)) } catch (e) { toast(String(e), 'bad') }
  }
  const reloadSource = async (kind: 'matmul' | 'open', id: number) => {
    setSource(kind === 'open' ? await myelinApi.sourceOpen(id) : await myelinApi.source(id))
  }
  const rollbackPathway = async (id: number, role: string) => {
    try {
      await myelinApi.rollback(id)
      toast(`Reverted ${role} to static baseline`)
      setSource(null)
      refresh()
    } catch (e) { toast(String(e), 'bad') }
  }
  const exportProof = () => {
    if (!status) return
    const pack = {
      generator: 'TensorFold Myelin',
      exported_at: new Date().toISOString(),
      hardware: { chip: status.chip, bandwidth_gbs: status.chip_gbs, peak_tflops: status.chip_tflops, peak_achieved_gbs: status.peak_gbs },
      model: status.model,
      gate: 'output bytes equal to the replaced kernel on the gate\'s test inputs',
      summary: status.summary,
      model_profile: status.model_profile,
      receipts: status.receipts,
      open_kernels: status.open_kernels,
      pathways: status.shapes,
      recent_events: events.slice(-60),
    }
    const blob = new Blob([JSON.stringify(pack, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `myelin-proof-${(status.model ?? 'model').replace(/[^a-z0-9._-]+/gi, '_')}.json`
    a.click()
    URL.revokeObjectURL(url)
    toast('Exported reproducible Myelin 0-ULP Proof Pack (.json)')
  }

  useEffect(() => () => fuelCtl.current?.abort(), [])

  const toggleFuel = async () => {
    if (fuelBusy) {
      fuelCtl.current?.abort()
      fuelCtl.current = null
      setFuelBusy(false)
      return
    }
    const ctl = new AbortController()
    fuelCtl.current = ctl
    setFuelBusy(true)
    const model = engine?.model_ids?.[0] ?? engine?.model ?? status?.model ?? 'default'
    try {
      for (const p of FUEL_PROMPTS) {
        if (ctl.signal.aborted) break
        await fetch('/engine/v1/chat/completions', {
          method: 'POST',
          signal: ctl.signal,
          headers: { 'content-type': 'application/json', ...authHeaders() },
          body: JSON.stringify({ model, messages: [{ role: 'user', content: p.text }], max_tokens: p.max, temperature: 0.0, chat_template_kwargs: { enable_thinking: false }, stream: false }),
        })
        refresh()
      }
    } catch {
      if (!ctl.signal.aborted) toast('Traffic burst stopped', 'bad')
    } finally {
      if (fuelCtl.current === ctl) fuelCtl.current = null
      setFuelBusy(false)
    }
  }

  const runShootout = async () => {
    if (shootout.busy) return
    setShootout({ busy: true, note: 'Running Baseline greedy pass (1/2)…', verdict: null })
    try {
      const model = engine?.model_ids?.[0] ?? engine?.model ?? status?.model ?? 'default'
      const prompt = 'Explain why memory bandwidth bounds autoregressive LLM decoding on unified memory GPUs and list four kernel scheduling optimizations.'
      const runOnce = async (mode: 'baseline' | 'myelin') => {
        await myelinApi.setMode(mode)
        const t0 = performance.now()
        const r = await fetch('/engine/v1/chat/completions', {
          method: 'POST',
          headers: { 'content-type': 'application/json', ...authHeaders() },
          body: JSON.stringify({ model, messages: [{ role: 'user', content: prompt }], max_tokens: 128, temperature: 0.0, chat_template_kwargs: { enable_thinking: false }, stream: false }),
        })
        if (!r.ok) throw new Error(`Chat HTTP ${r.status}`)
        const j = await r.json()
        const dt = (performance.now() - t0) / 1000
        const toks = j.usage?.completion_tokens ?? 128
        const msg = j.choices?.[0]?.message
        const text = `${msg?.content ?? ''}\0${msg?.reasoning_content ?? ''}`
        return { tps: toks / dt, dt, text }
      }
      const b = await runOnce('baseline')
      setShootout({ busy: true, note: `Baseline finished (${b.tps.toFixed(1)} tok/s). Flipping live to Myelin (2/2)…`, verdict: null })
      const m = await runOnce('myelin')
      const gain = ((m.tps - b.tps) / b.tps) * 100
      setShootout({ busy: false, note: '', verdict: { baseTps: b.tps, baseDt: b.dt, myelinTps: m.tps, myelinDt: m.dt, gain, exact: b.text === m.text } })
      refresh()
    } catch (e) {
      setShootout({ busy: false, note: `Shootout failed: ${e}`, verdict: null })
      await myelinApi.setMode('myelin').catch(() => {})
    }
  }

  const s = status?.summary
  const isMyelin = status?.mode === 'myelin'
  const isContinuous = status?.continuous ?? true
  const shapes = [...(status?.shapes ?? [])].sort((a, b) => b.calls * b.weight_mb - a.calls * a.weight_mb)
  const decPct = s && s.baseline_decode_tps > 0 && s.latest_decode_tps > 0 ? ((s.latest_decode_tps - s.baseline_decode_tps) / s.baseline_decode_tps) * 100 : null
  const prePct = s && s.baseline_prefill_tps > 0 && s.latest_prefill_tps > 0 ? ((s.latest_prefill_tps - s.baseline_prefill_tps) / s.baseline_prefill_tps) * 100 : null
  const chipGbs = status?.chip_gbs ?? 614
  const peakBwPct = status?.peak_gbs && chipGbs > 0 ? Math.min(100, (status.peak_gbs / chipGbs) * 100) : 0
  const dnaPct = s?.space_total ? Math.min(100, Math.round(((s.explored ?? 0) / s.space_total) * 100)) : 0
  const runtime = runtimeView(status)

  return (
    <section className="myelin-view">
      <div className="my-top">
        <div className="my-brand">
          <span className={`my-beacon ${status?.enabled ? (isMyelin ? 'on' : 'base') : ''}`} />
          <h1>TensorFold · <span>MYELIN</span></h1>
          <span className="my-chip">{status?.enabled ? `${runtime.chipLabel} · ${Math.round(chipGbs)} GB/s · ${status.model}` : engine?.status === 'running' ? 'Myelin off on running engine' : 'Engine not running'}</span>
        </div>
        <div className="my-controls">
          {status?.enabled && <>
            <div className="my-seg" role="group" aria-label="Live A/B Mode">
              <button className={isMyelin ? 'act-on' : ''} onClick={() => switchMode('myelin')}>Myelin Live</button>
              <button className={!isMyelin ? 'act-base' : ''} onClick={() => switchMode('baseline')}>Baseline A/B</button>
            </div>
            <button className={`my-btn ${isContinuous ? 'cont-on' : ''}`} onClick={toggleContinuous}>Continuous: {isContinuous ? 'ON' : 'OFF'}</button>
            <button className={`my-btn ${fuelBusy ? 'fuel-on' : ''}`} disabled={shootout.busy} onClick={toggleFuel}>{fuelBusy ? 'Stop Traffic Burst' : 'Fuel Evolution'}</button>
            <button className="my-btn shoot" disabled={shootout.busy || fuelBusy} onClick={runShootout}>{shootout.busy ? 'Running A/B…' : 'Run Live A/B Shootout'}</button>
            <button className="my-btn" onClick={triggerStep}>Evolve Now</button>
            <button className="my-btn" onClick={exportProof}>Export Proof</button>
            <button className="my-btn danger" onClick={reset}>Reset</button>
          </>}
        </div>
      </div>

      <div className="my-pulse">
        <div className="my-pulse-l">
          <span className="my-ptag">{status?.enabled ? (isMyelin ? `GEN ${s?.max_gen ?? 1}` : 'A/B BASE') : 'OFF'}</span>
          <span>{status?.enabled ? (status.activity || 'Watching live GPU weight reads…') : 'Enable Myelin in Settings (or start with --myelin) to synthesize and hot-swap Metal 4 kernels live.'}</span>
        </div>
        <div className="my-pstats">
          <span>DNA <b>{s?.space_total ? `${nf.format(s.explored ?? 0)}/${nf.format(s.space_total)} (${dnaPct}%)` : '0'}</b></span>
          <span>0-ULP <b>{s ? `${s.exact_passes}/${s.exact_checks}` : '0/0'}</b></span>
          <span>Transfers <b>{nf.format(s?.transfers ?? 0)}</b></span>
          <span>Breeds <b>{nf.format(s?.breeds ?? 0)}</b></span>
          <span>Forage <b>{nf.format(s?.forage_wins ?? 0)}</b></span>
          <span>Policy <b>{status?.commit_every === 0 ? '1 CB' : `CB=${status?.commit_every ?? 4}`}</b></span>
          <span style={{ color: sseState === 'SSE live' ? 'var(--my-accent)' : 'var(--my-muted)' }}>{sseState}</span>
        </div>
      </div>

      {runtime.synthesizerNote && (
        <div className="my-banner">{runtime.synthesizerNote}</div>
      )}

      {!status?.enabled && (
        <div className="my-banner">
          Myelin is currently off on the connected engine. Start with <code>--myelin</code> (strict 0-ULP), or turn it on for your next launch here:{' '}
          <button className="my-btn" style={{ marginLeft: 8 }} onClick={() => saveSettings({ myelin: true }).then(() => toast('Myelin enabled for next engine start'))} disabled={!!settings?.myelin}>
            {settings?.myelin ? 'Myelin enabled for next start' : 'Enable --myelin in Settings'}
          </button>
        </div>
      )}

      {(shootout.note || shootout.verdict) && (
        <div className="my-verdict">
          {shootout.note && <div><b>Live A/B Shootout:</b> {shootout.note}</div>}
          {shootout.verdict && <>
            <div><b>Live A/B Shootout Complete</b> · {shootout.verdict.exact ? <span style={{ color: 'var(--my-accent)' }}>100% BIT-IDENTICAL OUTPUT</span> : <span style={{ color: 'var(--my-warm)' }}>OUTPUT DIFFERED</span>}</div>
            <div className="my-vgrid">
              <span>Baseline: <b style={{ color: 'var(--my-warm)' }}>{shootout.verdict.baseTps.toFixed(1)} tok/s</b> ({shootout.verdict.baseDt.toFixed(2)}s)</span>
              <span>→</span>
              <span>Myelin: <span className="my-vbig">{shootout.verdict.myelinTps.toFixed(1)} tok/s</span> ({shootout.verdict.myelinDt.toFixed(2)}s)</span>
              <span className={`my-delta ${shootout.verdict.gain >= 0 ? 'up' : ''}`}>{shootout.verdict.gain >= 0 ? '+' : ''}{shootout.verdict.gain.toFixed(2)}% live speedup</span>
            </div>
          </>}
        </div>
      )}

      <div className="my-heroes">
        <div className={`my-hero ${status?.enabled && !isMyelin ? 'base' : ''}`}>
          <div className="my-htop"><span className="my-hlbl">Decode Velocity</span><span className={`my-delta ${decPct != null && decPct >= 0.5 ? 'up' : ''}`}>{decPct == null ? 'waiting' : `${decPct >= 0 ? '+' : ''}${decPct.toFixed(1)}% vs start`}</span></div>
          <div className="my-big"><span className="my-num">{s?.latest_decode_tps ? s.latest_decode_tps.toFixed(1) : '—'}</span><span className="my-unit">tok/s</span></div>
          <div className="my-hmeta"><span>Peak <b>{s?.peak_decode_tps ? `${s.peak_decode_tps.toFixed(1)} tok/s` : '—'}</b></span><span>Start <b>{s?.baseline_decode_tps ? `${s.baseline_decode_tps.toFixed(1)} tok/s` : '—'}</b></span><span>{isMyelin ? 'MYELIN LIVE' : 'BASELINE'}</span></div>
        </div>
        <div className={`my-hero cyan ${status?.enabled && !isMyelin ? 'base' : ''}`}>
          <div className="my-htop"><span className="my-hlbl">Prefill Velocity</span><span className={`my-delta ${prePct != null && prePct >= 0.5 ? 'cyan' : ''}`}>{prePct == null ? 'waiting' : `${prePct >= 0 ? '+' : ''}${prePct.toFixed(1)}% vs start`}</span></div>
          <div className="my-big"><span className="my-num">{s?.latest_prefill_tps ? nf.format(Math.round(s.latest_prefill_tps)) : '—'}</span><span className="my-unit">tok/s</span></div>
          <div className="my-hmeta"><span>Peak <b>{s?.peak_prefill_tps ? `${nf.format(Math.round(s.peak_prefill_tps))} tok/s` : '—'}</b></span><span>Start <b>{s?.baseline_prefill_tps ? `${nf.format(Math.round(s.baseline_prefill_tps))} tok/s` : '—'}</b></span><span>Prompt chunks</span></div>
        </div>
        <div className="my-hero mix">
          <div className="my-htop"><span className="my-hlbl">Myelinated Silicon</span><span className="my-delta up">BYTES EQUAL · GEN {s?.max_gen ?? 1}</span></div>
          <div className="my-big"><span className="my-num">{s ? `${s.overall_gain_pct >= 0 ? '+' : ''}${s.overall_gain_pct.toFixed(1)}%` : '+0.0%'}</span><span className="my-unit">{s ? `${s.evolved} / ${s.shapes} pathways` : '0 / 0 pathways'}</span></div>
          <div className="my-hmeta"><span>Peak BW <b>{status?.peak_gbs ? `${Math.round(status.peak_gbs)} GB/s (${Math.round(peakBwPct)}%)` : '—'}</b></span><span>Swaps <b>{nf.format(s?.promoted ?? 0)}</b></span><span>Proven <b>{s?.proven ?? 0}/{s?.shapes ?? 0}</b></span></div>
          <div className="my-sheath"><i style={{ width: `${s && s.shapes > 0 ? Math.min(100, (s.evolved / s.shapes) * 100) : 0}%` }} /></div>
        </div>
      </div>

      <MyelinCanvas status={status} events={events} onInspect={inspect} />

      <MyelinRoofline status={status} onInspect={inspect} />

      <div className="my-charts">
        <div className="my-panel">
          <div className="my-phead"><h2>Decode Throughput Evolution (tok/s)</h2><span>{(status?.speed ?? []).filter((p) => (p.decode_tps ?? 0) > 0).length} rounds</span></div>
          <div className="my-cwrap">
            <canvas className="my-plot" ref={decCv} />
            <div className="my-legend"><span><i style={{ background: 'var(--my-accent)' }} />Myelin Live</span><span><i style={{ background: 'var(--my-warm)' }} />Baseline A/B</span><span><i style={{ background: 'rgba(46,242,162,.45)' }} />Kernel Hot-Swap</span></div>
          </div>
        </div>
        <div className="my-panel">
          <div className="my-phead"><h2>Prefill Throughput Evolution (tok/s)</h2><span>{(status?.prefill_speed ?? []).length} chunks</span></div>
          <div className="my-cwrap">
            <canvas className="my-plot" ref={preCv} />
            <div className="my-legend"><span><i style={{ background: 'var(--my-cyan)' }} />Myelin Prefill</span><span><i style={{ background: 'var(--my-warm)' }} />Baseline A/B</span><span><i style={{ background: 'rgba(56,214,255,.45)' }} />Dedicated History</span></div>
          </div>
        </div>
      </div>

      <div className="my-panel">
        <div className="my-phead">
          <h2>Live Neural Mutation, Crossover &amp; Transfer Stream</h2>
          <div className="my-ftabs">
            {([
              ['all', `All (${events.length})`],
              ['wins', `Breakthroughs (${events.filter((e) => e.kind === 'promoted' || e.kind === 'cached' || e.kind === 'transfer' || e.kind === 'breed' || e.kind === 'forage').length})`],
              ['genetics', `Transfer & Breed (${events.filter((e) => e.kind === 'transfer' || e.kind === 'breed').length})`],
              ['forage', `Forage (${events.filter((e) => e.kind === 'forage').length})`],
            ] as const).map(([id, label]) => (
              <button key={id} className={`my-ftab ${feedFilter === id ? 'on' : ''}`} onClick={() => setFeedFilter(id)}>{label}</button>
            ))}
          </div>
        </div>
        <div className="my-feed">
          {(() => {
            const shown = events.filter((e) =>
              feedFilter === 'all' ? true
                : feedFilter === 'wins' ? (e.kind === 'promoted' || e.kind === 'cached' || e.kind === 'transfer' || e.kind === 'breed' || e.kind === 'forage')
                  : feedFilter === 'genetics' ? (e.kind === 'transfer' || e.kind === 'breed')
                    : e.kind === 'forage',
            )
            if (!shown.length) return <div style={{ padding: 20, textAlign: 'center', color: 'var(--my-muted)' }}>{events.length ? 'No matching events in this filter yet.' : <>Send a chat or click <b>Fuel Evolution</b> to watch live GPU mutations stream in.</>}</div>
            return [...shown].reverse().map((e) => (
              <div className="my-ev" key={e.seq}>
                <span className="my-ev-t">{fmtTime(e.ts)}</span>
                <span className={`my-tag ${e.kind}`}>{e.kind === 'promoted' ? 'HOT-SWAP' : e.kind === 'mode_change' ? 'A/B' : e.kind.toUpperCase()}</span>
                <span>{e.message}</span>
              </div>
            ))
          })()}
        </div>
      </div>

      <div className="my-panel">
        <div className="my-phead"><h2>Weight-Read Roofline Radar</h2><span>{shapes.length} pathways tracked</span></div>
        <div className="my-twrap">
          <table className="my-table">
            <thead><tr><th>Weight Pathway</th><th>Shape &amp; Bytes</th><th>Traffic</th><th>Active Kernel DNA</th><th>Silicon Roofline</th><th>Latency</th><th>Gain</th><th>State</th><th>Shader</th></tr></thead>
            <tbody>
              {!shapes.length ? <tr><td colSpan={9} style={{ textAlign: 'center', padding: 24, color: 'var(--my-muted)' }}>Waiting for live inference traffic…</td></tr>
                : shapes.map((sh) => {
                  const bwPct = Math.max(0, Math.min(100, sh.bw_pct || 0))
                  const bwCls = bwPct >= 75 ? '' : bwPct >= 50 ? 'warm' : 'hot'
                  const stCls = sh.state === 'proven' ? 'proven' : sh.state === 'foraging' ? 'forage' : sh.state === 'evolved' || sh.state === 'optimal' ? 'ok' : (sh.state === 'compiling' || sh.state === 'benchmarking' ? 'busy' : '')
                  const stLbl = sh.state === 'proven' ? 'PROVEN OPTIMAL' : sh.state === 'foraging' ? 'FORAGING' : sh.state === 'evolved' ? (sh.bit_exact ? 'MYELIN · 0-ULP' : 'MYELIN · NOT 0-ULP') : sh.state.toUpperCase()
                  return (
                    <tr key={sh.id}>
                      <td><span className="my-role">{sh.role}</span><span className={`my-phase ${sh.phase}`}>{sh.phase}</span></td>
                      <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>{sh.n}×{sh.k} <span style={{ color: 'var(--my-muted)' }}>q{sh.bits}g{sh.group} · {sh.weight_mb.toFixed(1)} MB</span></td>
                      <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>{nf.format(sh.calls)} <span style={{ color: 'var(--my-muted)' }}>r={sh.last_rows}</span></td>
                      <td><span className="my-genes">{sh.active_dna.split('·').map((tok, i) => <span key={i} className={geneClass(tok, sh.promotions > 0)}>{tok}</span>)}</span></td>
                      <td>
                        <div style={{ font: '11.5px/1 var(--my-mono)' }}>{sh.achieved_gbs > 0 ? Math.round(sh.achieved_gbs) : '—'} / {Math.round(chipGbs)} GB/s <span style={{ color: 'var(--my-muted)' }}>({Math.round(bwPct)}%)</span></div>
                        <div className="my-bwbar"><i className={bwCls} style={{ width: `${bwPct}%` }} /></div>
                      </td>
                      <td style={{ fontFamily: 'var(--my-mono)', fontSize: 12 }}>
                        <div>{sh.active_us > 0 ? `${sh.baseline_us.toFixed(1)} → ${sh.active_us.toFixed(1)} µs` : `roof ${sh.roofline_us.toFixed(1)} µs`}</div>
                        {(sh.active_tgem ?? 0) > 0 && <span className="my-gen">TGEM {sh.active_tgem} B · {sh.active_occ} th</span>}
                      </td>
                      <td><span className={`my-gain ${sh.gain_pct >= 1 ? 'pos' : ''}`}>{sh.active_us > 0 ? `${sh.gain_pct >= 0 ? '+' : ''}${sh.gain_pct.toFixed(1)}%` : '—'}</span></td>
                      <td>
                        <span className={`my-pill ${stCls}`}>{stLbl}</span>
                        <span className="my-gen">
                          G{sh.gen ?? 1} · {sh.explored ?? sh.tested}/{sh.space ?? '?'} DNA
                          {(sh.witness_calls ?? 0) > 0 ? ` · ✓ ${nf.format(sh.witness_calls!)} calls` : ''}
                          {(sh.journal_depth ?? 0) > 0 ? ` · J:${sh.journal_depth}` : ''}
                        </span>
                      </td>
                      <td><button className="my-btn" style={{ padding: '5px 9px', fontSize: 11 }} onClick={() => inspect(sh.id)}>{sh.custom ? 'Custom M4' : 'Edit M4'}</button></td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
      </div>

      <MyelinOpenLab status={status} onInspectOpen={inspectOpen} onRefreshStatus={refresh} toast={toast} />

      <MyelinHiveGraph status={status} onRefreshStatus={refresh} toast={toast} />

      {source && (
        <MyelinEditor
          source={source}
          onClose={() => setSource(null)}
          onMutated={refresh}
          onReload={reloadSource}
          onRollbackBaseline={rollbackPathway}
          toast={toast}
        />
      )}
    </section>
  )
}
