// Interactive Log-Log Silicon Roofline scatter plot showing real Baseline -> Myelin ascent toward the hardware ceiling.
import { useEffect, useRef, useState } from 'react'
import type { MyelinShape, MyelinStatus } from '../myelinApi'
import { runtimeView } from '../myelinView'

type Pt = { id: number; x: number; y: number; bx: number; by: number; shape: MyelinShape }

const AI_MIN = 0.5
const AI_MAX = 1024
const GF_MIN = 80
const GF_MAX = 80000

export default function MyelinRoofline({ status, onInspect }: { status: MyelinStatus | null; onInspect: (id: number) => void }) {
  const cvRef = useRef<HTMLCanvasElement>(null)
  const ptsRef = useRef<Pt[]>([])
  const [hover, setHover] = useState<MyelinShape | null>(null)
  const hoverId = hover?.id ?? null

  useEffect(() => {
    const draw = () => {
      const cv = cvRef.current
      if (!cv) return
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const w = cv.clientWidth || 960
      const h = cv.clientHeight || 236
      cv.width = Math.round(w * dpr)
      cv.height = Math.round(h * dpr)
      const g = cv.getContext('2d')
      if (!g) return
      g.save()
      g.scale(dpr, dpr)
      g.clearRect(0, 0, w, h)

      const pad = { l: 58, r: 22, t: 22, b: 32 }
      const pw = w - pad.l - pad.r
      const ph = h - pad.t - pad.b
      const xOf = (ai: number) => pad.l + ((Math.log10(Math.max(AI_MIN, Math.min(AI_MAX, ai))) - Math.log10(AI_MIN)) / (Math.log10(AI_MAX) - Math.log10(AI_MIN))) * pw
      const yOf = (gf: number) => pad.t + ph * (1 - (Math.log10(Math.max(GF_MIN, Math.min(GF_MAX, gf))) - Math.log10(GF_MIN)) / (Math.log10(GF_MAX) - Math.log10(GF_MIN)))

      // Log grid lines.
      g.strokeStyle = 'rgba(36, 48, 66, 0.55)'
      g.lineWidth = 1
      g.fillStyle = '#6c7c96'
      g.font = '10px ui-monospace, monospace'
      for (const ai of [1, 4, 16, 64, 256, 1024]) {
        const x = xOf(ai)
        g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, pad.t + ph); g.stroke()
        g.textAlign = 'center'
        g.fillText(`${ai}`, x, h - 14)
      }
      g.fillStyle = '#8b98ae'
      g.textAlign = 'center'
      g.fillText('Arithmetic Intensity (FLOPs / Byte)', pad.l + pw * 0.5, h - 2)
      for (const gf of [100, 1000, 10000, 50000]) {
        const y = yOf(gf)
        g.beginPath(); g.moveTo(pad.l, y); g.lineTo(pad.l + pw, y); g.stroke()
        g.textAlign = 'right'
        g.fillText(gf >= 1000 ? `${gf / 1000}T` : `${gf}G`, pad.l - 7, y + 3.5)
      }

      const bw = status?.chip_gbs ?? 614
      const peakGf = (status?.chip_tflops ?? 48) * 1000
      const ridgeAi = peakGf / bw

      // Shaded physics ceiling (impossible region above roofline).
      const rx = xOf(ridgeAi)
      g.fillStyle = 'rgba(255, 107, 107, 0.045)'
      g.beginPath()
      g.moveTo(pad.l, pad.t)
      g.lineTo(pad.l + pw, pad.t)
      g.lineTo(pad.l + pw, yOf(peakGf))
      g.lineTo(rx, yOf(peakGf))
      g.lineTo(xOf(AI_MIN), yOf(bw * AI_MIN))
      g.closePath()
      g.fill()

      // Ridge vertical divider separating Memory-Bound vs Compute-Bound.
      g.save()
      g.strokeStyle = 'rgba(139, 152, 174, 0.3)'
      g.setLineDash([4, 4])
      g.beginPath(); g.moveTo(rx, pad.t); g.lineTo(rx, pad.t + ph); g.stroke()
      g.restore()
      g.fillStyle = '#7b8aa3'
      g.font = '650 9.5px ui-monospace, monospace'
      g.textAlign = 'right'
      g.fillText('MEMORY-BOUND (DECODE)', rx - 8, pad.t + 12)
      g.textAlign = 'left'
      g.fillText('COMPUTE-BOUND (PREFILL)', rx + 8, pad.t + 12)

      // Glowing Roofline hardware ceiling line.
      g.save()
      g.strokeStyle = '#38d6ff'
      g.lineWidth = 2.2
      g.shadowColor = '#38d6ff'; g.shadowBlur = 10
      g.beginPath()
      g.moveTo(xOf(AI_MIN), yOf(bw * AI_MIN))
      g.lineTo(rx, yOf(peakGf))
      g.lineTo(pad.l + pw, yOf(peakGf))
      g.stroke()
      g.restore()
      g.fillStyle = '#7fe4ff'
      g.font = '700 10px ui-monospace, monospace'
      g.textAlign = 'right'
      g.fillText(`${Math.round(bw)} GB/s DRAM · ${(peakGf / 1000).toFixed(0)} TFLOP/s PEAK`, pad.l + pw - 6, yOf(peakGf) - 7)

      // Plot every live pathway with Baseline -> Myelin ascent vectors.
      const pts: Pt[] = []
      const shapes = (status?.shapes ?? []).filter((s) => (s.active_gflops ?? 0) > 0 && (s.ai ?? 0) > 0)
      for (const sh of shapes) {
        const ai = sh.ai ?? 1
        const ax = xOf(ai)
        const ay = yOf(sh.active_gflops ?? GF_MIN)
        const by = yOf(sh.base_gflops ?? sh.active_gflops ?? GF_MIN)
        pts.push({ id: sh.id, x: ax, y: ay, bx: ax, by, shape: sh })
        const col = sh.phase === 'decode' ? '#2ef2a2' : '#38d6ff'
        const isHov = hoverId === sh.id

        if (sh.promotions > 0 && Math.abs(by - ay) > 2) {
          g.strokeStyle = 'rgba(255, 190, 70, 0.55)'
          g.lineWidth = 1.5
          g.beginPath(); g.moveTo(ax, by); g.lineTo(ax, ay); g.stroke()
          g.strokeStyle = '#ffbe46'
          g.lineWidth = 1.5
          g.beginPath(); g.arc(ax, by, 3.2, 0, Math.PI * 2); g.stroke()
        }
        g.fillStyle = sh.promotions > 0 ? col : '#8b98ae'
        g.shadowColor = col; g.shadowBlur = isHov ? 16 : sh.promotions > 0 ? 10 : 0
        g.beginPath(); g.arc(ax, ay, isHov ? 6.5 : sh.promotions > 0 ? 4.8 : 3.5, 0, Math.PI * 2); g.fill()
        g.shadowBlur = 0
        if (isHov || sh.gain_pct >= 5 || sh.bw_pct >= 88) {
          g.fillStyle = isHov ? '#fff' : '#dce7f7'
          g.font = '650 9.5px ui-monospace, monospace'
          g.textAlign = ax > pad.l + pw * 0.72 ? 'right' : 'left'
          const dx = ax > pad.l + pw * 0.72 ? -9 : 9
          g.fillText(`${sh.role}${sh.gain_pct >= 0.5 ? ` +${sh.gain_pct.toFixed(0)}%` : ''}`, ax + dx, ay + 3)
        }
      }
      ptsRef.current = pts
      if (!shapes.length) {
        g.fillStyle = '#8b98ae'
        g.font = '12.5px system-ui, sans-serif'
        g.textAlign = 'center'
        g.fillText('Roofline coordinates populate automatically as Myelin benchmarks each pathway on GPU…', pad.l + pw * 0.5, pad.t + ph * 0.58)
      }
      g.restore()
    }
    draw()
    addEventListener('resize', draw)
    return () => removeEventListener('resize', draw)
  }, [status, hoverId])

  const pick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cv = cvRef.current
    if (!cv) return null
    const rect = cv.getBoundingClientRect()
    const x = e.clientX - rect.left
    const y = e.clientY - rect.top
    return ptsRef.current.find((p) => Math.hypot(x - p.x, y - p.y) <= 11) ?? null
  }

  const runtime = runtimeView(status)

  return (
    <div className="my-panel">
      <div className="my-phead">
        <h2>Live {runtime.chip} Log-Log Roofline Model (Memory Wall vs. Tensor Peak)</h2>
        <span>{runtime.chipLabel} · Amber hollow = Baseline → Neon dot = Myelinated GPU Kernel</span>
      </div>
      <div className="my-org-wrap">
        <canvas
          ref={cvRef}
          className="my-roof-canvas"
          style={{ cursor: hover ? 'pointer' : 'default' }}
          onMouseMove={(e) => setHover(pick(e)?.shape ?? null)}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => { const p = pick(e); if (p) onInspect(p.id) }}
        />
        {hover && (
          <div className="my-org-tip">
            <b>{hover.role}</b> <span className={`my-phase ${hover.phase}`}>{hover.phase}</span>
            <span>AI: <b>{(hover.ai ?? 0).toFixed(1)} FLOP/B</b></span>
            <span>Perf: <b>{((hover.base_gflops ?? 0) / 1000).toFixed(2)} → {((hover.active_gflops ?? 0) / 1000).toFixed(2)} TFLOP/s</b></span>
            <span>TGEM SRAM: <b>{hover.base_tgem ?? 0} → {hover.active_tgem ?? 0} B</b></span>
            <span>Occ: <b>{hover.active_occ ?? 0} th/TG</b></span>
          </div>
        )}
      </div>
    </div>
  )
}
