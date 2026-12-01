// Live 60fps Neural Synapse & Silicon Flow visualizer driven strictly by real Myelin GPU telemetry and SSE events.
import { useEffect, useRef, useState } from 'react'
import type { MyelinEvent, MyelinShape, MyelinStatus } from '../myelinApi'

type NodePos = { id: number; x: number; y: number; r: number; shape: MyelinShape }
type PulseFx = { shapeId: number; donorId: number; kind: MyelinEvent['kind']; label: string; t0: number; dur: number }

const ROLE_ORDER = ['gdn_qkv', 'gdn_zba', 'gdn_out', 'attn_q', 'attn_kv', 'attn_out', 'mlp_gate_up', 'mlp_down', 'lm_head', 'linear']

function roleRank(role: string): number {
  const i = ROLE_ORDER.indexOf(role)
  return i >= 0 ? i : 99
}

function layoutNodes(shapes: MyelinShape[], w: number, h: number): NodePos[] {
  const dec = shapes.filter((s) => s.phase === 'decode').sort((a, b) => roleRank(a.role) - roleRank(b.role) || a.id - b.id)
  const pre = shapes.filter((s) => s.phase === 'prefill').sort((a, b) => roleRank(a.role) - roleRank(b.role) || a.id - b.id)
  const out: NodePos[] = []
  const padX = 56
  const spanX = Math.max(120, w - padX * 2)
  const place = (list: MyelinShape[], baseY: number, arch: number) => {
    list.forEach((sh, i) => {
      const u = list.length === 1 ? 0.5 : i / (list.length - 1)
      const x = padX + u * spanX
      const y = baseY + Math.sin(u * Math.PI) * arch
      const r = Math.max(13, Math.min(25, 11.5 + Math.log2(1 + Math.max(0.5, sh.weight_mb)) * 2.1))
      out.push({ id: sh.id, x, y, r, shape: sh })
    })
  }
  if (dec.length && pre.length) {
    place(dec, h * 0.34, -14)
    place(pre, h * 0.72, 14)
  } else if (dec.length) {
    place(dec, h * 0.52, -16)
  } else if (pre.length) {
    place(pre, h * 0.52, 16)
  }
  return out
}

export default function MyelinCanvas({ status, events, onInspect }: { status: MyelinStatus | null; events: MyelinEvent[]; onInspect: (id: number) => void }) {
  const cvRef = useRef<HTMLCanvasElement>(null)
  const nodesRef = useRef<NodePos[]>([])
  const fxRef = useRef<PulseFx[]>([])
  const seenSeqRef = useRef(0)
  const statusRef = useRef<MyelinStatus | null>(status)
  const hoverRef = useRef<number | null>(null)
  const [hovered, setHovered] = useState<MyelinShape | null>(null)

  statusRef.current = status

  useEffect(() => {
    const now = performance.now()
    for (const ev of events) {
      if (ev.seq <= seenSeqRef.current) continue
      seenSeqRef.current = ev.seq
      if (ev.kind === 'promoted' || ev.kind === 'cached' || ev.kind === 'forage' || ev.kind === 'transfer' || ev.kind === 'breed') {
        const gain = ev.gain_pct > 0 ? `+${ev.gain_pct.toFixed(1)}%` : ev.kind.toUpperCase()
        fxRef.current.push({ shapeId: ev.shape_id, donorId: ev.donor_id ?? 0, kind: ev.kind, label: gain, t0: now, dur: ev.kind === 'transfer' ? 2200 : 1900 })
      }
    }
    if (fxRef.current.length > 32) fxRef.current = fxRef.current.slice(-32)
  }, [events])

  useEffect(() => {
    let raf = 0
    const renderFrame = (now: number) => {
      const cv = cvRef.current
      if (cv) drawOrganism(cv, statusRef.current, nodesRef, fxRef, hoverRef.current, now)
      raf = requestAnimationFrame(renderFrame)
    }
    raf = requestAnimationFrame(renderFrame)
    return () => cancelAnimationFrame(raf)
  }, [])

  const pickNode = (clientX: number, clientY: number): NodePos | null => {
    const cv = cvRef.current
    if (!cv) return null
    const rect = cv.getBoundingClientRect()
    const x = clientX - rect.left
    const y = clientY - rect.top
    for (const n of nodesRef.current) {
      if (Math.hypot(x - n.x, y - n.y) <= n.r + 10) return n
    }
    return null
  }

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const hit = pickNode(e.clientX, e.clientY)
    hoverRef.current = hit ? hit.id : null
    setHovered(hit ? hit.shape : null)
  }

  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const hit = pickNode(e.clientX, e.clientY)
    if (hit) onInspect(hit.id)
  }

  const chipGbs = status?.chip_gbs ?? 614
  const live = status?.live

  return (
    <div className="my-panel my-org-panel">
      <div className="my-phead">
        <h2>Live Neural Synapse &amp; Silicon Flow Map</h2>
        <span>
          {live && live.shape_id > 0
            ? `Active scanner: ${live.origin.toUpperCase()} · ${live.dna}`
            : `${status?.shapes?.length ?? 0} live GPU weight pathways · click any node to inspect lineage & Metal 4`}
        </span>
      </div>
      <div className="my-org-wrap">
        <canvas
          ref={cvRef}
          className="my-org-canvas"
          style={{ cursor: hovered ? 'pointer' : 'default' }}
          onMouseMove={onMove}
          onMouseLeave={() => { hoverRef.current = null; setHovered(null) }}
          onClick={onClick}
        />
        {hovered && (
          <div className="my-org-tip">
            <b>{hovered.role}</b> <span className={`my-phase ${hovered.phase}`}>{hovered.phase}</span>
            <span>{hovered.n}×{hovered.k} ({hovered.weight_mb.toFixed(1)} MB)</span>
            <span>DNA: <b>{hovered.active_dna}</b></span>
            <span>BW: <b>{hovered.achieved_gbs > 0 ? `${Math.round(hovered.achieved_gbs)}/${Math.round(chipGbs)} GB/s` : 'warming'}</b></span>
            <span>G{hovered.gen ?? 1} · {hovered.explored ?? hovered.tested}/{hovered.space ?? '?'} DNA</span>
            <span style={{ color: 'var(--my-accent)' }}>{hovered.gain_pct > 0 ? `+${hovered.gain_pct.toFixed(1)}%` : hovered.state.toUpperCase()} · click to inspect</span>
          </div>
        )}
      </div>
    </div>
  )
}

function drawOrganism(
  cv: HTMLCanvasElement,
  status: MyelinStatus | null,
  nodesRef: React.MutableRefObject<NodePos[]>,
  fxRef: React.MutableRefObject<PulseFx[]>,
  hoverId: number | null,
  now: number,
) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const w = cv.clientWidth || 960
  const h = cv.clientHeight || 246
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr)
    cv.height = Math.round(h * dpr)
  }
  const g = cv.getContext('2d')
  if (!g) return
  g.save()
  g.scale(dpr, dpr)
  g.clearRect(0, 0, w, h)

  // Subtle neural circuit grid backdrop.
  g.strokeStyle = 'rgba(43, 56, 77, 0.22)'
  g.lineWidth = 1
  for (let gx = 40; gx < w; gx += 48) { g.beginPath(); g.moveTo(gx, 0); g.lineTo(gx, h); g.stroke() }
  for (let gy = 36; gy < h; gy += 48) { g.beginPath(); g.moveTo(0, gy); g.lineTo(w, gy); g.stroke() }

  const shapes = status?.shapes ?? []
  if (!shapes.length) {
    nodesRef.current = []
    g.fillStyle = '#8b98ae'
    g.font = '13px system-ui, sans-serif'
    g.textAlign = 'center'
    g.fillText('Send a chat or click "Fuel Evolution" to light up the live GPU neural pathway graph…', w * 0.5, h * 0.5)
    g.restore()
    return
  }

  const nodes = layoutNodes(shapes, w, h)
  nodesRef.current = nodes
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const isBaseline = status?.mode === 'baseline'
  const decSpeed = Math.min(2.6, Math.max(0.35, (status?.summary?.latest_decode_tps ?? 25) / 55))
  const preSpeed = Math.min(2.8, Math.max(0.4, (status?.summary?.latest_prefill_tps ?? 400) / 900))

  // Draw Decode & Prefill neural spines and live signal photons.
  for (const phase of ['decode', 'prefill'] as const) {
    const lane = nodes.filter((n) => n.shape.phase === phase)
    if (!lane.length) continue
    const col = isBaseline ? '#ffbe46' : phase === 'decode' ? '#2ef2a2' : '#38d6ff'
    const rgb = isBaseline ? '255,190,70' : phase === 'decode' ? '46,242,162' : '56,214,255'
    g.font = '700 10px ui-monospace, monospace'
    g.fillStyle = `rgba(${rgb}, 0.65)`
    g.textAlign = 'left'
    g.fillText(phase === 'decode' ? 'DECODE SPINE · TOKEN FLOW' : 'PREFILL SPINE · PROMPT CHUNKS', 14, lane[0].y - 36)
    for (let i = 0; i + 1 < lane.length; i++) {
      const a = lane[i], b = lane[i + 1]
      g.strokeStyle = `rgba(${rgb}, 0.22)`
      g.lineWidth = 2
      g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke()
      const spd = phase === 'decode' ? decSpeed : preSpeed
      const u = ((now * 0.00045 * spd) + i * 0.29) % 1
      const px = a.x + (b.x - a.x) * u
      const py = a.y + (b.y - a.y) * u
      g.fillStyle = col
      g.shadowColor = col; g.shadowBlur = 10
      g.beginPath(); g.arc(px, py, 2.6, 0, Math.PI * 2); g.fill()
      g.shadowBlur = 0
    }
  }

  // Draw active cross-layer transfer arcs, breed pulses, and hot-swap shockwaves.
  fxRef.current = fxRef.current.filter((fx) => now - fx.t0 < fx.dur)
  for (const fx of fxRef.current) {
    const p = (now - fx.t0) / fx.dur
    const alpha = Math.max(0, 1 - p)
    const dst = byId.get(fx.shapeId)
    if (!dst) continue
    if (fx.kind === 'transfer' && fx.donorId > 0) {
      const src = byId.get(fx.donorId)
      if (src) {
        const cx = (src.x + dst.x) * 0.5
        const cy = Math.min(src.y, dst.y) - 48
        g.save()
        g.strokeStyle = `rgba(56, 214, 255, ${alpha * 0.9})`
        g.lineWidth = 2.4
        g.shadowColor = '#38d6ff'; g.shadowBlur = 14
        g.beginPath(); g.moveTo(src.x, src.y); g.quadraticCurveTo(cx, cy, dst.x, dst.y); g.stroke()
        const t = Math.min(1, p * 1.45)
        const ox = (1 - t) * (1 - t) * src.x + 2 * (1 - t) * t * cx + t * t * dst.x
        const oy = (1 - t) * (1 - t) * src.y + 2 * (1 - t) * t * cy + t * t * dst.y
        g.fillStyle = '#fff'
        g.beginPath(); g.arc(ox, oy, 4, 0, Math.PI * 2); g.fill()
        g.restore()
      }
    }
    const ringCol = fx.kind === 'breed' || fx.kind === 'forage' ? `rgba(182, 125, 255, ${alpha})` : fx.kind === 'transfer' ? `rgba(56, 214, 255, ${alpha})` : `rgba(46, 242, 162, ${alpha})`
    g.strokeStyle = ringCol
    g.lineWidth = 2.4 * alpha
    g.beginPath(); g.arc(dst.x, dst.y, dst.r + 6 + p * 34, 0, Math.PI * 2); g.stroke()
    g.font = '700 10.5px ui-monospace, monospace'
    g.fillStyle = ringCol
    g.textAlign = 'center'
    g.fillText(fx.label, dst.x, dst.y - dst.r - 12 - p * 18)
  }

  // Draw each GPU weight pathway node with live myelin sheath, roofline arc, and active orbital scanner.
  const liveId = status?.live?.shape_id ?? 0
  for (const n of nodes) {
    const sh = n.shape
    const evolved = sh.promotions > 0
    const proven = sh.state === 'proven'
    const scanning = liveId === sh.id || sh.state === 'compiling' || sh.state === 'benchmarking' || sh.state === 'foraging'
    const isHover = hoverId === sh.id
    const rgb = isBaseline ? '255,190,70' : proven ? '255,214,102' : sh.phase === 'decode' ? '46,242,162' : '56,214,255'
    const mainCol = isBaseline ? '#ffbe46' : proven ? '#ffd666' : sh.phase === 'decode' ? '#2ef2a2' : '#38d6ff'
    const breath = 1 + Math.sin(now * 0.003 + n.id * 1.1) * (evolved ? 0.06 : 0.025)
    const rad = n.r * breath

    // Bioluminescent halo for evolved pathways.
    if (evolved || isHover) {
      const grad = g.createRadialGradient(n.x, n.y, rad * 0.3, n.x, n.y, rad * 1.9)
      grad.addColorStop(0, `rgba(${rgb}, ${isHover ? 0.42 : 0.24})`)
      grad.addColorStop(1, `rgba(${rgb}, 0)`)
      g.fillStyle = grad
      g.beginPath(); g.arc(n.x, n.y, rad * 1.9, 0, Math.PI * 2); g.fill()
    }

    // Core body.
    g.fillStyle = evolved ? '#111d29' : '#0f151f'
    g.strokeStyle = isHover ? '#ffffff' : evolved ? mainCol : '#2b384d'
    g.lineWidth = isHover ? 2.4 : evolved ? 2 : 1.2
    g.beginPath(); g.arc(n.x, n.y, rad, 0, Math.PI * 2); g.fill(); g.stroke()

    // Silicon roofline bandwidth arc (outer myelin sheath progress).
    const bwFrac = Math.max(0, Math.min(1, (sh.bw_pct || 0) / 100))
    if (bwFrac > 0.01) {
      g.strokeStyle = mainCol
      g.lineWidth = 3.2
      g.beginPath()
      g.arc(n.x, n.y, rad + 4.5, -Math.PI / 2, -Math.PI / 2 + bwFrac * Math.PI * 2)
      g.stroke()
    }

    // Rotating orbital scanner ring on whichever pathway is actively compiling/benchmarking/foraging right now.
    if (scanning) {
      const ang = now * 0.0035
      g.save()
      g.strokeStyle = sh.state === 'foraging' ? '#b67dff' : '#38d6ff'
      g.lineWidth = 2
      g.setLineDash([6, 5])
      g.beginPath(); g.arc(n.x, n.y, rad + 10, ang, ang + Math.PI * 2); g.stroke()
      g.restore()
      if (liveId === sh.id && status?.live?.dna) {
        g.font = '700 9.5px ui-monospace, monospace'
        g.fillStyle = sh.state === 'foraging' ? '#d5b4ff' : '#7fe4ff'
        g.textAlign = 'center'
        g.fillText(`${status.live.origin.toUpperCase()} · ${status.live.dna}`, n.x, n.y - rad - 16)
      }
    }

    // Center gain / generation badge inside node.
    g.textAlign = 'center'
    g.fillStyle = evolved ? '#eef3fa' : '#8b98ae'
    g.font = '700 10px ui-monospace, monospace'
    g.fillText(sh.gain_pct >= 0.5 ? `+${sh.gain_pct.toFixed(0)}%` : `G${sh.gen ?? 1}`, n.x, n.y + 3.5)

    // Pathway role label beneath node.
    g.fillStyle = isHover ? '#ffffff' : '#c6d2e4'
    g.font = '650 10.5px ui-monospace, monospace'
    g.fillText(sh.role, n.x, n.y + rad + 18)
    g.fillStyle = '#6c7c96'
    g.font = '9.5px ui-monospace, monospace'
    g.fillText(`G${sh.gen ?? 1} · ${sh.explored ?? sh.tested}/${sh.space ?? '?'}`, n.x, n.y + rad + 30)
  }

  g.restore()
}
