import { useEffect, useRef, useState } from 'react'
import { HF_FALLBACK_DEVICE_MODES } from '../../../shared/hf-fallback'
import { useEngine } from '../../lib/engine'
import { api } from '../../lib/ipc'
import { useAuthoredText } from '../../lib/preferences/useAuthoredText'
import type { EngineHfFallbackSnapshot } from '../../lib/types'
import { Toggle } from '../ui'
import { Section } from './shared'

const snapshotSignature = (snap: EngineHfFallbackSnapshot | null): string =>
  snap ? `${snap.supported}:${snap.hfFallbackEnabled}:${snap.active}` : ''

// Opt-in Day-0 Hugging Face Transformers fallback toggle; native models never downgrade.
export function HfFallbackSection() {
  const tx = useAuthoredText()
  const { snapshot: engine } = useEngine()
  const liveStatus = engine?.status.hfFallback ?? null
  const liveSig = snapshotSignature(liveStatus)
  const lastLiveSigRef = useRef(liveSig)
  const liveRevRef = useRef(liveStatus ? 1 : 0)
  if (liveSig !== lastLiveSigRef.current) {
    lastLiveSigRef.current = liveSig
    liveRevRef.current += 1
  }
  const liveRev = liveRevRef.current
  const [fetched, setFetched] = useState<{ snapshot: EngineHfFallbackSnapshot; liveRev: number } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const mountedRef = useRef(true)
  const requestSeqRef = useRef(0)

  useEffect(() => {
    mountedRef.current = true
    const seq = ++requestSeqRef.current
    const startedLiveRev = liveRevRef.current
    api.engineHfFallback().then((next) => {
      if (mountedRef.current && requestSeqRef.current === seq && liveRevRef.current === startedLiveRev) {
        setFetched({ snapshot: next, liveRev: startedLiveRev })
      }
    }).catch((e) => {
      if (mountedRef.current && requestSeqRef.current === seq && liveRevRef.current === startedLiveRev) {
        setError(String((e as Error)?.message ?? e))
      }
    })
    return () => { mountedRef.current = false }
  }, [])

  useEffect(() => {
    if (liveStatus) setFetched(null)
  }, [liveRev])

  const update = async (enabled: boolean) => {
    const seq = ++requestSeqRef.current
    const startedLiveRev = liveRevRef.current
    setError('')
    setBusy(true)
    try {
      const next = await api.engineSetHfFallback(enabled)
      if (mountedRef.current && requestSeqRef.current === seq && liveRevRef.current === startedLiveRev) {
        setFetched({ snapshot: next, liveRev: startedLiveRev })
      }
    } catch (e) {
      if (mountedRef.current) setError(String((e as Error)?.message ?? e))
      // Reconcile against authoritative engine state in case mutation committed before an audit rejection.
      const reconcileLiveRev = liveRevRef.current
      try {
        const reconciled = await api.engineHfFallback()
        if (mountedRef.current && requestSeqRef.current === seq && liveRevRef.current === reconcileLiveRev) {
          setFetched({ snapshot: reconciled, liveRev: reconcileLiveRev })
        }
      } catch {
        if (mountedRef.current && requestSeqRef.current === seq && liveRevRef.current > 0) {
          setFetched(null)
        }
      }
    } finally {
      if (mountedRef.current) setBusy(false)
    }
  }

  // Monotonic liveRev ensures newer live engine pushes always supersede older fetched snapshots.
  const effective = liveStatus && (!fetched || fetched.liveRev < liveRev)
    ? liveStatus
    : fetched?.snapshot ?? liveStatus
  const supported = effective?.supported ?? false
  const enabled = effective?.hfFallbackEnabled ?? false
  const live = effective?.active === true
  const statusLine = enabled
    ? live
      ? tx('In force in the loaded engine (--hf-fallback).')
      : tx('Enabled · Passes --hf-fallback at the next engine launch.')
    : tx('Off by default · Only native TensorFold models run.')

  return (
    <Section
      title={tx('Day-0 Hugging Face fallback')}
      desc={tx('Runs unsupported Day-0 Hugging Face architectures through local Python transformers when native TensorFold has no kernel for the model type. Native TensorFold models always stay on the native engine and are never downgraded.')}
    >
      {!supported && (
        <p className="mb-3 rounded-lg border border-line bg-card px-3 py-2.5 text-[13px] text-ink-3">
          {tx("This build's TensorFold engine does not offer Day-0 Hugging Face fallback yet.")}
        </p>
      )}
      <div className="rounded-xl border border-line bg-card shadow-card">
        <div className="flex items-start justify-between gap-4 px-3.5 py-3">
          <div className="min-w-0">
            <div className="text-[13px] font-medium text-ink">{tx('Enable Day-0 Hugging Face Transformers fallback')}</div>
            <div className="mt-0.5 text-[12px] leading-snug text-ink-3">{statusLine}</div>
          </div>
          <Toggle
            label={tx('Enable Day-0 Hugging Face Transformers fallback')}
            checked={enabled}
            disabled={busy || (!supported && !enabled)}
            onChange={(next) => void update(next)}
          />
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-3.5 py-2.5">
          <span className="text-[12px] text-ink-3">{tx('Device mode')}</span>
          <span className="font-mono text-[12px] text-ink-2">
            {tx('Auto-detected by the local transformers runtime ({value0}).', { value0: HF_FALLBACK_DEVICE_MODES.join(' · ') })}
          </span>
        </div>
      </div>
      {error && <p className="mt-2 text-[13px] text-red-500">{error}</p>}
    </Section>
  )
}
