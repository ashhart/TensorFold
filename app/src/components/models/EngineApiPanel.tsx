import { OriginalDiagnostic } from '../OriginalDiagnostic'
import { useAuthoredText } from '../../lib/preferences/useAuthoredText'
import { useEffect, useState } from 'react'
import { api } from '../../lib/ipc'
import { useStore } from '../../lib/store'
import { useEngine } from '../../lib/engine'
import { useLearning } from '../../lib/learning'
import { engineBaseUrl, engineCurl } from '../../lib/engine-workspace'
import { Button } from '../ui'
import { changeDesktopMode } from '../../lib/desktop-mode'
import { AgentConnectCard } from '../onboarding/AgentConnectCard'

export function EngineApiPanel({ onModels, minimal = false }: { onModels: () => void; minimal?: boolean }) {
  const tx = useAuthoredText()
  const { snapshot } = useEngine()
  const { snapshot: learning } = useLearning()
  const privateLearner = !!learning?.enabled || !!learning?.active
  const endpoint = privateLearner ? null : engineBaseUrl(snapshot?.status)
  const [copied, setCopied] = useState<'url' | 'key' | 'request' | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const openLearning = async () => {
    setBusy(true); setError('')
    try {
      if (minimal) await changeDesktopMode('full')
      useStore.getState().setView({ name: 'models', tab: 'Learning' })
    } catch (e) { setError(String((e as Error)?.message ?? e)) }
    finally { setBusy(false) }
  }
  useEffect(() => { setCopied(null); setError('') }, [endpoint, snapshot?.status.model])
  const copy = async (kind: 'url' | 'key' | 'request') => {
    setBusy(true); setError(''); setCopied(null)
    try {
      let text = endpoint
      if (kind === 'request' || kind === 'key') {
        // Connection credentials exist only in this explicit clipboard action.
        const connection = await api.engineConnection()
        if (!connection) throw new Error(tx("No live connection"))
        text = kind === 'key' ? connection.apiKey : engineCurl(connection)
      }
      if (!text || !(await api.writeClipboard(text)).ok) throw new Error(tx("Clipboard unavailable"))
      setCopied(kind)
    } catch {
      // The key and the request both come from the live connection; only a URL copy failure is about the URL.
      setError(kind !== 'url' ? tx("A live desktop connection is required; load a model and try copying again.") : tx("The URL could not be copied; try again after loading a model."))
    } finally { setBusy(false) }
  }
  const copyAgentText = async (value: string): Promise<boolean> => {
    try {
      return typeof api.writeClipboard === 'function' ? Boolean((await api.writeClipboard(value))?.ok) : false
    } catch {
      return false
    }
  }

  return (
    <section data-testid="local-api-panel" className="mt-6">
      <h2 className="text-[16px] font-medium text-ink">{tx("Use your model in other tools")}</h2>
      <p className="mt-1 max-w-2xl text-[13px] leading-relaxed text-ink-2">{tx("The same loaded model serves TensorFold and OpenAI-compatible clients on this Mac.")}</p>
      {privateLearner ? (
        <div role="status" className="mt-4 rounded-xl border border-line bg-card p-5"><p className="text-[14px] font-medium text-ink">{tx("API sharing pauses while Living Weights is on")}</p><p className="mt-1 text-[13px] leading-relaxed text-ink-2">{tx("Keeping the learning connection private lets TensorFold protect lessons and checkpoint saves; turn learning off in the Learning tab to share this model’s chat API.")}</p><Button className="mt-4" size="sm" disabled={busy} onClick={() => void openLearning()}>{minimal ? tx("Open learning in Full") : tx("Open learning controls")}</Button></div>
      ) : !endpoint ? (
        <div className="mt-4 rounded-xl border border-line bg-card p-5"><p className="text-[14px] font-medium text-ink">{tx("Load a model to start the API")}</p><p className="mt-1 text-[13px] text-ink-2">{tx("The endpoint and its connection key become available when the engine is ready.")}</p><Button className="mt-4" size="sm" icon="cpu" onClick={onModels}>{tx("Choose a model")}</Button></div>
      ) : (
        <div className="mt-4 overflow-hidden rounded-xl border border-line bg-card">
          <div className="flex flex-wrap items-center justify-between gap-3 p-4"><div className="min-w-0"><p className="text-[12px] text-ink-2">{tx("Base URL")}</p><code data-testid="local-api-url" className="mt-1 block break-all text-[14px] text-ink">{endpoint}</code></div><Button size="sm" icon={copied === 'url' ? 'check' : 'copy'} disabled={busy} onClick={() => void copy('url')}>{copied === 'url' ? tx("Copied") : tx("Copy URL")}</Button></div>
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line p-4"><div className="min-w-0 flex-1 basis-48"><h3 className="text-[14px] font-medium text-ink">{tx("API key")}</h3><p className="mt-1 text-[13px] text-ink-2">{tx("TensorFold creates a key for this server session; paste it into your client’s API key field.")}</p></div><Button size="sm" icon={copied === 'key' ? 'check' : 'copy'} disabled={busy} onClick={() => void copy('key')}>{copied === 'key' ? tx("Key copied") : tx("Copy API key")}</Button></div>
          <div className="border-t border-line px-4 py-4"><h3 className="text-[14px] font-medium text-ink">{tx("Try a streaming request")}</h3><p className="mt-1 text-[13px] text-ink-2">{tx("Copy a ready-to-run curl command with this model and its current connection key.")}</p><Button className="mt-3" size="sm" icon={copied === 'request' ? 'check' : 'terminal'} disabled={busy} onClick={() => void copy('request')}>{copied === 'request' ? tx("Request copied") : tx("Copy authenticated request")}</Button></div>
          <dl className="grid gap-3 border-t border-line bg-card-2 px-4 py-4 text-[13px]"><div><dt className="font-medium text-ink">{tx("Model ID")}</dt><dd className="mt-1 break-all font-mono text-ink-2">{snapshot?.status.model}</dd></div><div><dt className="font-medium text-ink">{tx("Connection lifetime")}</dt><dd className="mt-1 text-ink-2">{tx("The port and key change when the engine restarts; copy fresh details after reloading a model.")}</dd></div><div><dt className="font-medium text-ink">{tx("Access")}</dt><dd className="mt-1 text-ink-2">{tx("Loopback only, with a key required for requests.")}</dd></div></dl>
        </div>
      )}
      {!privateLearner && (
        <div className="mt-4">
          <AgentConnectCard
            baseUrl={endpoint}
            model={endpoint ? snapshot?.status.model ?? null : null}
            serverReady={Boolean(endpoint)}
            busy={busy}
            onCopyCommand={copyAgentText}
          />
        </div>
      )}
      {error && <p role="alert" className="mt-3 text-[13px] text-danger">{<OriginalDiagnostic>{error}</OriginalDiagnostic>}</p>}
      <div role="status" className="sr-only">{copied === 'request' ? tx("Authenticated request copied to clipboard.") : copied === 'key' ? tx("API key copied to clipboard.") : copied === 'url' ? tx("Base URL copied to clipboard.") : ''}</div>
    </section>
  )
}
