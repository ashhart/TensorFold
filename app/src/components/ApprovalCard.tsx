import clsx from 'clsx'
import { Icon } from '../lib/icons'
import { useFlowText } from '../lib/preferences/useFlowText'

const HIDDEN_CONTROL_RE = /[\u0000-\u0008\u000B-\u001F\u007F-\u009F\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]/g

// Display controls/bidi as code-point escapes and collapse blank-line padding; keep the command unchanged.
export function formatApprovalSubjectForDisplay(value: string): string {
  const escaped = value.replace(
    HIDDEN_CONTROL_RE,
    (ch) => `[U+${ch.charCodeAt(0).toString(16).toUpperCase().padStart(4, '0')}]`,
  )
  return escaped.replace(/\n{3,}/g, (run) => `\n[+${run.length - 1} blank lines]\n`)
}

// Keep command text and arguments in their original form; only interface copy is translated.
export function ApprovalCard({ title, subject, mono, reason, canAllowScoped, onDeny, onAllowScoped, onAllow }: {
  title?: string; subject: string; mono: boolean; reason?: string; canAllowScoped: boolean
  onDeny: () => void; onAllowScoped: () => void; onAllow: () => void
}) {
  const { t, authored, known } = useFlowText()
  const displaySubject = subject ? formatApprovalSubjectForDisplay(subject) : ''
  const action = (title || '').trim()
  const question = !action ? t('approval.generic') : /^run$/i.test(action) ? t('approval.command') : t('approval.named', { action: action.charAt(0).toLowerCase() + action.slice(1) })
  return <div className="mb-2 overflow-hidden rounded-2xl border border-line-strong bg-card shadow-card fade-in">
    <div className="flex items-center gap-2 px-3 py-2">
      <Icon name="shield" size={14} className="shrink-0 text-ink-3" />
      <span className="min-w-0 flex-1 truncate text-[13px] text-ink">{question}</span>
      <button onClick={onDeny} className="rounded-lg px-2.5 py-1 text-[13px] text-ink-2 transition-colors hover:bg-ink-5 hover:text-ink">{t('approval.deny')}</button>
      {canAllowScoped && <button onClick={onAllowScoped} title={t('approval.scopeHelp')} className="rounded-lg px-2.5 py-1 text-[13px] text-ink-2 transition-colors hover:bg-ink-5 hover:text-ink">{t('approval.scoped')}</button>}
      <button onClick={onAllow} className="rounded-lg bg-accent px-3 py-1 text-[13px] font-medium text-accent-ink transition-colors hover:bg-accent-strong">{t('approval.allow')}</button>
    </div>
    {displaySubject && <div className="border-t border-line bg-card-2/60 px-3 py-2">
      <div dir={mono ? 'ltr' : 'auto'} className={clsx('scroll-thin max-h-56 overflow-auto whitespace-pre-wrap break-words text-[12px] leading-[1.55] text-ink-2', mono && 'font-mono')}>{displaySubject}</div>
    </div>}
    {reason && <div className="scroll-thin max-h-32 overflow-auto whitespace-pre-wrap break-words border-t border-line px-3 py-1.5 text-[12px] text-ink-3">{!known(reason) && <span>{t('common.diagnostic')}: </span>}{authored(reason)}</div>}
  </div>
}
