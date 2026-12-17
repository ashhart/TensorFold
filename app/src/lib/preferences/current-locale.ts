import { normalizeLanguage, type LanguageId } from '../../../shared/languages'
let read: () => unknown = () => 'en'
/** Registered by renderer preferences; pure formatters do not import React or the store. */
export function configureUiLanguageReader(reader: () => unknown): () => void {
  const previous = read; read = reader
  return () => { if (read === reader) read = previous }
}
export function currentUiLanguage(): LanguageId {
  try { return normalizeLanguage(read()) } catch { return 'en' }
}
export function localDateText(value: number | Date, options?: Intl.DateTimeFormatOptions): string {
  const date = value instanceof Date ? value : new Date(value), locale = currentUiLanguage()
  if (!Number.isFinite(date.getTime())) return ''
  if (locale === 'la') {
    const pad = (n: number) => String(n).padStart(2, '0'), day = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
    // Intl has no Latin rules; a request for an hour or minute gets a 24-hour time, not only the date.
    const o = options ?? {}, time = o.timeStyle || o.hour || o.minute ? `${pad(date.getHours())}:${pad(date.getMinutes())}` : ''
    const dated = !time || !!(o.dateStyle || o.year || o.month || o.day || o.weekday)
    return time ? (dated ? `${day} ${time}` : time) : day
  }
  return new Intl.DateTimeFormat(locale, options ?? { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

/** English keeps the device's region; selected languages use their own Intl rules. */
export function currentIntlLocale(): string | undefined { const locale = currentUiLanguage(); return locale === 'en' ? undefined : locale }
