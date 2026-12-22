export type ComputeWindowTimezone = 'utc' | 'local' | (string & {});

export type SchedulerErrorCode =
  | 'InvalidRule'
  | 'InvalidTimezone'
  | 'InvalidTime'
  | 'InvalidDay'
  | 'InvalidMode'
  | 'InvalidDrainLead'
  | 'InvalidDate';

export class ComputeWindowError extends Error {
  readonly code: SchedulerErrorCode;
  constructor(message: string, code: SchedulerErrorCode = 'InvalidRule') {
    super(message);
    this.name = 'ComputeWindowError';
    this.code = code;
  }
}

export class SchedulerError extends ComputeWindowError {
  constructor(code: SchedulerErrorCode, message?: string) {
    super(message ?? `Scheduler error: ${code}`, code);
    this.name = 'SchedulerError';
  }
}

export type NormalizedTimezone =
  | { readonly kind: 'utc' }
  | { readonly kind: 'local' }
  | { readonly kind: 'iana'; readonly zone: string; readonly formatter: Intl.DateTimeFormat };

interface ZonedParts {
  readonly year: number;
  readonly month: number;
  readonly day: number;
  readonly hour: number;
  readonly minute: number;
  readonly second: number;
}

const MAX_FORMATTER_CACHE = 64;
const FORMATTER_CACHE = new Map<string, Intl.DateTimeFormat>();

function getIanaFormatter(zone: string): Intl.DateTimeFormat {
  const cached = FORMATTER_CACHE.get(zone);
  if (cached) return cached;
  const formatter = new Intl.DateTimeFormat('en-US', {
    timeZone: zone,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
  });
  if (FORMATTER_CACHE.size >= MAX_FORMATTER_CACHE) {
    const oldest = FORMATTER_CACHE.keys().next().value;
    if (oldest !== undefined) FORMATTER_CACHE.delete(oldest);
  }
  FORMATTER_CACHE.set(zone, formatter);
  return formatter;
}

export function validateAndNormalizeTimezone(tz: unknown): NormalizedTimezone {
  if (typeof tz !== 'string' || tz.length === 0 || tz.length > 128 || /[\s\x00-\x1f\x7f]/.test(tz)) {
    throw new SchedulerError('InvalidTimezone', `Invalid compute window timezone: ${String(tz)}`);
  }
  const lowered = tz.toLowerCase();
  if (lowered === 'utc' || lowered === 'gmt') return { kind: 'utc' };
  if (lowered === 'local') return { kind: 'local' };
  try {
    const formatter = getIanaFormatter(tz);
    return { kind: 'iana', zone: tz, formatter };
  } catch {
    throw new SchedulerError('InvalidTimezone', `Unknown IANA compute window timezone: ${tz}`);
  }
}

function getZonedParts(ms: number, formatter: Intl.DateTimeFormat): ZonedParts {
  let year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
  for (const part of formatter.formatToParts(new Date(ms))) {
    if (part.type === 'year') year = Number(part.value);
    else if (part.type === 'month') month = Number(part.value);
    else if (part.type === 'day') day = Number(part.value);
    else if (part.type === 'hour') hour = Number(part.value);
    else if (part.type === 'minute') minute = Number(part.value);
    else if (part.type === 'second') second = Number(part.value);
  }
  return { year, month, day, hour: hour === 24 ? 0 : hour, minute, second };
}

function wallClockAsUtcMs(ms: number, formatter: Intl.DateTimeFormat): number {
  const p = getZonedParts(ms, formatter);
  return Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second, 0);
}

function offsetAtMs(utcMs: number, formatter: Intl.DateTimeFormat): number {
  return wallClockAsUtcMs(utcMs, formatter) - utcMs;
}

const DST_PROBE_SPAN_MS = 4 * 3_600_000;

function resolveIanaWallClockMs(
  year: number,
  month: number,
  day: number,
  hour: number,
  minute: number,
  formatter: Intl.DateTimeFormat,
): number {
  const target = Date.UTC(year, month - 1, day, hour, minute, 0, 0);
  const est = target - offsetAtMs(target, formatter);
  const oEarly = offsetAtMs(est - DST_PROBE_SPAN_MS, formatter);
  const oLate = offsetAtMs(est + DST_PROBE_SPAN_MS, formatter);
  const cEarly = target - oEarly;
  const cLate = target - oLate;
  const earlyExact = wallClockAsUtcMs(cEarly, formatter) === target;
  const lateExact = wallClockAsUtcMs(cLate, formatter) === target;
  if (earlyExact && lateExact) {
    // Fall-back DST ambiguity (supports 30m, 45m, 60m, 120m shifts): pick earlier occurrence
    return Math.min(cEarly, cLate);
  }
  if (earlyExact) return cEarly;
  if (lateExact) return cLate;
  // Spring-forward DST gap (nonexistent wall time): resolve forward past the gap (Swift Calendar parity)
  return Math.max(cEarly, cLate);
}

export interface TimeIntervalMs {
  readonly startMs: number;
  readonly endMs: number;
}

export interface ExpandableRule {
  readonly days: ReadonlySet<number>;
  readonly startHour: number;
  readonly startMinute: number;
  readonly endHour: number;
  readonly endMinute: number;
  readonly startTotalMin: number;
  readonly endTotalMin: number;
  readonly timezone: NormalizedTimezone;
}

export function makeDateAt(
  base: Date,
  dayOffset: number,
  hour: number,
  minute: number,
  tz: NormalizedTimezone,
): { dayOfWeek: number; ms: number } {
  if (tz.kind === 'utc') {
    const d = new Date(Date.UTC(base.getUTCFullYear(), base.getUTCMonth(), base.getUTCDate() + dayOffset, hour, minute, 0, 0));
    return { dayOfWeek: d.getUTCDay(), ms: d.getTime() };
  }
  if (tz.kind === 'local') {
    const d = new Date(base.getFullYear(), base.getMonth(), base.getDate() + dayOffset, hour, minute, 0, 0);
    return { dayOfWeek: d.getDay(), ms: d.getTime() };
  }
  const baseParts = getZonedParts(base.getTime(), tz.formatter);
  const civil = new Date(Date.UTC(baseParts.year, baseParts.month - 1, baseParts.day + dayOffset, 0, 0, 0, 0));
  const ms = resolveIanaWallClockMs(
    civil.getUTCFullYear(),
    civil.getUTCMonth() + 1,
    civil.getUTCDate(),
    hour,
    minute,
    tz.formatter,
  );
  return { dayOfWeek: civil.getUTCDay(), ms };
}

export type ComputeWindowMode = 'full' | 'eco' | 'paused';

export const DEFAULT_DRAIN_LEAD_SECONDS = 120;
const MAX_DRAIN_LEAD_SECONDS = 3600;
const TIME_HM_RE = /^([01]\d|2[0-3]):([0-5]\d)$/;

export interface ComputeWindowRule {
  readonly days: readonly number[];
  readonly start: string;
  readonly end: string;
  readonly mode: ComputeWindowMode;
  readonly timezone: ComputeWindowTimezone;
  readonly drainLeadSeconds?: number;
}

export interface ParsedWindowRule extends ExpandableRule {
  readonly mode: ComputeWindowMode;
  readonly drainLeadSeconds: number;
}

function parseHm(value: unknown, field: string): { hour: number; minute: number; totalMin: number } {
  if (typeof value !== 'string') throw new SchedulerError('InvalidTime', `${field} must be a string HH:MM`);
  const match = TIME_HM_RE.exec(value);
  if (!match) throw new SchedulerError('InvalidTime', `${field} must match HH:MM (00:00..23:59)`);
  const hour = Number(match[1]);
  const minute = Number(match[2]);
  return { hour, minute, totalMin: hour * 60 + minute };
}

export function validateAndParseRule(rule: ComputeWindowRule): ParsedWindowRule {
  if (rule === null || typeof rule !== 'object' || Array.isArray(rule)) {
    throw new SchedulerError('InvalidRule', 'ComputeWindowRule must be an object');
  }
  if (!Array.isArray(rule.days) || rule.days.length === 0) {
    throw new SchedulerError('InvalidDay', 'days must be a non-empty array of integers 0..6');
  }
  const days = new Set<number>();
  for (const d of rule.days) {
    if (typeof d !== 'number' || !Number.isInteger(d) || d < 0 || d > 6) {
      throw new SchedulerError('InvalidDay', `Invalid day of week: ${String(d)}`);
    }
    days.add(d);
  }
  const start = parseHm(rule.start, 'start');
  const end = parseHm(rule.end, 'end');
  if (rule.mode !== 'full' && rule.mode !== 'eco' && rule.mode !== 'paused') {
    throw new SchedulerError('InvalidMode', `Invalid compute window mode: ${String(rule.mode)}`);
  }
  const timezone = validateAndNormalizeTimezone(rule.timezone);
  const lead = rule.drainLeadSeconds ?? DEFAULT_DRAIN_LEAD_SECONDS;
  if (typeof lead !== 'number' || !Number.isSafeInteger(lead) || lead < 0 || lead > MAX_DRAIN_LEAD_SECONDS) {
    throw new SchedulerError('InvalidDrainLead', `drainLeadSeconds must be an integer in 0..${MAX_DRAIN_LEAD_SECONDS}`);
  }
  return {
    days, startHour: start.hour, startMinute: start.minute, endHour: end.hour, endMinute: end.minute,
    startTotalMin: start.totalMin, endTotalMin: end.totalMin, mode: rule.mode, timezone, drainLeadSeconds: lead,
  };
}

export function expandRuleIntervals(rule: ExpandableRule, anchor: Date): TimeIntervalMs[] {
  const intervals: TimeIntervalMs[] = [];
  for (let dayOffset = -1; dayOffset <= 9; dayOffset++) {
    const startInfo = makeDateAt(anchor, dayOffset, rule.startHour, rule.startMinute, rule.timezone);
    if (!rule.days.has(startInfo.dayOfWeek)) continue;
    const endDayOffset = rule.endTotalMin <= rule.startTotalMin ? dayOffset + 1 : dayOffset;
    const endInfo = makeDateAt(anchor, endDayOffset, rule.endHour, rule.endMinute, rule.timezone);
    if (endInfo.ms > startInfo.ms) {
      intervals.push({ startMs: startInfo.ms, endMs: endInfo.ms });
    }
  }
  return intervals;
}
