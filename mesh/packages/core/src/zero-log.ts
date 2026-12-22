export type LogLevel = 'debug' | 'info' | 'warn' | 'error';

export type ForbiddenKeyPolicy = 'redact' | 'drop' | 'throw';

export interface ZeroLogOptions {
  readonly service?: string;
  readonly minLevel?: LogLevel;
  readonly onForbiddenKey?: ForbiddenKeyPolicy;
  readonly maxStringLength?: number;
  readonly sink?: (line: string) => void;
}

export class ZeroLogViolationError extends Error {
  readonly key: string;
  constructor(key: string) {
    super(`Forbidden sensitive log key rejected: ${key}`);
    this.name = 'ZeroLogViolationError';
    this.key = key;
  }
}

const LEVEL_RANK: Record<LogLevel, number> = { debug: 10, info: 20, warn: 30, error: 40 };

export const FORBIDDEN_LOG_KEYS: ReadonlySet<string> = new Set<string>([
  'prompt', 'prompts', 'messages', 'message', 'content', 'contents', 'text', 'input', 'inputs',
  'completion', 'completions', 'choices', 'delta', 'reasoning', 'reasoningcontent', 'system',
  'systemprompt', 'authorization', 'apikey', 'cookie', 'setcookie', 'token', 'accesstoken',
  'refreshtoken', 'secret', 'password', 'passphrase', 'privatekey', 'signingkey', 'xapikey',
  'voucher', 'blindvoucher', 'xtensorfoldvoucher', 'hashcash', 'xpow', 'xtensorfoldpow',
  'ip', 'clientip', 'peerip', 'clientaddress', 'peeraddress', 'remoteaddress', 'remoteaddr',
  'xforwardedfor', 'xrealip', 'hostname', 'host', 'serial', 'serialnumber', 'hardwareuuid',
  'machineid', 'macaddress', 'email', 'useragent', 'body', 'rawbody', 'requestbody',
  'responsebody', 'errorbody', 'stack',
  'walletaddress', 'wallet', 'distinctid', 'sellerid', 'mnemonic', 'seedphrase', 'payoutaddress',
  'workerpayoutaddress', 'payoutrecipient', 'reply', 'replies', 'rawtokens', 'activationtensor',
  'upstreamerrorbody', 'workerip', 'ipaddress', 'udid', 'username', 'bearertoken',
  'remoteip', 'srcip', 'dstip', 'cfconnectingip', 'forwarded', 'deviceid', 'productuuid',
  'activations', 'tensors', 'logits', 'response',
]);

const ERROR_TEXT_KEYS = new Set<string>(['error', 'err', 'errormessage', 'detail', 'details', 'upstreamerror']);

const SAFE_ENV_EXACT = new Set<string>([
  'PATH', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TZ', 'TMPDIR', 'TERM', 'NO_COLOR', 'COLORTERM',
  'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',
  'VK_ICD_FILENAMES', 'VK_DRIVER_FILES', 'METAL_DEVICE_WRAPPER_TYPE', 'MTL_SHADER_VALIDATION',
  'GGML_METAL_PATH_RESOURCES', 'DYLD_LIBRARY_PATH', 'LD_LIBRARY_PATH',
]);

const SECRET_ENV_RE = /(?:^TF_VAR_|_KEY|API_?KEY|PRIVATE_?KEY|SIGNING_?KEY|KEY_?FILE|SECRET|PASSWORD|PASSWD|PASSPHRASE|(?:^|_)PASS(?:$|_)|RPC|TOKEN|CREDENTIAL|COOKIE|AUTH|HMAC|VOUCHER|SEED|MNEMONIC|JWT|BEARER|WALLET|PRIVATE|CERT|PEM)/i;
const HEADER_NAME_RE = /^[!#$%&'*+\-.^_`|~0-9a-zA-Z]+$/;
const BLOCKED_PROTO_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const IPV6_BODY =
  '(?:(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}(?::(?:\\d{1,3}\\.){3}\\d{1,3})?|' +
  '(?:[0-9a-fA-F]{1,4}:){1,7}:(?:(?:\\d{1,3}\\.){3}\\d{1,3}|[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){0,5}(?::(?:\\d{1,3}\\.){3}\\d{1,3})?)?|' +
  '::(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){0,5}(?::(?:\\d{1,3}\\.){3}\\d{1,3})?|(?:\\d{1,3}\\.){3}\\d{1,3}))';
const IPV6_ADDR_RE = new RegExp(
  `\\[(?:::|${IPV6_BODY})(?:%[A-Za-z0-9._-]+)?\\]|(?<![A-Za-z0-9_:])${IPV6_BODY}(?:%[A-Za-z0-9._-]+)?(?![A-Za-z0-9_:]|\\.\\d)`,
  'g',
);

function normalizeKey(key: string): string {
  return key.toLowerCase().replace(/[^a-z0-9]/g, '');
}

export function isForbiddenLogKey(key: string): boolean {
  return FORBIDDEN_LOG_KEYS.has(normalizeKey(key));
}

export function zeroize(buf: ArrayBufferView): void {
  if (!ArrayBuffer.isView(buf)) return;
  new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength).fill(0);
}

export const secureZero = zeroize;

function scrubSensitivePatterns(val: string): string {
  return val
    .replace(/Bearer\s+[A-Za-z0-9._~+/=-]+/gi, 'Bearer [REDACTED]')
    .replace(/\b(?:sk|pk|tf|ghp|gho|xoxb|AIza)[A-Za-z0-9_-]{8,}\b/g, '[REDACTED_KEY]')
    .replace(IPV6_ADDR_RE, '[REDACTED_IP]')
    .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g, '[REDACTED_IP]')
    .replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, '[REDACTED_EMAIL]');
}

function cleanErrorFragment(val: string): string {
  return scrubSensitivePatterns(val.replace(/[\r\n\t\0]+/g, ' '))
    .replace(/"[^"]*"|'[^']*'/g, '"[REDACTED]"')
    .trim();
}

export function sanitizeErrorMessage(err: unknown, maxLen = 96): string {
  const limit = Number.isInteger(maxLen) && maxLen > 0 ? maxLen : 96;
  let prefix = '';
  let raw = '';
  if (err instanceof Error) {
    const rawName = typeof err.name === 'string' ? cleanErrorFragment(err.name) : '';
    const safeName = rawName.length > 0 ? rawName : 'Error';
    const rawCode = (err as { code?: unknown }).code;
    const safeCode = typeof rawCode === 'string' && rawCode.length <= 32 ? cleanErrorFragment(rawCode) : '';
    prefix = safeCode.length > 0 ? `${safeName}[${safeCode}]: ` : `${safeName}: `;
    raw = typeof err.message === 'string' ? err.message : '';
  } else if (typeof err === 'string') {
    raw = err;
  } else {
    return '[REDACTED_ERROR]';
  }
  const full = `${prefix}${cleanErrorFragment(raw)}`;
  return full.length > limit ? `${full.slice(0, Math.max(1, limit - 3))}...` : full;
}

function scrubString(val: string, maxLen: number): string {
  const scrubbed = scrubSensitivePatterns(val.replace(/[\r\n\0]+/g, ' '));
  return scrubbed.length > maxLen ? `${scrubbed.slice(0, Math.max(1, maxLen - 3))}...` : scrubbed;
}

function sanitizeValue(
  val: unknown,
  policy: ForbiddenKeyPolicy,
  maxLen: number,
  seen: WeakSet<object>,
  depth: number,
): unknown {
  if (val === null || val === undefined) return val;
  if (typeof val === 'boolean' || typeof val === 'number') return Number.isFinite(val) || typeof val === 'boolean' ? val : String(val);
  if (typeof val === 'bigint') return val.toString();
  if (typeof val === 'string') return scrubString(val, maxLen);
  if (val instanceof Error) return sanitizeErrorMessage(val, Math.min(maxLen, 96));
  if (val instanceof Uint8Array) return `[Uint8Array len=${val.byteLength}]`;
  if (depth >= 4 || typeof val !== 'object') return '[TRUNCATED]';
  if (seen.has(val)) return '[CIRCULAR]';
  seen.add(val);
  if (Array.isArray(val)) {
    return val.slice(0, 32).map((item) => sanitizeValue(item, policy, maxLen, seen, depth + 1));
  }
  const out = Object.create(null) as Record<string, unknown>;
  for (const key of Object.keys(val)) {
    if (BLOCKED_PROTO_KEYS.has(key)) continue;
    const norm = normalizeKey(key);
    if (FORBIDDEN_LOG_KEYS.has(norm)) {
      if (policy === 'throw') throw new ZeroLogViolationError(key);
      if (policy === 'redact') out[key] = '[REDACTED]';
      continue;
    }
    const rawProp = (val as Record<string, unknown>)[key];
    if (ERROR_TEXT_KEYS.has(norm)) {
      out[key] = sanitizeErrorMessage(rawProp, Math.min(maxLen, 96));
    } else {
      out[key] = sanitizeValue(rawProp, policy, maxLen, seen, depth + 1);
    }
  }
  return out;
}

export class ZeroLogLogger {
  private readonly service: string;
  private readonly minRank: number;
  private readonly policy: ForbiddenKeyPolicy;
  private readonly maxStringLength: number;
  private readonly sink: (line: string) => void;

  constructor(options: ZeroLogOptions = {}) {
    this.service = options.service ?? 'tensorfold';
    this.minRank = LEVEL_RANK[options.minLevel ?? 'info'];
    this.policy = options.onForbiddenKey ?? 'redact';
    this.maxStringLength = options.maxStringLength ?? 256;
    this.sink = options.sink ?? ((line) => { process.stderr.write(`${line}\n`); });
  }

  log(level: LogLevel, event: string, fields?: Record<string, unknown>): void {
    if (LEVEL_RANK[level] < this.minRank) return;
    const record = Object.create(null) as Record<string, unknown>;
    record.ts = new Date().toISOString();
    record.level = level;
    record.service = this.service;
    record.event = scrubString(event, 128);
    if (fields !== undefined) {
      const clean = sanitizeValue(fields, this.policy, this.maxStringLength, new WeakSet(), 0);
      if (clean && typeof clean === 'object' && !Array.isArray(clean)) {
        for (const [k, v] of Object.entries(clean)) {
          if (k !== 'ts' && k !== 'level' && k !== 'service' && k !== 'event') record[k] = v;
        }
      }
    }
    this.sink(JSON.stringify(record));
  }

  debug(event: string, fields?: Record<string, unknown>): void { this.log('debug', event, fields); }
  info(event: string, fields?: Record<string, unknown>): void { this.log('info', event, fields); }
  warn(event: string, fields?: Record<string, unknown>): void { this.log('warn', event, fields); }
  error(event: string, fields?: Record<string, unknown>): void { this.log('error', event, fields); }
}

export function sanitizeChildEnv(
  baseEnv: NodeJS.ProcessEnv | Record<string, string | undefined>,
  extraAllowed?: readonly string[],
): Record<string, string> {
  const extras = new Set(extraAllowed ?? []);
  const out = Object.create(null) as Record<string, string>;
  for (const key of Object.keys(baseEnv)) {
    if (BLOCKED_PROTO_KEYS.has(key)) continue;
    const val = baseEnv[key];
    if (typeof val !== 'string' || val.includes('\0')) continue;
    if (SECRET_ENV_RE.test(key)) continue;
    const isTfSetting = key.startsWith('TF_') || key.startsWith('TENSORFOLD_');
    if (SAFE_ENV_EXACT.has(key) || isTfSetting || extras.has(key)) {
      out[key] = val;
    }
  }
  return out;
}

export type RawHeadersInput =
  | Record<string, string | number | readonly string[] | undefined>
  | Iterable<readonly [string, string]>
  | undefined;

export function safeHeaders(raw: RawHeadersInput): Record<string, string> {
  const out = Object.create(null) as Record<string, string>;
  if (raw === undefined || raw === null) return out;
  const entries: [string, string][] = [];
  if (typeof (raw as Iterable<readonly [string, string]>)[Symbol.iterator] === 'function') {
    for (const [k, v] of raw as Iterable<readonly [string, string]>) entries.push([String(k), String(v)]);
  } else if (typeof raw === 'object') {
    for (const k of Object.keys(raw)) {
      const v = (raw as Record<string, string | number | readonly string[] | undefined>)[k];
      if (v === undefined) continue;
      entries.push([k, Array.isArray(v) ? v.join(', ') : String(v)]);
    }
  }
  for (const [rawKey, rawVal] of entries) {
    const key = rawKey.trim().toLowerCase();
    if (BLOCKED_PROTO_KEYS.has(key) || !HEADER_NAME_RE.test(key)) {
      throw new Error(`Invalid HTTP header name: ${rawKey}`);
    }
    if (/[\x00-\x1f\x7f]/.test(rawVal)) {
      throw new Error(`Invalid control character in HTTP header: ${key}`);
    }
    out[key] = rawVal.trim();
  }
  return out;
}
