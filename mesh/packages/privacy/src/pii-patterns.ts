export type PiiCategory =
  | 'EMAIL'
  | 'PHONE'
  | 'SSN'
  | 'CARD'
  | 'IBAN'
  | 'API_KEY'
  | 'JWT'
  | 'PRIVATE_KEY'
  | 'IPV4'
  | 'IPV6'
  | 'LOCAL_PATH';

export const PII_CATEGORIES: readonly PiiCategory[] = [
  'EMAIL',
  'PHONE',
  'SSN',
  'CARD',
  'IBAN',
  'API_KEY',
  'JWT',
  'PRIVATE_KEY',
  'IPV4',
  'IPV6',
  'LOCAL_PATH',
];

export interface PiiRule {
  readonly category: PiiCategory;
  readonly pattern: RegExp;
  readonly extract?: (match: RegExpExecArray) => { readonly prefix: string; readonly secret: string; readonly suffix: string } | null;
}

const IPV6_ZONE_RE = /^(?:25)?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$/;

export function isValidLuhn(raw: string): boolean {
  const digits = raw.replace(/\D/g, '');
  if (digits.length < 13 || digits.length > 19) return false;
  if (/^(\d)\1+$/.test(digits)) return false;
  let sum = 0;
  let doubleNext = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = digits.charCodeAt(i) - 48;
    if (doubleNext) {
      n *= 2;
      if (n > 9) n -= 9;
    }
    sum += n;
    doubleNext = !doubleNext;
  }
  return sum % 10 === 0;
}

export function isValidIban(raw: string): boolean {
  const compact = raw.replace(/ /g, '');
  if (compact.length < 15 || compact.length > 34) return false;
  if (!/^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$/.test(compact)) return false;
  const rearranged = compact.slice(4) + compact.slice(0, 4);
  let remainder = 0;
  for (let i = 0; i < rearranged.length; i++) {
    const code = rearranged.charCodeAt(i);
    if (code >= 48 && code <= 57) {
      remainder = (remainder * 10 + (code - 48)) % 97;
    } else {
      const val = code - 55;
      remainder = (remainder * 100 + val) % 97;
    }
  }
  return remainder === 1;
}

function isValidSsn(raw: string): boolean {
  const parts = raw.split('-');
  if (parts.length !== 3) return false;
  const area = Number(parts[0]);
  const group = Number(parts[1]);
  const serial = Number(parts[2]);
  return area >= 1 && area <= 899 && area !== 666 && group >= 1 && serial >= 1;
}

function isValidIpv4(raw: string): boolean {
  const parts = raw.split('.');
  if (parts.length !== 4) return false;
  for (const part of parts) {
    if (part.length === 0 || (part.length > 1 && part.startsWith('0'))) return false;
    const n = Number(part);
    if (!Number.isInteger(n) || n < 0 || n > 255) return false;
  }
  return true;
}

function isValidIpv6(raw: string): boolean {
  const pctIdx = raw.indexOf('%');
  let body = pctIdx === -1 ? raw : raw.slice(0, pctIdx);
  if (pctIdx !== -1 && !IPV6_ZONE_RE.test(raw.slice(pctIdx + 1))) return false;
  if (body.length < 3 || body === '::') return false;
  let embeddedV4 = false;
  if (body.includes('.')) {
    const lastColon = body.lastIndexOf(':');
    if (lastColon === -1 || !isValidIpv4(body.slice(lastColon + 1))) return false;
    body = body.slice(0, lastColon);
    if (body.endsWith(':')) body += ':';
    embeddedV4 = true;
  }
  const halves = body.split('::');
  if (halves.length > 2) return false;
  const parseGroups = (side: string): number | null => {
    if (side.length === 0) return 0;
    const groups = side.split(':');
    for (const g of groups) {
      if (!/^[0-9A-Fa-f]{1,4}$/.test(g)) return null;
    }
    return groups.length;
  };
  const left = parseGroups(halves[0]!);
  if (left === null) return false;
  const target = embeddedV4 ? 6 : 8;
  if (halves.length === 1) return left === target;
  const right = parseGroups(halves[1]!);
  if (right === null) return false;
  return left + right < target;
}

function trimTrailingPathPunctuation(match: RegExpExecArray): { prefix: string; secret: string; suffix: string } | null {
  const raw = match[0];
  let end = raw.length;
  while (end > 0 && '.,:;!?'.includes(raw[end - 1]!)) end--;
  if (end < 4) return null;
  return { prefix: '', secret: raw.slice(0, end), suffix: raw.slice(end) };
}

function validatePhone(match: RegExpExecArray): { prefix: string; secret: string; suffix: string } | null {
  const raw = match[0];
  const digits = raw.replace(/\D/g, '');
  if (digits.length < 10 || digits.length > 15) return null;
  return { prefix: '', secret: raw, suffix: '' };
}

export const PII_RULES: readonly PiiRule[] = [
  {
    category: 'PRIVATE_KEY',
    pattern: /-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----[\s\S]{1,16384}?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----/g,
  },
  {
    category: 'JWT',
    pattern: /\beyJ[A-Za-z0-9_-]{4,}\.eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\b/g,
  },
  {
    category: 'API_KEY',
    pattern: /\b(?:sk[-_][A-Za-z0-9_-]{8,}|pk[-_](?:live|test)[-_][A-Za-z0-9_-]{8,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{16,}|(?:AKIA|ASIA)[0-9A-Z]{16}|(?:xox[baprs]|AIza|tf_)[A-Za-z0-9_-]{8,})\b/g,
  },
  {
    category: 'API_KEY',
    pattern: /(\bBearer[ \t]+)([A-Za-z0-9._~+/=-]{8,})/gi,
    extract: (m) => {
      const raw = m[2]!;
      let end = raw.length;
      while (end > 0 && raw[end - 1] === '.') end--;
      if (end < 8) return null;
      return { prefix: m[1]!, secret: raw.slice(0, end), suffix: raw.slice(end) };
    },
  },
  {
    category: 'LOCAL_PATH',
    pattern: /(?<![A-Za-z0-9_.-])\/(?:Users|home)\/[^\s"'`<>()[\]{},;|]+|(?<![A-Za-z0-9_])[A-Za-z]:[\\/]Users[\\/][^\s"'`<>()[\]{},;|]+/g,
    extract: trimTrailingPathPunctuation,
  },
  {
    category: 'EMAIL',
    pattern: /\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.[A-Za-z]{2,24}\b/g,
  },
  {
    category: 'IBAN',
    pattern: /\b[A-Z]{2}\d{2}(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,4})?\b|\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b/g,
    extract: (m) => (isValidIban(m[0]) ? { prefix: '', secret: m[0], suffix: '' } : null),
  },
  {
    category: 'CARD',
    pattern: /(?<![\dA-Za-z])(?:\d{4}(?:[ -]\d{4}){2,3}(?:[ -]\d{1,3})?|\d{4}[ -]\d{6}[ -]\d{5}|\d{13,19})(?![\dA-Za-z])/g,
    extract: (m) => (isValidLuhn(m[0]) ? { prefix: '', secret: m[0], suffix: '' } : null),
  },
  {
    category: 'SSN',
    pattern: /(?<![\dA-Za-z-])\d{3}-\d{2}-\d{4}(?![\dA-Za-z-])/g,
    extract: (m) => (isValidSsn(m[0]) ? { prefix: '', secret: m[0], suffix: '' } : null),
  },
  {
    category: 'IPV6',
    pattern: /(?<![A-Za-z0-9_:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?:\.\d{1,3}){0,3}(?:%(?:25)?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)?(?![A-Za-z0-9_:%]|\.[0-9A-Za-z])/g,
    extract: (m) => (isValidIpv6(m[0]) ? { prefix: '', secret: m[0], suffix: '' } : null),
  },
  {
    category: 'IPV4',
    pattern: /(?<![\dA-Za-z.])(?:\d{1,3}\.){3}\d{1,3}(?![\dA-Za-z]|\.[0-9A-Za-z])/g,
    extract: (m) => (isValidIpv4(m[0]) ? { prefix: '', secret: m[0], suffix: '' } : null),
  },
  {
    category: 'PHONE',
    pattern: /(?<![\dA-Za-z_-])(?:\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?)(?:[ .-]?\d{2,4}){2,3}|(?:\+?1[ .-]?)?\(\d{3}\)[ .-]?\d{3}[ .-]\d{4}|\d{3}[ .-]\d{3}[ .-]\d{4})(?![\dA-Za-z_-])/g,
    extract: validatePhone,
  },
];
