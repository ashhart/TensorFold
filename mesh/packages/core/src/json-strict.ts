export const FORBIDDEN_JSON_KEYS: ReadonlySet<string> = new Set([
  '__proto__',
  'constructor',
  'prototype',
]);

export type JsonStrictErrorCode = 'InvalidJson' | 'PrototypePollution' | 'NestingTooDeep';

export class JsonStrictError extends Error {
  readonly code: JsonStrictErrorCode;
  constructor(code: JsonStrictErrorCode, message?: string) {
    super(message ?? `Strict JSON error: ${code}`);
    this.name = 'JsonStrictError';
    this.code = code;
  }
}

export function isForbiddenKey(key: string): boolean {
  return FORBIDDEN_JSON_KEYS.has(key);
}

function checkRawNestingDepth(text: string, maxDepth: number): void {
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charCodeAt(i);
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === 0x5c) {
        escaped = true;
      } else if (ch === 0x22) {
        inString = false;
      }
      continue;
    }
    if (ch === 0x22) {
      inString = true;
    } else if (ch === 0x7b || ch === 0x5b) {
      depth += 1;
      if (depth > maxDepth) {
        throw new JsonStrictError('NestingTooDeep', `JSON nesting depth exceeds maximum (${maxDepth})`);
      }
    } else if (ch === 0x7d || ch === 0x5d) {
      depth -= 1;
    }
  }
}

function assertCleanStructure(value: unknown, depth: number, maxDepth: number): void {
  if (value === null || typeof value !== 'object') return;
  const nextDepth = depth + 1;
  if (nextDepth > maxDepth) {
    throw new JsonStrictError('NestingTooDeep', `JSON nesting depth exceeds maximum (${maxDepth})`);
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      assertCleanStructure(value[i], nextDepth, maxDepth);
    }
    return;
  }
  const obj = value as Record<string, unknown>;
  for (const key of Object.getOwnPropertyNames(obj)) {
    if (isForbiddenKey(key)) {
      throw new JsonStrictError('PrototypePollution', `Forbidden JSON key rejected: ${key}`);
    }
    assertCleanStructure(obj[key], nextDepth, maxDepth);
  }
}

export function parseJsonStrict(raw: string | Uint8Array, maxDepth = 64): unknown {
  if (!Number.isInteger(maxDepth) || maxDepth < 1) {
    throw new JsonStrictError('InvalidJson', 'Invalid maxDepth');
  }
  let text: string;
  if (raw instanceof Uint8Array) {
    try {
      text = new TextDecoder('utf-8', { fatal: true }).decode(raw);
    } catch {
      throw new JsonStrictError('InvalidJson', 'Invalid UTF-8 bytes in JSON input');
    }
  } else if (typeof raw === 'string') {
    text = raw;
  } else {
    throw new JsonStrictError('InvalidJson', 'Expected JSON string or Uint8Array');
  }

  checkRawNestingDepth(text, maxDepth);

  let parsed: unknown;
  try {
    parsed = JSON.parse(text, (key, value: unknown) => {
      if (key.length > 0 && isForbiddenKey(key)) {
        throw new JsonStrictError('PrototypePollution', `Forbidden JSON key rejected: ${key}`);
      }
      return value;
    });
  } catch (err) {
    if (err instanceof JsonStrictError) throw err;
    throw new JsonStrictError('InvalidJson', 'Malformed JSON input');
  }

  assertCleanStructure(parsed, 0, maxDepth);
  return parsed;
}
