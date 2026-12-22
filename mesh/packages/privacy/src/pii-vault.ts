import { createHmac, randomFillSync } from 'node:crypto';
import { zeroize } from '@tensorfold/core';
import { PII_CATEGORIES, PII_RULES, type PiiCategory } from './pii-patterns.js';

export type { PiiCategory };
export { PII_CATEGORIES, isValidIban, isValidLuhn } from './pii-patterns.js';

export type PiiVaultErrorCode = 'VaultDestroyed' | 'VaultCapacityExceeded' | 'InvalidConfig';

export class PiiVaultError extends Error {
  readonly code: PiiVaultErrorCode;
  constructor(code: PiiVaultErrorCode, message?: string) {
    super(message ?? `PII vault error: ${code}`);
    this.name = 'PiiVaultError';
    this.code = code;
  }
}

export interface PiiMessage { readonly role: string; readonly content: string; }
export interface PiiVaultOptions {
  readonly categories?: readonly PiiCategory[];
  readonly maxEntries?: number;
  readonly maxPendingBuffer?: number;
  readonly placeholderTag?: string;
}
export interface RehydrationStream { push(chunk: string): string; flush(): string; }
interface PendingStreamBuffer { readonly bytes: Uint8Array; len: number; }

const DEFAULT_MAX_ENTRIES = 4096;
const DEFAULT_MAX_PENDING_BUFFER = 64;
const MAX_PENDING_BUFFER_LIMIT = 256;
const PLACEHOLDER_TAG_RE = /^[a-zA-Z0-9]{4,16}$/;
const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8');

function generateRandomTag(): string {
  const raw = randomFillSync(new Uint8Array(3));
  try {
    return `${raw[0]!.toString(16).padStart(2, '0')}${raw[1]!.toString(16).padStart(2, '0')}${raw[2]!.toString(16).padStart(2, '0')}`;
  } finally {
    zeroize(raw);
  }
}

function isPlaceholderPrefix(candidate: string, maxLen: number, prefixes: readonly string[]): boolean {
  if (candidate.length === 0 || candidate.length >= maxLen || candidate[0] !== '[') return false;
  const body = candidate.slice(1);
  if (body.length === 0) return true;
  for (const prefix of prefixes) {
    if (prefix.startsWith(body)) return true;
    if (body.startsWith(prefix)) return /^[1-9]\d*$/.test(body.slice(prefix.length));
  }
  return false;
}

export class PiiVaultSession {
  readonly placeholderTag: string;
  private readonly allowedCategories: ReadonlySet<PiiCategory>;
  private readonly maxEntries: number;
  private readonly maxPendingBuffer: number;
  private readonly categoryPrefixes: readonly string[];
  private readonly placeholderRe: RegExp;
  private readonly hmacKey: Uint8Array;
  private readonly digestToPlaceholder = new Map<string, string>();
  private readonly placeholderToBytes = new Map<string, Uint8Array>();
  private readonly counters = new Map<PiiCategory, number>();
  private readonly activeBuffers = new Set<PendingStreamBuffer>();
  private destroyed = false;

  constructor(options: PiiVaultOptions = {}) {
    const maxEntries = options.maxEntries ?? DEFAULT_MAX_ENTRIES;
    if (!Number.isSafeInteger(maxEntries) || maxEntries <= 0) {
      throw new PiiVaultError('InvalidConfig', 'maxEntries must be a positive safe integer');
    }
    let tag: string;
    if (options.placeholderTag !== undefined) {
      if (typeof options.placeholderTag !== 'string' || !PLACEHOLDER_TAG_RE.test(options.placeholderTag)) {
        throw new PiiVaultError('InvalidConfig', 'placeholderTag must match ^[a-zA-Z0-9]{4,16}$');
      }
      tag = options.placeholderTag;
    } else {
      tag = generateRandomTag();
    }
    const maxDigits = String(maxEntries).length;
    const maxCatLen = Math.max(...PII_CATEGORIES.map((c) => c.length));
    const minBuffer = Math.max(24, 1 + maxCatLen + 1 + tag.length + 1 + maxDigits + 1);
    const maxAllowedBuffer = Math.max(MAX_PENDING_BUFFER_LIMIT, minBuffer);
    const maxPendingBuffer = options.maxPendingBuffer ?? Math.max(DEFAULT_MAX_PENDING_BUFFER, minBuffer);
    if (!Number.isSafeInteger(maxPendingBuffer) || maxPendingBuffer < minBuffer || maxPendingBuffer > maxAllowedBuffer) {
      throw new PiiVaultError('InvalidConfig', `maxPendingBuffer must be between ${minBuffer} and ${maxAllowedBuffer}`);
    }
    this.placeholderTag = tag;
    this.allowedCategories = new Set(options.categories ?? PII_CATEGORIES);
    this.maxEntries = maxEntries;
    this.maxPendingBuffer = maxPendingBuffer;
    this.categoryPrefixes = PII_CATEGORIES.map((c) => `${c}_${tag}_`);
    this.placeholderRe = new RegExp(`^\\[([A-Z0-9_]+)_${tag}_([1-9]\\d*)\\]$`);
    this.hmacKey = randomFillSync(new Uint8Array(32));
  }

  get isDestroyed(): boolean { return this.destroyed; }
  get entryCount(): number { return this.placeholderToBytes.size; }
  get activeStreamCount(): number { return this.activeBuffers.size; }

  private assertAlive(): void {
    if (this.destroyed) throw new PiiVaultError('VaultDestroyed', 'PiiVaultSession has been destroyed');
  }

  private registerSecret(category: PiiCategory, secret: string): string {
    const encoded = TEXT_ENCODER.encode(secret);
    const digest = createHmac('sha256', this.hmacKey).update(category).update('\0').update(encoded).digest('hex');
    const existing = this.digestToPlaceholder.get(digest);
    if (existing !== undefined) { zeroize(encoded); return existing; }
    if (this.placeholderToBytes.size >= this.maxEntries) {
      zeroize(encoded);
      throw new PiiVaultError('VaultCapacityExceeded', 'PII vault reached maxEntries limit');
    }
    const next = (this.counters.get(category) ?? 0) + 1;
    this.counters.set(category, next);
    const placeholder = `[${category}_${this.placeholderTag}_${next}]`;
    this.digestToPlaceholder.set(digest, placeholder);
    this.placeholderToBytes.set(placeholder, encoded);
    return placeholder;
  }

  private resolvePlaceholder(placeholder: string): string | null {
    const bytes = this.placeholderToBytes.get(placeholder);
    return bytes === undefined ? null : TEXT_DECODER.decode(bytes);
  }

  redactText(text: string): { redacted: string; count: number } {
    this.assertAlive();
    let current = text;
    let totalCount = 0;
    for (const rule of PII_RULES) {
      if (!this.allowedCategories.has(rule.category)) continue;
      const re = new RegExp(rule.pattern.source, rule.pattern.flags);
      let out = '';
      let lastIndex = 0;
      let match: RegExpExecArray | null;
      while ((match = re.exec(current)) !== null) {
        const extracted = rule.extract ? rule.extract(match) : { prefix: '', secret: match[0], suffix: '' };
        if (extracted === null || extracted.secret.length === 0) continue;
        const placeholder = this.registerSecret(rule.category, extracted.secret);
        out += current.slice(lastIndex, match.index) + extracted.prefix + placeholder + extracted.suffix;
        lastIndex = match.index + match[0].length;
        totalCount++;
      }
      if (lastIndex > 0) current = out + current.slice(lastIndex);
    }
    return { redacted: current, count: totalCount };
  }

  redactMessages<T extends PiiMessage>(messages: readonly T[]): { messages: T[]; count: number } {
    this.assertAlive();
    let total = 0;
    const redactedMessages: T[] = [];
    for (const msg of messages) {
      const res = this.redactText(msg.content);
      total += res.count;
      redactedMessages.push({ ...msg, content: res.redacted });
    }
    return { messages: redactedMessages, count: total };
  }

  createRehydrationStream(): RehydrationStream {
    this.assertAlive();
    const state: PendingStreamBuffer = { bytes: new Uint8Array(this.maxPendingBuffer), len: 0 };
    this.activeBuffers.add(state);
    const decodePending = (): string => (state.len === 0 ? '' : TEXT_DECODER.decode(state.bytes.subarray(0, state.len)));
    const resetPending = (): void => {
      if (state.len > 0) { zeroize(state.bytes.subarray(0, state.len)); state.len = 0; }
    };
    const push = (chunk: string): string => {
      this.assertAlive();
      if (!this.activeBuffers.has(state)) this.activeBuffers.add(state);
      let out = '';
      for (let i = 0; i < chunk.length; i++) {
        const ch = chunk[i]!;
        if (state.len === 0) {
          if (ch === '[') { state.bytes[0] = 0x5b; state.len = 1; } else { out += ch; }
          continue;
        }
        const pending = decodePending();
        const candidate = pending + ch;
        if (ch === ']') {
          const parsed = this.placeholderRe.exec(candidate);
          out += (parsed ? this.resolvePlaceholder(candidate) : null) ?? candidate;
          resetPending();
        } else if (ch.charCodeAt(0) <= 0x7f && isPlaceholderPrefix(candidate, this.maxPendingBuffer, this.categoryPrefixes)) {
          state.bytes[state.len++] = ch.charCodeAt(0);
        } else {
          out += pending;
          resetPending();
          if (ch === '[') { state.bytes[0] = 0x5b; state.len = 1; } else { out += ch; }
        }
      }
      return out;
    };
    const flush = (): string => {
      this.assertAlive();
      const remainder = decodePending();
      zeroize(state.bytes);
      state.len = 0;
      this.activeBuffers.delete(state);
      return remainder;
    };
    return { push, flush };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    zeroize(this.hmacKey);
    for (const bytes of this.placeholderToBytes.values()) zeroize(bytes);
    this.placeholderToBytes.clear();
    this.digestToPlaceholder.clear();
    this.counters.clear();
    for (const buf of this.activeBuffers) { zeroize(buf.bytes); buf.len = 0; }
    this.activeBuffers.clear();
  }
}
