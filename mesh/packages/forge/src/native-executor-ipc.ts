import { createHash, timingSafeEqual } from 'node:crypto';
import * as http from 'node:http';
import {
  isLowerHex,
  safeHeaders,
  sanitizeErrorMessage,
  verifyWitnessReceipt,
  zeroize,
} from '@tensorfold/core';
import { ForgeError, canonicalJson, isForgeDtype, type ForgeDtype } from './types.js';

export const NATIVE_EXECUTION_BINDING_DOMAIN = 'antseed-forge-native-exec-binding-v1\n';

const BASE64_RE = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;

export interface NativeExecutionBindingTensorInput {
  readonly name: string;
  readonly dtype: ForgeDtype;
  readonly shape: readonly number[];
  readonly sha256?: string;
  readonly data?: Uint8Array;
}

export interface NativeExecutionBindingInput {
  readonly jobHash: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly checkpointSha256?: string;
  readonly deltaF32Sha256?: string;
  readonly deltaF32Bytes?: Uint8Array;
  readonly tensors?: readonly NativeExecutionBindingTensorInput[];
}

export interface VerifiedEngineWitnessMeta {
  readonly witnessHex?: string;
  readonly topkLogitSha256?: string;
  readonly promptTokens?: number;
  readonly completionTokens?: number;
}

export function computeNativeExecutionBindingHex(input: NativeExecutionBindingInput): string {
  if (!input || typeof input !== 'object') {
    throw new ForgeError('InvalidInput', 'Native execution binding input is required');
  }
  if (typeof input.jobHash !== 'string' || !isLowerHex(input.jobHash, 64)) {
    throw new ForgeError('InvalidInput', 'Binding jobHash must be 64-char lowercase hex');
  }
  if (!Number.isSafeInteger(input.slotIndex) || input.slotIndex < 0) {
    throw new ForgeError('InvalidInput', 'Binding slotIndex must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(input.roundIndex) || input.roundIndex < 0) {
    throw new ForgeError('InvalidInput', 'Binding roundIndex must be a non-negative safe integer');
  }
  if (input.checkpointSha256 !== undefined && !isLowerHex(input.checkpointSha256, 64)) {
    throw new ForgeError('InvalidInput', 'Binding checkpointSha256 must be 64-char lowercase hex');
  }
  const hasDelta = input.deltaF32Sha256 !== undefined || input.deltaF32Bytes !== undefined;
  const hasTensors = input.tensors !== undefined;
  if (hasDelta === hasTensors) {
    throw new ForgeError('InvalidInput', 'Binding input must specify either deltaF32 or tensors');
  }
  let outputPayload: Record<string, unknown>;
  if (hasDelta) {
    let deltaSha: string;
    if (input.deltaF32Sha256 !== undefined) {
      if (!isLowerHex(input.deltaF32Sha256, 64)) {
        throw new ForgeError('InvalidInput', 'Binding deltaF32Sha256 must be 64-char lowercase hex');
      }
      deltaSha = input.deltaF32Sha256;
    } else {
      if (!(input.deltaF32Bytes instanceof Uint8Array) || input.deltaF32Bytes.byteLength === 0) {
        throw new ForgeError('InvalidInput', 'Binding deltaF32Bytes must be a non-empty Uint8Array');
      }
      deltaSha = createHash('sha256').update(input.deltaF32Bytes).digest('hex');
    }
    outputPayload = { deltaF32Sha256: deltaSha };
  } else {
    if (!Array.isArray(input.tensors) || input.tensors.length === 0) {
      throw new ForgeError('InvalidInput', 'Binding tensors must be a non-empty array');
    }
    const normalizedTensors = input.tensors.map((t) => {
      if (typeof t.name !== 'string' || t.name.length === 0 || !isForgeDtype(t.dtype) || !Array.isArray(t.shape) || t.shape.length === 0) {
        throw new ForgeError('InvalidTensorLayout', 'Malformed binding tensor metadata');
      }
      for (const dim of t.shape) {
        if (typeof dim !== 'number' || !Number.isSafeInteger(dim) || dim < 1) {
          throw new ForgeError('InvalidTensorLayout', 'Binding tensor dimensions must be positive safe integers');
        }
      }
      let sha256: string;
      if (t.sha256 !== undefined) {
        if (!isLowerHex(t.sha256, 64)) throw new ForgeError('InvalidInput', `Invalid sha256 for tensor ${t.name}`);
        sha256 = t.sha256;
      } else if (t.data instanceof Uint8Array) {
        sha256 = createHash('sha256').update(t.data).digest('hex');
      } else {
        throw new ForgeError('InvalidInput', `Binding tensor ${t.name} requires sha256 or data`);
      }
      return { name: t.name, dtype: t.dtype, shape: [...t.shape], sha256 };
    });
    outputPayload = { tensors: normalizedTensors };
  }
  const canonical = canonicalJson({
    jobHash: input.jobHash,
    slotIndex: input.slotIndex,
    roundIndex: input.roundIndex,
    checkpointSha256: input.checkpointSha256 ?? null,
    ...outputPayload,
  });
  return createHash('sha256')
    .update(NATIVE_EXECUTION_BINDING_DOMAIN, 'utf8')
    .update(canonical, 'utf8')
    .digest('hex');
}

export function decodeBase64Strict(raw: unknown, label: string, maxBytes: number): Uint8Array {
  if (typeof raw !== 'string' || raw.length === 0 || raw.length % 4 !== 0 || !BASE64_RE.test(raw)) {
    throw new ForgeError('InvalidInput', `Malformed base64 for ${label}`);
  }
  const estimated = Math.floor((raw.length * 3) / 4);
  if (estimated > maxBytes + 2) {
    throw new ForgeError('ResponseTooLarge', `${label} exceeds maximum byte cap`);
  }
  const buf = Buffer.from(raw, 'base64');
  if (buf.byteLength > maxBytes) {
    zeroize(buf);
    throw new ForgeError('ResponseTooLarge', `${label} exceeds maximum byte cap`);
  }
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

export function verifyOptionalEngineWitness(
  rawReceipt: unknown,
  required: boolean,
  expectedPubKeyHex?: string,
  expectedBindingHex?: string,
): VerifiedEngineWitnessMeta {
  if (rawReceipt === undefined) {
    if (required) throw new ForgeError('InvalidWitness', 'Native engine response missing required witness_receipt');
    return {};
  }
  if (!rawReceipt || typeof rawReceipt !== 'object' || Array.isArray(rawReceipt)) {
    throw new ForgeError('InvalidWitness', 'Invalid witness_receipt object from native engine');
  }
  const r = rawReceipt as Record<string, unknown>;
  if (
    typeof r.signingPubKeyHex !== 'string' ||
    typeof r.signatureHex !== 'string' ||
    !isLowerHex(r.signatureHex, 128) ||
    typeof r.witnessHex !== 'string' ||
    !isLowerHex(r.witnessHex, 64) ||
    typeof r.bindingHex !== 'string' ||
    !isLowerHex(r.bindingHex, 64) ||
    typeof r.topkLogitSha256 !== 'string' ||
    !isLowerHex(r.topkLogitSha256, 64) ||
    typeof r.instanceHex !== 'string' ||
    !isLowerHex(r.instanceHex, 32) ||
    typeof r.promptTokens !== 'number' ||
    !Number.isSafeInteger(r.promptTokens) ||
    r.promptTokens < 0 ||
    typeof r.completionTokens !== 'number' ||
    !Number.isSafeInteger(r.completionTokens) ||
    r.completionTokens < 0 ||
    typeof r.epoch !== 'number' ||
    !Number.isSafeInteger(r.epoch) ||
    r.epoch < 0
  ) {
    throw new ForgeError('InvalidWitness', 'Malformed witness_receipt fields from native engine');
  }
  if (expectedPubKeyHex !== undefined) {
    const actualBuf = Buffer.from(r.signingPubKeyHex, 'utf8');
    const expectedBuf = Buffer.from(expectedPubKeyHex, 'utf8');
    if (actualBuf.byteLength !== expectedBuf.byteLength || !timingSafeEqual(actualBuf, expectedBuf)) {
      throw new ForgeError('InvalidWitness', 'Engine witness signing public key mismatch');
    }
  }
  if (expectedBindingHex === undefined || !isLowerHex(expectedBindingHex, 64)) {
    throw new ForgeError('InvalidWitness', 'Missing expected engine execution binding digest');
  }
  if (!timingSafeEqual(Buffer.from(r.bindingHex, 'hex'), Buffer.from(expectedBindingHex, 'hex'))) {
    throw new ForgeError('InvalidWitness', 'Engine witness bindingHex does not match execution outputs');
  }
  const valid = verifyWitnessReceipt(r.signingPubKeyHex, r.signatureHex, {
    witnessHex: r.witnessHex,
    bindingHex: r.bindingHex,
    promptTokens: r.promptTokens,
    completionTokens: r.completionTokens,
    topkLogitSha256: r.topkLogitSha256,
    instanceHex: r.instanceHex,
    epoch: r.epoch,
  });
  if (!valid) throw new ForgeError('InvalidWitness', 'Native engine witness_receipt P-256 verification failed');
  return {
    witnessHex: r.witnessHex,
    topkLogitSha256: r.topkLogitSha256,
    promptTokens: r.promptTokens,
    completionTokens: r.completionTokens,
  };
}

export function parseEngineMetrics(raw: unknown): Record<string, number> | undefined {
  if (raw === undefined) return undefined;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new ForgeError('InvalidMetrics', 'Invalid engine metrics');
  const out: Record<string, number> = Object.create(null) as Record<string, number>;
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new ForgeError('InvalidMetrics', `Non-finite metric ${k}`);
    out[k] = v;
  }
  return out;
}

export function sendUnixExecutePost(
  socketPath: string,
  reqBody: Uint8Array,
  maxResponseBytes: number,
  timeoutMs: number,
  externalSignal: AbortSignal,
  apiKey?: string,
): Promise<Uint8Array> {
  if (externalSignal.aborted) return Promise.reject(new ForgeError('Timeout', 'Native execution aborted'));
  return new Promise<Uint8Array>((resolve, reject) => {
    const controller = new AbortController();
    let timedOut = false;
    let settled = false;
    const chunks: Uint8Array[] = [];
    const onExternal = (): void => controller.abort();
    externalSignal.addEventListener('abort', onExternal, { once: true });
    const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
    const finish = (err: Error | null, data?: Uint8Array): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      externalSignal.removeEventListener('abort', onExternal);
      controller.signal.removeEventListener('abort', onAbort);
      if (err) { for (const c of chunks) zeroize(c); chunks.length = 0; reject(err); }
      else { resolve(data!); }
    };
    const req = http.request(
      {
        socketPath,
        path: '/v1/forge/execute',
        method: 'POST',
        headers: safeHeaders({
          'content-type': 'application/json',
          accept: 'application/json',
          'content-length': String(reqBody.byteLength),
          ...(apiKey !== undefined ? { authorization: `Bearer ${apiKey}` } : {}),
        }),
        agent: false,
      },
      (res) => {
        const status = res.statusCode ?? 0;
        if (status < 200 || status >= 300) {
          res.destroy();
          finish(new ForgeError('ProbeError', `Native engine returned HTTP ${status}`));
          return;
        }
        let total = 0;
        res.on('data', (chunk: Buffer | string) => {
          const b = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          total += b.byteLength;
          if (total > maxResponseBytes) {
            res.destroy();
            zeroize(b);
            finish(new ForgeError('ResponseTooLarge', 'Native engine response exceeds byte cap'));
            return;
          }
          chunks.push(b);
        });
        res.on('end', () => {
          const out = new Uint8Array(total);
          let off = 0;
          for (const c of chunks) { out.set(c, off); off += c.byteLength; zeroize(c); }
          chunks.length = 0;
          finish(null, out);
        });
        res.on('error', (err) => finish(new ForgeError('ProbeError', sanitizeErrorMessage(err))));
      },
    );
    const onAbort = (): void => { req.destroy(); finish(new ForgeError('Timeout', timedOut ? 'Native engine timed out' : 'Native execution aborted')); };
    controller.signal.addEventListener('abort', onAbort, { once: true });
    req.on('error', (err) => {
      if (timedOut || controller.signal.aborted) { finish(new ForgeError('Timeout', 'Native engine timed out or aborted')); return; }
      finish(new ForgeError('ProbeError', sanitizeErrorMessage(err)));
    });
    req.write(reqBody);
    req.end();
  });
}
