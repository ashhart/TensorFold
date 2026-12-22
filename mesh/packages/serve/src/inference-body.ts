import type * as http from 'node:http';
import { isLowerHex, zeroize } from '@tensorfold/core';
import {
  ProxyStreamError,
  parseJsonBodyBuffer,
  readBoundedJsonBody,
  readBoundedRawBody,
} from './proxy-stream.js';
import { parseModelParam } from './server-discovery.js';

export interface ParsedInferencePayload {
  readonly rawBody: Buffer;
  readonly bodyObj: Record<string, unknown> | null;
  readonly model?: string;
  readonly isE2e: boolean;
  readonly envelopeWitness?: string;
  readonly envelopeInstance?: string;
  readonly forwardContentType: string;
}

function isJsonE2eEnvelope(obj: Record<string, unknown>): boolean {
  if (Object.hasOwn(obj, 'e2e_v4') && obj.e2e_v4 !== false && obj.e2e_v4 !== null && obj.e2e_v4 !== undefined) {
    return true;
  }
  return Object.hasOwn(obj, 'ciphertext') && typeof obj.ciphertext === 'string' && obj.ciphertext.length > 0;
}

function readOwnString(obj: Record<string, unknown>, key: string): string | undefined {
  if (!Object.hasOwn(obj, key)) return undefined;
  const v = obj[key];
  return typeof v === 'string' && v.trim().length > 0 ? v.trim() : undefined;
}

function parseBodyHexField(val: unknown, len: number, label: string): string {
  if (typeof val !== 'string' || !isLowerHex(val, len)) {
    throw new ProxyStreamError('invalid_witness_affinity', 400, `Invalid ${label} affinity in request body`);
  }
  return val;
}

function extractBodyHexAffinity(
  bodyObj: Record<string, unknown>,
  nested: Record<string, unknown> | null,
  key: string,
  len: number,
): string | undefined {
  const top = Object.hasOwn(bodyObj, key) && bodyObj[key] !== undefined ? parseBodyHexField(bodyObj[key], len, key) : undefined;
  const sub = nested && Object.hasOwn(nested, key) && nested[key] !== undefined ? parseBodyHexField(nested[key], len, key) : undefined;
  if (top !== undefined && sub !== undefined && top !== sub) {
    throw new ProxyStreamError('invalid_witness_affinity', 400, `Conflicting ${key} fields in request body`);
  }
  return top ?? sub;
}

function looksLikeJsonObject(buf: Buffer): boolean {
  for (let i = 0; i < buf.byteLength; i++) {
    const b = buf[i]!;
    if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) continue;
    return b === 0x7b;
  }
  return false;
}

function extractModelAndWitness(
  bodyObj: Record<string, unknown> | null,
  e2eHeaders: Readonly<Record<string, string>>,
  url: URL,
  hasE2eHeaders: boolean,
): { model?: string; isEnvelopeE2e: boolean; envelopeWitness?: string; envelopeInstance?: string } {
  if (bodyObj === null) {
    return { model: e2eHeaders['x-tensorfold-model'] ?? parseModelParam(url), isEnvelopeE2e: false };
  }
  const isEnvelopeE2e = isJsonE2eEnvelope(bodyObj);
  const nested =
    Object.hasOwn(bodyObj, 'e2e_v4') &&
    bodyObj.e2e_v4 !== null &&
    typeof bodyObj.e2e_v4 === 'object' &&
    !Array.isArray(bodyObj.e2e_v4)
      ? (bodyObj.e2e_v4 as Record<string, unknown>)
      : null;
  let model = readOwnString(bodyObj, 'model');
  if (!model && nested) model = readOwnString(nested, 'model');
  if (!model && (hasE2eHeaders || isEnvelopeE2e)) {
    model = e2eHeaders['x-tensorfold-model'] ?? parseModelParam(url);
  }
  let envelopeWitness: string | undefined;
  let envelopeInstance: string | undefined;
  if (hasE2eHeaders || isEnvelopeE2e) {
    envelopeWitness = extractBodyHexAffinity(bodyObj, nested, 'witness', 64);
    envelopeInstance = extractBodyHexAffinity(bodyObj, nested, 'instance', 32);
  }
  return { model, isEnvelopeE2e, envelopeWitness, envelopeInstance };
}

export async function readInferencePayload(
  req: http.IncomingMessage,
  url: URL,
  e2eHeaders: Readonly<Record<string, string>>,
  hasE2eHeaders: boolean,
  maxRequestBytes: number,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<ParsedInferencePayload> {
  const rawCt = typeof req.headers['content-type'] === 'string' ? req.headers['content-type'].trim() : '';
  const hasCt = rawCt.length > 0;
  const isExplicitJson = hasCt && rawCt.toLowerCase().includes('json');
  let rawBody: Buffer;
  let bodyObj: Record<string, unknown> | null = null;

  if (isExplicitJson) {
    const parsed = await readBoundedJsonBody(req, maxRequestBytes, signal, timeoutMs);
    rawBody = parsed.rawBody;
    bodyObj = parsed.json;
  } else if (!hasCt) {
    rawBody = await readBoundedRawBody(req, maxRequestBytes, signal, timeoutMs);
    if (hasE2eHeaders) {
      if (looksLikeJsonObject(rawBody)) {
        try { bodyObj = parseJsonBodyBuffer(rawBody); } catch { bodyObj = null; }
      }
    } else {
      bodyObj = parseJsonBodyBuffer(rawBody);
    }
  } else if (hasE2eHeaders) {
    rawBody = await readBoundedRawBody(req, maxRequestBytes, signal, timeoutMs);
  } else {
    const parsed = await readBoundedJsonBody(req, maxRequestBytes, signal, timeoutMs);
    rawBody = parsed.rawBody;
    bodyObj = parsed.json;
  }

  try {
    const { model, isEnvelopeE2e, envelopeWitness, envelopeInstance } = extractModelAndWitness(
      bodyObj, e2eHeaders, url, hasE2eHeaders,
    );
    const forwardContentType = hasCt ? rawCt : bodyObj !== null ? 'application/json' : 'application/octet-stream';
    return { rawBody, bodyObj, model, isE2e: hasE2eHeaders || isEnvelopeE2e, envelopeWitness, envelopeInstance, forwardContentType };
  } catch (err) {
    zeroize(rawBody);
    throw err;
  }
}
