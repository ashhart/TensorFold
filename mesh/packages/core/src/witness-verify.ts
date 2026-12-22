import { isTensorFoldBackend, type TensorFoldBackend } from './capabilities.js';
import { isLowerHex, parseP256PublicKey } from './witness.js';

const MODEL_SEG_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
const PARALLEL_SEG_RE = /^(?:tp[1-9]\d*|pp[1-9]\d*|tp[1-9]\d*[-_x]pp[1-9]\d*|pp[1-9]\d*[-_x]tp[1-9]\d*)$/;
const QUANT_SEG_RE = /^[a-z0-9][a-z0-9._-]{0,31}$/;
const MODALITY_SET = new Set(['text', 'vision', 'audio', 'multimodal', 'embedding', 'vl', 'speech']);

export interface CanonicalWitnessPath {
  readonly model: string;
  readonly backend: TensorFoldBackend;
  readonly parallelism: string;
  readonly quant: string;
  readonly modality: string;
}

export type PathValidationResult =
  | { readonly valid: true; readonly parts: CanonicalWitnessPath }
  | { readonly valid: false; readonly reason: string };

export interface VerifiedWitnessDocument {
  readonly schema: number;
  readonly confidential: boolean;
  readonly witness: string;
  readonly content: string;
  readonly instance: string;
  readonly epoch: number;
  readonly path: string;
  readonly parsedPath: CanonicalWitnessPath;
  readonly signing_pubkey: string;
  readonly files_changed: false;
  readonly components?: {
    readonly engine: string;
    readonly binary: string;
    readonly text: string;
    readonly preparation: string;
    readonly environment: string;
  };
}

export type WitnessVerificationResult =
  | { readonly ok: true; readonly witness: VerifiedWitnessDocument }
  | { readonly ok: false; readonly reason: string };

export interface VerifyWitnessDocumentOptions {
  readonly requireConfidential?: boolean;
  readonly expectedWitness?: string;
  readonly requireKnownState?: boolean;
}

export interface ShadowLogitComparisonOptions {
  readonly minCosineSimilarity?: number;
  readonly maxAbsDiff?: number;
}

export interface ShadowLogitComparisonResult {
  readonly passed: boolean;
  readonly cosineSimilarity: number;
  readonly maxAbsDiff: number;
  readonly elementCount: number;
  readonly reason?: string;
}

export function validateCanonicalWitnessPath(path: string): PathValidationResult {
  if (typeof path !== 'string' || path.length === 0 || path.length > 160 || path.includes('..')) {
    return { valid: false, reason: 'Invalid witness path length or traversal' };
  }
  const segs = path.split('/');
  if (segs.length !== 5) return { valid: false, reason: 'Witness path must have exactly 5 segments' };
  const [model, backend, parallelism, quant, modality] = segs as [string, string, string, string, string];
  if (!MODEL_SEG_RE.test(model)) return { valid: false, reason: 'Invalid model segment' };
  if (!isTensorFoldBackend(backend)) return { valid: false, reason: `Unsupported backend: ${backend}` };
  if (!PARALLEL_SEG_RE.test(parallelism)) return { valid: false, reason: 'Invalid tp_or_pp segment' };
  if (!QUANT_SEG_RE.test(quant)) return { valid: false, reason: 'Invalid quant segment' };
  if (!MODALITY_SET.has(modality)) return { valid: false, reason: `Invalid modality: ${modality}` };
  return { valid: true, parts: { model, backend, parallelism, quant, modality } };
}

function parseComponents(raw: unknown): VerifiedWitnessDocument['components'] | string {
  if (raw === undefined) return undefined;
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return 'Invalid witness components';
  const c = raw as Record<string, unknown>;
  for (const k of ['engine', 'binary', 'text', 'preparation', 'environment'] as const) {
    if (!Object.hasOwn(c, k) || typeof c[k] !== 'string' || !isLowerHex(c[k] as string, 64)) {
      return `Invalid component SHA-256: ${k}`;
    }
  }
  return {
    engine: c.engine as string,
    binary: c.binary as string,
    text: c.text as string,
    preparation: c.preparation as string,
    environment: c.environment as string,
  };
}

export function verifyWitnessDocument(
  doc: unknown,
  opts: VerifyWitnessDocumentOptions = {},
): WitnessVerificationResult {
  const fail = (reason: string): WitnessVerificationResult => ({ ok: false, reason });
  if (doc === null || typeof doc !== 'object' || Array.isArray(doc)) return fail('Witness must be an object');
  const o = doc as Record<string, unknown>;
  const get = (k: string): unknown => (Object.hasOwn(o, k) ? o[k] : undefined);
  if (Object.hasOwn(o, 'files_changed') && o.files_changed !== false) return fail('files_changed');
  if (get('reason') === 'files_changed') return fail('files_changed');
  const state = get('state');
  if (state !== undefined && state !== 'known') {
    return fail(`Witness state is not known: ${String(get('reason') ?? state)}`);
  }
  if ((opts.requireKnownState ?? true) && state !== 'known') {
    return fail('Witness state must be known');
  }
  const confRaw = get('confidential');
  const confObj =
    confRaw !== null && typeof confRaw === 'object' && !Array.isArray(confRaw)
      ? (confRaw as Record<string, unknown>)
      : null;
  const confEnabledOk =
    confObj !== null &&
    (!('enabled' in confObj) || (Object.hasOwn(confObj, 'enabled') && confObj.enabled === true));
  const isConfObj =
    confObj !== null &&
    confEnabledOk &&
    Object.hasOwn(confObj, 'keep_seconds') &&
    Number.isSafeInteger(confObj.keep_seconds) &&
    (confObj.keep_seconds as number) >= 0;
  const confidential = confRaw === true || isConfObj;
  if ((opts.requireConfidential ?? true) && !confidential) return fail('Confidential mode required');
  const witness = get('witness');
  const content = get('content');
  const instance = get('instance');
  const epoch = get('epoch');
  const path = get('path');
  const pubkey = get('signing_pubkey');
  if (typeof witness !== 'string' || !isLowerHex(witness, 64)) return fail('Invalid witness SHA-256');
  if (opts.expectedWitness !== undefined && witness !== opts.expectedWitness) return fail('Witness digest mismatch');
  if (typeof content !== 'string' || !isLowerHex(content, 64)) return fail('Invalid content SHA-256');
  if (typeof instance !== 'string' || !isLowerHex(instance, 32)) return fail('Invalid instance hex');
  if (typeof epoch !== 'number' || !Number.isSafeInteger(epoch) || epoch < 0) return fail('Invalid epoch');
  if (typeof path !== 'string') return fail('Missing witness path');
  const parsedPath = validateCanonicalWitnessPath(path);
  if (!parsedPath.valid) return fail(parsedPath.reason);
  if (typeof pubkey !== 'string') return fail('Missing signing_pubkey');
  try { parseP256PublicKey(pubkey); } catch { return fail('Invalid P-256 signing_pubkey'); }
  const comps = parseComponents(get('components'));
  if (typeof comps === 'string') return fail(comps);
  const rawSchema = get('schema');
  let schema = 1;
  if (rawSchema !== undefined) {
    if (typeof rawSchema !== 'number' || !Number.isSafeInteger(rawSchema) || rawSchema < 1 || rawSchema > 1_000_000) {
      return fail('Invalid witness schema');
    }
    schema = rawSchema;
  }
  return {
    ok: true,
    witness: {
      schema, confidential, witness, content, instance, epoch, path,
      parsedPath: parsedPath.parts, signing_pubkey: pubkey, files_changed: false, components: comps,
    },
  };
}

export function compareShadowLogits(
  primary: Float32Array | readonly number[],
  shadow: Float32Array | readonly number[],
  opts: ShadowLogitComparisonOptions = {},
): ShadowLogitComparisonResult {
  const minCos = opts.minCosineSimilarity ?? 0.999;
  const maxDiffLimit = opts.maxAbsDiff ?? 0.05;
  if (!Number.isFinite(minCos) || minCos < -1 || minCos > 1 || !Number.isFinite(maxDiffLimit) || maxDiffLimit < 0) {
    return { passed: false, cosineSimilarity: Number.NaN, maxAbsDiff: Infinity, elementCount: 0, reason: 'Invalid thresholds' };
  }
  if (primary.length === 0 || primary.length !== shadow.length) {
    return { passed: false, cosineSimilarity: Number.NaN, maxAbsDiff: Infinity, elementCount: 0, reason: 'Length mismatch or empty' };
  }
  let dot = 0, normP = 0, normS = 0, maxAbsDiff = 0;
  for (let i = 0; i < primary.length; i++) {
    const p = primary[i]!;
    const s = shadow[i]!;
    if (!Number.isFinite(p) || !Number.isFinite(s)) {
      return { passed: false, cosineSimilarity: Number.NaN, maxAbsDiff: Infinity, elementCount: primary.length, reason: 'Non-finite logit' };
    }
    dot += p * s;
    normP += p * p;
    normS += s * s;
    const d = Math.abs(p - s);
    if (d > maxAbsDiff) maxAbsDiff = d;
  }
  const cosineSimilarity =
    normP === 0 && normS === 0 ? 1 : normP === 0 || normS === 0 ? 0 : Math.max(-1, Math.min(1, dot / (Math.sqrt(normP) * Math.sqrt(normS))));
  const passed = cosineSimilarity >= minCos && maxAbsDiff <= maxDiffLimit;
  return {
    passed,
    cosineSimilarity,
    maxAbsDiff,
    elementCount: primary.length,
    reason: passed ? undefined : 'Shadow logit divergence exceeds threshold',
  };
}
