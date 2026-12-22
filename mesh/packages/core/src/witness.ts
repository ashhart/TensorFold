import {
  createHash,
  createPublicKey,
  generateKeyPairSync,
  sign as cryptoSign,
  verify as cryptoVerify,
  type KeyObject,
} from 'node:crypto';

export {
  compareShadowLogits,
  validateCanonicalWitnessPath,
  verifyWitnessDocument,
  type CanonicalWitnessPath,
  type PathValidationResult,
  type ShadowLogitComparisonOptions,
  type ShadowLogitComparisonResult,
  type VerifiedWitnessDocument,
  type VerifyWitnessDocumentOptions,
  type WitnessVerificationResult,
} from './witness-verify.js';

export const WITNESS_RECEIPT_DOMAIN = 'tensorfold witness receipt v1';
export const TOPK_LOGITS_DOMAIN = 'tensorfold topk logits v1';
export const ZERO_TOPK_HEX = '0'.repeat(64);
export const WITNESS_RECEIPT_MSG_LEN = 341;

const P256_SPKI_PREFIX = Buffer.from(
  '3059301306072a8648ce3d020106082a8648ce3d030107034200',
  'hex',
);
const LOWER_HEX_RE = /^[0-9a-f]+$/;
const MAX_U64 = (1n << 64n) - 1n;

export type WitnessErrorCode = 'InvalidInput';

export class WitnessError extends Error {
  readonly code: WitnessErrorCode;
  constructor(code: WitnessErrorCode, message: string) {
    super(message);
    this.name = 'WitnessError';
    this.code = code;
  }
}

export interface WitnessKeyPair {
  readonly publicKey: KeyObject;
  readonly privateKey: KeyObject;
  readonly publicKeyBytes: Uint8Array;
  readonly publicKeyHex: string;
}

export interface WitnessReceiptFields {
  readonly witnessHex: string;
  readonly bindingHex: string;
  readonly promptTokens: number | bigint;
  readonly completionTokens: number | bigint;
  readonly topkLogitSha256: string;
  readonly instanceHex: string;
  readonly epoch: number | bigint;
  readonly emittedTokensSha256?: string;
}

export interface LogitEntry {
  readonly tokenId: number;
  readonly logit: number;
}

export function isLowerHex(value: string, expectedLength?: number): boolean {
  if (typeof value !== 'string') return false;
  if (expectedLength !== undefined && value.length !== expectedLength) return false;
  return value.length > 0 && LOWER_HEX_RE.test(value);
}

export function encodeU64LE(value: number | bigint): Uint8Array {
  const big = typeof value === 'bigint' ? value : Number.isSafeInteger(value) ? BigInt(value) : -1n;
  if (big < 0n || big > MAX_U64) throw new Error('Invalid u64 integer');
  const out = new Uint8Array(8);
  new DataView(out.buffer).setBigUint64(0, big, true);
  return out;
}

export function appendLengthPrefixedField(chunks: Uint8Array[], bytes: Uint8Array | string): void {
  const payload = typeof bytes === 'string' ? Buffer.from(bytes, 'utf8') : bytes;
  chunks.push(encodeU64LE(payload.byteLength), payload);
}

export function parseP256PublicKey(pubkeyHex: string): KeyObject {
  if (!isLowerHex(pubkeyHex, 130) || !pubkeyHex.startsWith('04')) {
    throw new Error('Invalid uncompressed SEC1 P-256 public key hex');
  }
  const raw = Buffer.from(pubkeyHex, 'hex');
  return createPublicKey({ key: Buffer.concat([P256_SPKI_PREFIX, raw]), format: 'der', type: 'spki' });
}

export function generateWitnessKeyPair(): WitnessKeyPair {
  const { publicKey, privateKey } = generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
  const spki = publicKey.export({ format: 'der', type: 'spki' });
  const raw = spki.subarray(spki.length - 65);
  if (raw.length !== 65 || raw[0] !== 0x04) throw new Error('Unexpected P-256 SPKI layout');
  const publicKeyBytes = new Uint8Array(raw);
  return { publicKey, privateKey, publicKeyBytes, publicKeyHex: Buffer.from(publicKeyBytes).toString('hex') };
}

export function hashEmittedTokens(tokens: readonly string[], tokenIds?: readonly number[]): string {
  if (!Array.isArray(tokens) || tokens.length > 0xffffffff) {
    throw new WitnessError('InvalidInput', 'Emitted tokens must be an array with length <= 0xffffffff');
  }
  const h = createHash('sha256');
  const lenBuf = Buffer.allocUnsafe(4);
  lenBuf.writeUInt32BE(tokens.length, 0);
  h.update(lenBuf);
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if (typeof token !== 'string') {
      throw new WitnessError('InvalidInput', `Emitted token at index ${i} must be a string`);
    }
    const utf8 = Buffer.from(token, 'utf8');
    if (utf8.byteLength > 0xffffffff) {
      throw new WitnessError('InvalidInput', `Emitted token at index ${i} exceeds uint32 byte length`);
    }
    lenBuf.writeUInt32BE(utf8.byteLength, 0);
    h.update(lenBuf);
    h.update(utf8);
  }
  if (tokenIds !== undefined) {
    if (!Array.isArray(tokenIds) || tokenIds.length !== tokens.length) {
      throw new WitnessError('InvalidInput', 'Emitted tokenIds must match tokens length');
    }
    h.update(Buffer.from('|ids', 'utf8'));
    lenBuf.writeUInt32BE(tokenIds.length, 0);
    h.update(lenBuf);
    for (let i = 0; i < tokenIds.length; i++) {
      const id = tokenIds[i];
      if (!Number.isInteger(id) || id < 0 || id > 0xffffffff) {
        throw new WitnessError('InvalidInput', `Invalid emitted tokenId at index ${i}`);
      }
      lenBuf.writeUInt32BE(id, 0);
      h.update(lenBuf);
    }
  }
  return h.digest('hex');
}

export function encodeReceiptMessage(fields: WitnessReceiptFields): Uint8Array {
  if (!isLowerHex(fields.witnessHex, 64)) throw new Error('Invalid witnessHex');
  if (!isLowerHex(fields.bindingHex, 64)) throw new Error('Invalid bindingHex');
  if (!isLowerHex(fields.topkLogitSha256, 64)) throw new Error('Invalid topkLogitSha256');
  if (!isLowerHex(fields.instanceHex, 32)) throw new Error('Invalid instanceHex');
  if (fields.emittedTokensSha256 !== undefined && !isLowerHex(fields.emittedTokensSha256, 64)) {
    throw new WitnessError('InvalidInput', 'Invalid emittedTokensSha256');
  }
  const parts: Uint8Array[] = [];
  appendLengthPrefixedField(parts, WITNESS_RECEIPT_DOMAIN);
  appendLengthPrefixedField(parts, fields.witnessHex);
  appendLengthPrefixedField(parts, fields.bindingHex);
  appendLengthPrefixedField(parts, encodeU64LE(fields.promptTokens));
  appendLengthPrefixedField(parts, encodeU64LE(fields.completionTokens));
  appendLengthPrefixedField(parts, fields.topkLogitSha256);
  appendLengthPrefixedField(parts, fields.instanceHex);
  appendLengthPrefixedField(parts, encodeU64LE(fields.epoch));
  const base = Buffer.concat(parts);
  if (base.byteLength !== WITNESS_RECEIPT_MSG_LEN) throw new Error('Unexpected receipt message length');
  if (fields.emittedTokensSha256 === undefined) {
    return new Uint8Array(base.buffer, base.byteOffset, base.byteLength);
  }
  const msg = Buffer.concat([base, Buffer.from(`|tokens=${fields.emittedTokensSha256}`, 'utf8')]);
  return new Uint8Array(msg.buffer, msg.byteOffset, msg.byteLength);
}

export const buildWitnessReceiptMessage = encodeReceiptMessage;

export function receiptDigest(fields: WitnessReceiptFields): Uint8Array {
  return new Uint8Array(createHash('sha256').update(encodeReceiptMessage(fields)).digest());
}

export function signWitnessReceipt(signer: WitnessKeyPair | KeyObject, fields: WitnessReceiptFields): string {
  const key = 'privateKey' in signer ? signer.privateKey : signer;
  const msg = encodeReceiptMessage(fields);
  const sig = cryptoSign('sha256', msg, { key, dsaEncoding: 'ieee-p1363' });
  if (sig.byteLength !== 64) throw new Error('Unexpected IEEE-P1363 signature length');
  return sig.toString('hex');
}

export function verifyWitnessReceipt(
  publicKeyHex: string,
  sigHex: string,
  fields: WitnessReceiptFields,
): boolean {
  try {
    if (!isLowerHex(sigHex, 128)) return false;
    const key = parseP256PublicKey(publicKeyHex);
    const msg = encodeReceiptMessage(fields);
    return cryptoVerify('sha256', msg, { key, dsaEncoding: 'ieee-p1363' }, Buffer.from(sigHex, 'hex'));
  } catch {
    return false;
  }
}

export function hashTopkLogits(steps: readonly (readonly LogitEntry[])[]): string {
  if (steps.length === 0) return ZERO_TOPK_HEX;
  const h = createHash('sha256');
  const feed = (bytes: Uint8Array | string): void => {
    const buf = typeof bytes === 'string' ? Buffer.from(bytes, 'utf8') : bytes;
    h.update(encodeU64LE(buf.byteLength));
    h.update(buf);
  };
  feed(TOPK_LOGITS_DOMAIN);
  feed(encodeU64LE(steps.length));
  const f32Buf = new ArrayBuffer(4);
  const f32View = new DataView(f32Buf);
  for (const step of steps) {
    const packed: { tokenId: number; logitBits: number }[] = [];
    for (const entry of step) {
      if (!Number.isInteger(entry.tokenId) || entry.tokenId < 0 || entry.tokenId > 0xffffffff) {
        throw new Error('Invalid tokenId in top-k logits');
      }
      const f = Math.fround(entry.logit);
      if (!Number.isFinite(f)) throw new Error('Non-finite logit in top-k logits');
      let bits = 0;
      if (f !== 0) {
        f32View.setFloat32(0, f, true);
        bits = f32View.getUint32(0, true);
      }
      packed.push({ tokenId: entry.tokenId, logitBits: bits });
    }
    packed.sort((a, b) => (a.tokenId !== b.tokenId ? a.tokenId - b.tokenId : a.logitBits - b.logitBits));
    const stepBytes = new Uint8Array(packed.length * 8);
    const view = new DataView(stepBytes.buffer);
    for (let i = 0; i < packed.length; i++) {
      view.setUint32(i * 8, packed[i]!.tokenId, true);
      view.setUint32(i * 8 + 4, packed[i]!.logitBits, true);
    }
    feed(stepBytes);
  }
  return h.digest('hex');
}
