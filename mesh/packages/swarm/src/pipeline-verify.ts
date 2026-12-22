import { createPublicKey, timingSafeEqual } from 'node:crypto';
import {
  ZERO_TOPK_HEX,
  compareShadowLogits,
  dequantizeFramePayload,
  hashEmittedTokens,
  hashTopkLogits,
  isLowerHex,
  verifyWitnessReceipt,
  type ActivationFrame,
  type LogitEntry,
  type ShadowLogitComparisonResult,
  type WitnessReceiptFields,
} from '@tensorfold/core';
import type { SwarmPeerDescriptor } from './placement.js';
import { hasValidOptionalEmittedTokenIds, isVerifiedLastPositionNearTie } from './pipeline-near-tie.js';
import type { HopOutputComparisonResult } from './pipeline-types.js';
import type { HopResult } from './transport.js';

export { parseStageStateHeader } from './transport-headers.js';
export { decodeAndValidateHopFrame, encodeTensorToFrame, reencodeFrameForDtype, type ExpectedHopFrameMeta } from './pipeline-failover.js';

export interface WitnessCheckOutcome {
  readonly checked: boolean;
  readonly valid: boolean;
  readonly witnessViolation?: boolean;
  readonly reason?: string;
}

function extractP256PubkeyHexFromPem(pem: string): string | null {
  try {
    const key = createPublicKey(pem);
    if (key.asymmetricKeyType !== 'ec' || key.asymmetricKeyDetails?.namedCurve !== 'prime256v1') {
      return null;
    }
    const spki = key.export({ format: 'der', type: 'spki' });
    const raw = spki.subarray(spki.length - 65);
    if (raw.length !== 65 || raw[0] !== 0x04) return null;
    return Buffer.from(raw).toString('hex');
  } catch {
    return null;
  }
}

export function buildHopWitnessFields(
  decodedFrame: ActivationFrame,
  result: HopResult,
  authoritativePromptTokens: number,
  authoritativeCompletionTokens: number,
): WitnessReceiptFields | null {
  if (!result.witnessDigestHex || !isLowerHex(result.witnessDigestHex, 64)) return null;
  if (!result.instanceHex || !isLowerHex(result.instanceHex, 32)) return null;
  if (result.epoch === undefined || !Number.isSafeInteger(result.epoch) || result.epoch < 0) return null;
  if (!Number.isSafeInteger(authoritativePromptTokens) || authoritativePromptTokens < 0) return null;
  if (!Number.isSafeInteger(authoritativeCompletionTokens) || authoritativeCompletionTokens < 0) return null;
  if (result.promptTokens !== undefined && result.promptTokens !== authoritativePromptTokens) return null;
  if (result.completionTokens !== undefined && result.completionTokens !== authoritativeCompletionTokens) return null;
  const bindingHex = Buffer.from(decodedFrame.frameSha256).toString('hex');
  const topkLogitSha256 =
    result.topkLogits && result.topkLogits.length > 0 ? hashTopkLogits([result.topkLogits]) : ZERO_TOPK_HEX;
  let emittedTokensSha256: string | undefined;
  if (result.emittedTokens === undefined && result.emittedTokenIds !== undefined) return null;
  if (result.emittedTokens !== undefined) {
    try {
      emittedTokensSha256 = hashEmittedTokens(result.emittedTokens, result.emittedTokenIds);
    } catch {
      return null;
    }
  }
  return {
    witnessHex: result.witnessDigestHex,
    bindingHex,
    promptTokens: authoritativePromptTokens,
    completionTokens: authoritativeCompletionTokens,
    topkLogitSha256,
    instanceHex: result.instanceHex,
    epoch: result.epoch,
    ...(emittedTokensSha256 !== undefined ? { emittedTokensSha256 } : {}),
  };
}

export function verifyHopWitness(
  peer: SwarmPeerDescriptor,
  decodedFrame: ActivationFrame,
  result: HopResult,
  authoritativePromptTokens: number,
  requireReceipt: boolean,
): WitnessCheckOutcome {
  const authoritativeCompletionTokens = result.emittedTokens?.length ?? 0;
  const pinnedPeer = peer.expectedWitnessDigestHex !== undefined || peer.witnessPublicKeyPem !== undefined;
  const effectiveRequireReceipt = requireReceipt || pinnedPeer;
  const isViolation = result.witnessReceiptHex !== undefined || effectiveRequireReceipt;

  if (authoritativeCompletionTokens > decodedFrame.seqLen) {
    return { checked: isViolation, valid: false, witnessViolation: isViolation, reason: 'Peer emitted more tokens than wave seqLen' };
  }
  if (result.promptTokens !== undefined && result.promptTokens !== authoritativePromptTokens) {
    return { checked: isViolation, valid: false, witnessViolation: isViolation, reason: 'Peer reported promptTokens disagrees with coordinator' };
  }
  if (result.completionTokens !== undefined && result.completionTokens !== authoritativeCompletionTokens) {
    return { checked: isViolation, valid: false, witnessViolation: isViolation, reason: 'Peer reported completionTokens disagrees with coordinator' };
  }
  if (!hasValidOptionalEmittedTokenIds(result.emittedTokens, result.emittedTokenIds)) {
    return { checked: isViolation, valid: false, witnessViolation: isViolation, reason: 'Peer emittedTokenIds metadata is invalid' };
  }

  if (peer.expectedWitnessDigestHex !== undefined) {
    if (
      !isLowerHex(peer.expectedWitnessDigestHex, 64) ||
      !result.witnessDigestHex ||
      !isLowerHex(result.witnessDigestHex, 64)
    ) {
      return { checked: true, valid: false, witnessViolation: true, reason: 'Missing or invalid witness digest for pinned peer' };
    }
    const expectedBuf = Buffer.from(peer.expectedWitnessDigestHex, 'hex');
    const actualBuf = Buffer.from(result.witnessDigestHex, 'hex');
    if (expectedBuf.byteLength !== actualBuf.byteLength || !timingSafeEqual(expectedBuf, actualBuf)) {
      return { checked: true, valid: false, witnessViolation: true, reason: 'Witness digest mismatch against expectedWitnessDigestHex' };
    }
  }
  if (result.witnessReceiptHex === undefined) {
    return effectiveRequireReceipt
      ? { checked: true, valid: false, witnessViolation: true, reason: 'Missing required P-256 witness receipt' }
      : { checked: false, valid: true };
  }
  const fields = buildHopWitnessFields(decodedFrame, result, authoritativePromptTokens, authoritativeCompletionTokens);
  if (!fields) {
    return { checked: true, valid: false, witnessViolation: true, reason: 'Incomplete or mismatched witness receipt metadata' };
  }
  let verifyPubkeyHex = peer.signingPubkeyHex;
  if (peer.witnessPublicKeyPem !== undefined) {
    const pemHex = extractP256PubkeyHexFromPem(peer.witnessPublicKeyPem);
    if (pemHex === null) {
      return { checked: true, valid: false, witnessViolation: true, reason: 'Invalid pinned witnessPublicKeyPem' };
    }
    verifyPubkeyHex = pemHex;
  }
  const ok = verifyWitnessReceipt(verifyPubkeyHex, result.witnessReceiptHex, fields);
  return ok
    ? { checked: true, valid: true }
    : { checked: true, valid: false, witnessViolation: true, reason: 'Invalid P-256 witness receipt signature' };
}

function packSortedTopk(entries: readonly LogitEntry[]): Array<{ tokenId: number; logit: number; logitBits: number }> | null {
  const f32Buf = new ArrayBuffer(4);
  const f32View = new DataView(f32Buf);
  const packed: Array<{ tokenId: number; logit: number; logitBits: number }> = [];
  for (const e of entries) {
    if (!Number.isInteger(e.tokenId) || e.tokenId < 0 || e.tokenId > 0xffffffff) return null;
    const f = Math.fround(e.logit);
    if (!Number.isFinite(f)) return null;
    let logitBits = 0;
    if (f !== 0) {
      f32View.setFloat32(0, f, true);
      logitBits = f32View.getUint32(0, true);
    }
    packed.push({ tokenId: e.tokenId, logit: f === 0 ? 0 : f, logitBits });
  }
  packed.sort((a, b) => (a.tokenId !== b.tokenId ? a.tokenId - b.tokenId : a.logitBits - b.logitBits));
  return packed;
}

export function compareTopkEntries(
  primary: readonly LogitEntry[],
  shadow: readonly LogitEntry[],
  minCosineSimilarity: number,
  maxAbsDiff: number,
): ShadowLogitComparisonResult {
  if (primary.length === 0 || primary.length !== shadow.length) {
    return { passed: false, cosineSimilarity: Number.NaN, maxAbsDiff: Infinity, elementCount: 0, reason: 'Shadow top-k length mismatch' };
  }
  const pSorted = packSortedTopk(primary);
  const sSorted = packSortedTopk(shadow);
  if (!pSorted || !sSorted) {
    return { passed: false, cosineSimilarity: Number.NaN, maxAbsDiff: Infinity, elementCount: primary.length, reason: 'Invalid or non-finite top-k entry' };
  }
  const pVec = new Float32Array(pSorted.length);
  const sVec = new Float32Array(sSorted.length);
  for (let i = 0; i < pSorted.length; i++) {
    if (pSorted[i]!.tokenId !== sSorted[i]!.tokenId) {
      return { passed: false, cosineSimilarity: 0, maxAbsDiff: Infinity, elementCount: pSorted.length, reason: 'Shadow top-k tokenId mismatch' };
    }
    pVec[i] = pSorted[i]!.logit;
    sVec[i] = sSorted[i]!.logit;
  }
  return compareShadowLogits(pVec, sVec, { minCosineSimilarity, maxAbsDiff });
}

export function compareHopOutputs(
  primaryFrame: ActivationFrame,
  primaryResult: HopResult,
  shadowFrame: ActivationFrame,
  shadowResult: HopResult,
  minCosineSimilarity: number,
  maxAbsDiff: number,
): HopOutputComparisonResult {
  const actComparison = compareShadowLogits(
    dequantizeFramePayload(primaryFrame), dequantizeFramePayload(shadowFrame), { minCosineSimilarity, maxAbsDiff },
  );
  if (!actComparison.passed) return actComparison;
  let finalComparison = actComparison;
  if (primaryResult.topkLogits || shadowResult.topkLogits) {
    if (!primaryResult.topkLogits || !shadowResult.topkLogits) {
      return { passed: false, cosineSimilarity: 0, maxAbsDiff: Infinity, elementCount: 0, reason: 'Missing shadow top-k logits' };
    }
    finalComparison = compareTopkEntries(primaryResult.topkLogits, shadowResult.topkLogits, minCosineSimilarity, maxAbsDiff);
    if (!finalComparison.passed) return finalComparison;
  }
  if (
    !hasValidOptionalEmittedTokenIds(primaryResult.emittedTokens, primaryResult.emittedTokenIds) ||
    !hasValidOptionalEmittedTokenIds(shadowResult.emittedTokens, shadowResult.emittedTokenIds)
  ) {
    return {
      passed: false,
      cosineSimilarity: finalComparison.cosineSimilarity,
      maxAbsDiff: finalComparison.maxAbsDiff,
      elementCount: finalComparison.elementCount,
      reason: 'Shadow emitted token mismatch',
      nearTie: false,
    };
  }
  if (primaryResult.emittedTokens !== undefined || shadowResult.emittedTokens !== undefined) {
    const a = primaryResult.emittedTokens;
    const b = shadowResult.emittedTokens;
    const aIds = primaryResult.emittedTokenIds;
    const bIds = shadowResult.emittedTokenIds;
    const tokensDiffer = !a || !b || a.length !== b.length || a.some((tok, i) => tok !== b[i]);
    const idsDiffer = aIds !== undefined && bIds !== undefined && (aIds.length !== bIds.length || aIds.some((id, i) => id !== bIds[i]));
    if (tokensDiffer || idsDiffer) {
      const nearTie = isVerifiedLastPositionNearTie(primaryResult, shadowResult, maxAbsDiff);
      return {
        passed: false,
        cosineSimilarity: finalComparison.cosineSimilarity,
        maxAbsDiff: finalComparison.maxAbsDiff,
        elementCount: finalComparison.elementCount,
        reason: nearTie ? 'Shadow emitted token near-tie' : 'Shadow emitted token mismatch',
        nearTie,
      };
    }
  }
  return finalComparison;
}
