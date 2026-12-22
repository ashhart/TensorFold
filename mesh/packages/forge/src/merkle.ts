import { createHash, timingSafeEqual } from 'node:crypto';
import { isLowerHex } from '@tensorfold/core';
import { ForgeError } from './types.js';

const LEAF_PREFIX = new Uint8Array([0x00]);
const NODE_PREFIX = new Uint8Array([0x01]);
const ROOT_PREFIX = new Uint8Array([0x02]);
const MAX_U32 = 0xffffffff;

export interface MerkleProofStep {
  readonly siblingHex: string;
  readonly position: 'left' | 'right';
}

export interface MerkleProof {
  readonly leafIndex: number;
  readonly leafHash: string;
  readonly leafCount: number;
  readonly root: string;
  readonly steps: readonly MerkleProofStep[];
}

export interface MerkleTree {
  readonly root: string;
  readonly leafHashes: readonly string[];
  readonly levels: readonly (readonly string[])[];
  getProof(leafIndex: number): MerkleProof;
}

export function hashSegmentBytes(data: Uint8Array): string {
  return createHash('sha256').update(data).digest('hex');
}

function u32be(val: number): Buffer {
  const b = Buffer.allocUnsafe(4);
  b.writeUInt32BE(val, 0);
  return b;
}

function hashLeafNode(leafIndex: number, leafHashHex: string): Buffer {
  if (!Number.isSafeInteger(leafIndex) || leafIndex < 0 || leafIndex > MAX_U32) {
    throw new ForgeError('InvalidMerkleTree', 'Leaf index out of uint32 bounds');
  }
  if (!isLowerHex(leafHashHex, 64)) {
    throw new ForgeError('InvalidMerkleTree', 'Leaf hash must be 64-char lowercase hex');
  }
  return createHash('sha256')
    .update(LEAF_PREFIX)
    .update(u32be(leafIndex))
    .update(Buffer.from(leafHashHex, 'hex'))
    .digest();
}

function hashInternalNode(left: Uint8Array, right: Uint8Array): Buffer {
  return createHash('sha256').update(NODE_PREFIX).update(left).update(right).digest();
}

function hashRootBinding(leafCount: number, treeRoot: Uint8Array): Buffer {
  return createHash('sha256')
    .update(ROOT_PREFIX)
    .update(u32be(leafCount))
    .update(treeRoot)
    .digest();
}

export function buildMerkleTree(leafHashes: readonly string[]): MerkleTree {
  if (!Array.isArray(leafHashes) || leafHashes.length === 0 || leafHashes.length > MAX_U32) {
    throw new ForgeError('InvalidMerkleTree', 'Merkle tree requires 1..4294967295 leaf hashes');
  }
  const copiedLeaves = [...leafHashes];
  let current: Buffer[] = copiedLeaves.map((h, idx) => hashLeafNode(idx, h));
  const rawLevels: Buffer[][] = [current];

  // Promote odd nodes upward without self-duplication to prevent CVE-2012-2459 malleability.
  while (current.length > 1) {
    const next: Buffer[] = [];
    for (let i = 0; i < current.length; i += 2) {
      next.push(i + 1 < current.length ? hashInternalNode(current[i]!, current[i + 1]!) : current[i]!);
    }
    rawLevels.push(next);
    current = next;
  }

  const levels: string[][] = rawLevels.map((lvl) => lvl.map((buf) => buf.toString('hex')));
  const root = hashRootBinding(copiedLeaves.length, current[0]!).toString('hex');

  return {
    root,
    leafHashes: copiedLeaves,
    levels,
    getProof(leafIndex: number): MerkleProof {
      if (!Number.isSafeInteger(leafIndex) || leafIndex < 0 || leafIndex >= copiedLeaves.length) {
        throw new ForgeError('InvalidMerkleTree', `leafIndex ${leafIndex} out of bounds`);
      }
      const steps: MerkleProofStep[] = [];
      let idx = leafIndex;
      for (let lvl = 0; lvl < levels.length - 1; lvl++) {
        const level = levels[lvl]!;
        if (idx % 2 === 0) {
          if (idx + 1 < level.length) steps.push({ siblingHex: level[idx + 1]!, position: 'right' });
        } else {
          steps.push({ siblingHex: level[idx - 1]!, position: 'left' });
        }
        idx = Math.floor(idx / 2);
      }
      return { leafIndex, leafHash: copiedLeaves[leafIndex]!, leafCount: copiedLeaves.length, root, steps };
    },
  };
}

export function computeMerkleRoot(leafHashes: readonly string[]): string {
  return buildMerkleTree(leafHashes).root;
}

export function verifyMerkleProof(proof: MerkleProof, expectedRoot?: string): boolean {
  try {
    if (!proof || typeof proof !== 'object') return false;
    if (typeof expectedRoot !== 'string' || !isLowerHex(expectedRoot, 64)) return false;
    if (!Number.isSafeInteger(proof.leafCount) || proof.leafCount < 1 || proof.leafCount > MAX_U32) return false;
    if (!Number.isSafeInteger(proof.leafIndex) || proof.leafIndex < 0 || proof.leafIndex >= proof.leafCount) {
      return false;
    }
    if (!isLowerHex(proof.leafHash, 64) || !isLowerHex(proof.root, 64)) return false;
    const expectedRootBuf = Buffer.from(expectedRoot, 'hex');
    if (!timingSafeEqual(Buffer.from(proof.root, 'hex'), expectedRootBuf)) return false;
    if (!Array.isArray(proof.steps)) return false;

    let idx = proof.leafIndex;
    let width = proof.leafCount;
    let stepCursor = 0;
    let cur: Buffer = hashLeafNode(proof.leafIndex, proof.leafHash);

    while (width > 1) {
      const hasRight = idx % 2 === 0 && idx + 1 < width;
      const hasLeft = idx % 2 === 1;
      if (hasRight || hasLeft) {
        const step = proof.steps[stepCursor++];
        if (!step || !isLowerHex(step.siblingHex, 64)) return false;
        const expectedPos = hasRight ? 'right' : 'left';
        if (step.position !== expectedPos) return false;
        const sibling = Buffer.from(step.siblingHex, 'hex');
        cur = expectedPos === 'right' ? hashInternalNode(cur, sibling) : hashInternalNode(sibling, cur);
      }
      idx = Math.floor(idx / 2);
      width = Math.ceil(width / 2);
    }
    if (stepCursor !== proof.steps.length) return false;
    const boundRoot = hashRootBinding(proof.leafCount, cur);
    return timingSafeEqual(boundRoot, expectedRootBuf);
  } catch {
    return false;
  }
}
