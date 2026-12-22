import { ForgeError } from './types.js';

const MASK64 = 0xffffffffffffffffn;
const KECCAK_RATE = 136;

const RC: readonly bigint[] = [
  0x0000000000000001n, 0x0000000000008082n, 0x800000000000808an, 0x8000000080008000n,
  0x000000000000808bn, 0x0000000080000001n, 0x8000000080008081n, 0x8000000000008009n,
  0x000000000000008an, 0x0000000000000088n, 0x0000000080008009n, 0x000000008000000an,
  0x000000008000808bn, 0x800000000000008bn, 0x8000000000008089n, 0x8000000000008003n,
  0x8000000000008002n, 0x8000000000000080n, 0x000000000000800an, 0x800000008000000an,
  0x8000000080008081n, 0x8000000000008080n, 0x0000000080000001n, 0x8000000080008008n,
];
const PI_LANES = [10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1];
const RHO_BITS = [
  1n, 3n, 6n, 10n, 15n, 21n, 28n, 36n, 45n, 55n, 2n, 14n,
  27n, 41n, 56n, 8n, 25n, 43n, 62n, 18n, 39n, 61n, 20n, 44n,
];

function rotl64(x: bigint, n: bigint): bigint {
  return ((x << n) | (x >> (64n - n))) & MASK64;
}

const KECCAK_C = new BigUint64Array(5);
const KECCAK_B = new BigUint64Array(5);

// Original Keccak-f[1600] sponge for Ethereum keccak256 (0x01 pad, not NIST SHA3 0x06).
function keccakF1600(s: BigUint64Array): void {
  const c = KECCAK_C;
  const b = KECCAK_B;
  for (let round = 0; round < 24; round++) {
    for (let x = 0; x < 5; x++) {
      c[x] = s[x]! ^ s[x + 5]! ^ s[x + 10]! ^ s[x + 15]! ^ s[x + 20]!;
    }
    for (let x = 0; x < 5; x++) {
      const d = c[(x + 4) % 5]! ^ rotl64(c[(x + 1) % 5]!, 1n);
      for (let y = 0; y < 25; y += 5) s[x + y] = s[x + y]! ^ d;
    }
    let cur = s[1]!;
    for (let i = 0; i < 24; i++) {
      const j = PI_LANES[i]!;
      const tmp = s[j]!;
      s[j] = rotl64(cur, RHO_BITS[i]!);
      cur = tmp;
    }
    for (let y = 0; y < 25; y += 5) {
      for (let x = 0; x < 5; x++) b[x] = s[y + x]!;
      for (let x = 0; x < 5; x++) {
        s[y + x] = b[x]! ^ ((~b[(x + 1) % 5]! & MASK64) & b[(x + 2) % 5]!);
      }
    }
    s[0] = s[0]! ^ RC[round]!;
  }
}

function absorbBlock(state: BigUint64Array, block: Uint8Array, offset: number): void {
  const view = new DataView(block.buffer, block.byteOffset + offset, KECCAK_RATE);
  for (let i = 0; i < 17; i++) state[i] = state[i]! ^ view.getBigUint64(i * 8, true);
  keccakF1600(state);
}

export function keccak256(data: Uint8Array | string): Uint8Array {
  const input = typeof data === 'string' ? Buffer.from(data, 'utf8') : data;
  if (!(input instanceof Uint8Array)) throw new ForgeError('InvalidInput', 'keccak256 expects Uint8Array or string');
  const state = new BigUint64Array(25);
  const tail = new Uint8Array(KECCAK_RATE);
  try {
    let off = 0;
    while (off + KECCAK_RATE <= input.byteLength) {
      absorbBlock(state, input, off);
      off += KECCAK_RATE;
    }
    const rem = input.byteLength - off;
    tail.set(input.subarray(off), 0);
    tail[rem] = tail[rem]! ^ 0x01;
    tail[KECCAK_RATE - 1] = tail[KECCAK_RATE - 1]! ^ 0x80;
    absorbBlock(state, tail, 0);

    const out = new Uint8Array(32);
    const outView = new DataView(out.buffer);
    for (let i = 0; i < 4; i++) outView.setBigUint64(i * 8, state[i]!, true);
    return out;
  } finally {
    state.fill(0n);
    tail.fill(0);
    KECCAK_C.fill(0n);
    KECCAK_B.fill(0n);
  }
}

export function keccak256Hex(data: Uint8Array | string): string {
  return `0x${Buffer.from(keccak256(data)).toString('hex')}`;
}
