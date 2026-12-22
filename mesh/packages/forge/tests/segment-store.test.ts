import * as assert from 'node:assert/strict';
import * as http from 'node:http';
import { describe, it } from 'node:test';
import {
  ForgeError,
  MerkleSegmentStore,
  buildMerkleTree,
  computeMerkleRoot,
  hashSegmentBytes,
  verifyMerkleProof,
  type PeerSegmentFetcher,
} from '../src/index.js';
import { fetchOriginSegmentRange, raceWithAbort } from '../src/segment-http.js';

function makeSegments(count: number, segSize: number, lastSize = segSize): {
  full: Uint8Array;
  segments: Uint8Array[];
  leafHashes: string[];
} {
  const segments: Uint8Array[] = [];
  const leafHashes: string[] = [];
  let total = 0;
  for (let i = 0; i < count; i++) {
    const len = i === count - 1 ? lastSize : segSize;
    const seg = new Uint8Array(len);
    for (let j = 0; j < len; j++) seg[j] = (i * 31 + j * 17 + 7) & 0xff;
    segments.push(seg);
    leafHashes.push(hashSegmentBytes(seg));
    total += len;
  }
  const full = new Uint8Array(total);
  let pos = 0;
  for (const s of segments) {
    full.set(s, pos);
    pos += s.byteLength;
  }
  return { full, segments, leafHashes };
}

describe('Merkle tree construction and verification', () => {
  it('builds deterministic trees and verifies every proof for leaf counts 1..13', () => {
    for (const n of [1, 2, 3, 4, 5, 7, 8, 13]) {
      const { leafHashes } = makeSegments(n, 32);
      const tree = buildMerkleTree(leafHashes);
      assert.equal(tree.root, computeMerkleRoot(leafHashes));
      for (let i = 0; i < n; i++) {
        const proof = tree.getProof(i);
        assert.equal(verifyMerkleProof(proof, tree.root), true);
        assert.equal(verifyMerkleProof({ ...proof, leafHash: '0'.repeat(64) }, tree.root), false);
      }
    }
  });

  it('prevents CVE-2012-2459 odd-leaf duplication malleability, index/count spoofing, and fails closed without expectedRoot', () => {
    const { leafHashes } = makeSegments(3, 16);
    const tree3 = buildMerkleTree(leafHashes);
    const root3 = tree3.root;
    const root4Dup = computeMerkleRoot([...leafHashes, leafHashes[2]!]);
    assert.notEqual(root3, root4Dup);
    assert.throws(() => buildMerkleTree([]), (e: unknown) => e instanceof ForgeError && e.code === 'InvalidMerkleTree');

    // Spoofing leafIndex=1 / leafCount=2 against odd-leaf 3-leaf tree root MUST fail.
    const proof2 = tree3.getProof(2);
    assert.equal(verifyMerkleProof(proof2, root3), true);
    assert.equal(verifyMerkleProof({ ...proof2, leafIndex: 1, leafCount: 2 }, root3), false);
    assert.equal(verifyMerkleProof({ ...proof2, leafIndex: 0 }, root3), false);

    // Omitting expectedRoot MUST fail closed.
    assert.equal(verifyMerkleProof(proof2), false);
    assert.equal(verifyMerkleProof(proof2, 'not-hex'), false);
  });
});

describe('MerkleSegmentStore P2P-first caching, LRU zeroization, and SSRF-guarded HTTP fallback', () => {
  it('resolves only overlapping segments, rejects bad peer data, and falls through to honest peer', async () => {
    const { full, segments, leafHashes } = makeSegments(5, 64, 40);
    const root = computeMerkleRoot(leafHashes);
    const store = new MerkleSegmentStore({ segmentBytes: 64, maxCacheBytes: 256, zeroizeOnEvict: true });

    const requested: number[] = [];
    const badPeer: PeerSegmentFetcher = async (idx) => {
      requested.push(idx);
      const corrupt = segments[idx]!.slice();
      corrupt[0] = corrupt[0]! ^ 0xff;
      return corrupt;
    };
    const goodPeer: PeerSegmentFetcher = async (idx) => segments[idx]!.slice();

    // Byte range [100, 180) overlaps only segments 1 (64..128) and 2 (128..192).
    const got = await store.fetchByteRange({
      totalBytes: full.byteLength,
      offset: 100,
      length: 80,
      expectedLeafHashes: leafHashes,
      expectedMerkleRoot: root,
      peerFetchers: [badPeer, goodPeer],
    });
    assert.deepEqual(got, full.subarray(100, 180));
    assert.deepEqual(requested, [1, 2]);
    assert.equal(store.cachedSegmentCount, 2);
    assert.equal(store.has(leafHashes[0]!), false);
    assert.equal(store.has(leafHashes[1]!), true);
    assert.equal(store.has(leafHashes[2]!), true);

    // Second read within segment 1 hits local cache without invoking any peer.
    let peerHits = 0;
    const cachedSlice = await store.fetchByteRange({
      totalBytes: full.byteLength,
      offset: 70,
      length: 20,
      expectedLeafHashes: leafHashes,
      peerFetchers: [async () => { peerHits++; return null; }],
    });
    assert.deepEqual(cachedSlice, full.subarray(70, 90));
    assert.equal(peerHits, 0);
  });

  it('enforces maxCacheBytes with deterministic LRU eviction and zeroizes evicted buffers', async () => {
    const { full, segments, leafHashes } = makeSegments(3, 64);
    const store = new MerkleSegmentStore({ segmentBytes: 64, maxCacheBytes: 128, zeroizeOnEvict: true });
    const fetcher: PeerSegmentFetcher = async (idx) => segments[idx]!.slice();

    await store.fetchByteRange({ totalBytes: full.byteLength, offset: 0, length: 10, expectedLeafHashes: leafHashes, peerFetchers: [fetcher] });
    await store.fetchByteRange({ totalBytes: full.byteLength, offset: 64, length: 10, expectedLeafHashes: leafHashes, peerFetchers: [fetcher] });
    assert.equal(store.cacheBytes, 128);

    // Access seg 0 so seg 1 becomes LRU.
    await store.fetchByteRange({ totalBytes: full.byteLength, offset: 0, length: 10, expectedLeafHashes: leafHashes, peerFetchers: [] });
    // Access internal cached ref for seg 1 to prove zeroization on eviction.
    const internalMap = (store as unknown as { cache: Map<string, Uint8Array> }).cache;
    const seg1Buf = internalMap.get(leafHashes[1]!)!;
    assert.ok(seg1Buf.some((b) => b !== 0));

    // Fetching seg 2 evicts seg 1 (LRU), keeping seg 0 and seg 2.
    await store.fetchByteRange({ totalBytes: full.byteLength, offset: 128, length: 10, expectedLeafHashes: leafHashes, peerFetchers: [fetcher] });
    assert.equal(store.cacheBytes, 128);
    assert.equal(store.has(leafHashes[0]!), true);
    assert.equal(store.has(leafHashes[1]!), false);
    assert.equal(store.has(leafHashes[2]!), true);
    assert.ok(seg1Buf.every((b) => b === 0), 'Evicted segment buffer must be zeroized');
  });

  it('blocks private, loopback, metadata, CGNAT, and DNS-rebound origins without ever calling fetch', async () => {
    const { full, leafHashes } = makeSegments(2, 64);
    let fetchCalls = 0;
    const forbiddenFetch: typeof globalThis.fetch = async () => {
      fetchCalls++;
      throw new Error('unexpected fetch call');
    };

    const origFetch = globalThis.fetch;
    globalThis.fetch = forbiddenFetch;
    try {
      const store = new MerkleSegmentStore({
        segmentBytes: 64,
        lookup: async (host) => {
          if (host === 'rebind.example.com') return [{ address: '192.168.1.50', family: 4 }];
          return [{ address: '10.0.0.1', family: 4 }];
        },
      });

      for (const badUrl of [
        'http://127.0.0.1/weights.bin',
        'http://127.1/weights.bin',
        'http://0x7f000001/weights.bin',
        'http://localhost/weights.bin',
        'http://169.254.169.254/latest/meta-data',
        'http://10.0.0.5/weights.bin',
        'http://100.64.0.1/weights.bin',
        'http://[::1]/weights.bin',
        'http://[::ffff:127.0.0.1]/weights.bin',
        'http://[fc00::1]/weights.bin',
        'https://rebind.example.com/weights.bin',
      ]) {
        await assert.rejects(
          () => store.fetchByteRange({
            totalBytes: full.byteLength,
            offset: 0,
            length: 16,
            expectedLeafHashes: leafHashes,
            peerFetchers: [],
            originUrl: badUrl,
          }),
          (e: unknown) =>
            e instanceof ForgeError &&
            e.code === 'BlockedOrigin' &&
            e.message === 'Origin address blocked by egress policy' &&
            !e.message.includes('192.168') &&
            !e.message.includes('10.0.0') &&
            !e.message.includes('rebind.example.com'),
        );
      }

      await assert.rejects(
        () => store.fetchByteRange({
          totalBytes: full.byteLength,
          offset: 0,
          length: 16,
          expectedLeafHashes: leafHashes,
          peerFetchers: [],
          originUrl: 'https://user:secret@cdn.example.com/weights.bin',
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidOriginUrl',
      );
      assert.equal(fetchCalls, 0);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('fetches verified HTTP Range fallback with redirect:error, credentials:omit, and non-blocking oversize cancel', async () => {
    const { full, segments, leafHashes } = makeSegments(2, 64, 48);
    let seenInit: RequestInit | undefined;
    const store = new MerkleSegmentStore({
      segmentBytes: 64,
      lookup: async () => [{ address: '93.184.216.34', family: 4 }],
      fetchImpl: async (_url, init) => {
        seenInit = init;
        const headers = init?.headers as Record<string, string>;
        const range = headers.range;
        const segIdx = range === 'bytes=0-63' ? 0 : 1;
        const body = segments[segIdx]!;
        const start = segIdx * 64;
        const end = start + body.byteLength - 1;
        return new Response(body, {
          status: 206,
          headers: {
            'content-range': `bytes ${start}-${end}/${full.byteLength}`,
            'content-length': String(body.byteLength),
          },
        });
      },
    });

    const data = await store.fetchByteRange({
      totalBytes: full.byteLength,
      offset: 50,
      length: 30,
      expectedLeafHashes: leafHashes,
      peerFetchers: [],
      originUrl: 'https://weights.example.com/model.safetensors',
    });
    assert.deepEqual(data, full.subarray(50, 80));
    assert.equal(seenInit?.redirect, 'error');
    assert.equal(seenInit?.credentials, 'omit');

    // Oversize stream with a never-settling cancel() promise must fail immediately without stalling.
    let cancelCalls = 0;
    const oversizeStore = new MerkleSegmentStore({
      segmentBytes: 64,
      timeoutMs: 5_000,
      lookup: async () => [{ address: '93.184.216.34', family: 4 }],
      fetchImpl: async () => {
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(new Uint8Array(40));
            controller.enqueue(new Uint8Array(40)); // total 80 > 64
          },
          cancel() {
            cancelCalls++;
            return new Promise(() => {}); // intentionally never settles
          },
        });
        return new Response(stream, {
          status: 206,
          headers: { 'content-range': `bytes 0-63/${full.byteLength}` },
        });
      },
    });

    const started = Date.now();
    await assert.rejects(
      () => oversizeStore.fetchByteRange({
        totalBytes: full.byteLength,
        offset: 0,
        length: 16,
        expectedLeafHashes: leafHashes,
        peerFetchers: [],
        originUrl: 'https://weights.example.com/oversize.bin',
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'ResponseTooLarge',
    );
    assert.ok(Date.now() - started < 1_000, 'Oversize rejection must not wait for cancel() or timeout');
    assert.equal(cancelCalls, 1);

    // Corrupted origin segment SHA-256 is rejected and never cached
    const corruptStore = new MerkleSegmentStore({
      segmentBytes: 64,
      lookup: async () => [{ address: '93.184.216.34', family: 4 }],
      fetchImpl: async () => new Response(new Uint8Array(64).fill(0xaa), {
        status: 206,
        headers: { 'content-range': `bytes 0-63/${full.byteLength}`, 'content-length': '64' },
      }),
    });
    await assert.rejects(
      () => corruptStore.fetchByteRange({
        totalBytes: full.byteLength,
        offset: 0,
        length: 16,
        expectedLeafHashes: leafHashes,
        peerFetchers: [],
        originUrl: 'https://weights.example.com/corrupt.bin',
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'SegmentVerificationFailed',
    );
    assert.equal(corruptStore.cachedSegmentCount, 0);

    // Stalled origin body respects finite timeoutMs and cancels reader non-blockingly
    let stallCancelCalls = 0;
    const timeoutStore = new MerkleSegmentStore({
      segmentBytes: 64,
      timeoutMs: 40,
      lookup: async () => [{ address: '93.184.216.34', family: 4 }],
      fetchImpl: async () => {
        const stalled = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(new Uint8Array(10));
          },
          cancel() {
            stallCancelCalls++;
            return new Promise(() => {});
          },
        });
        return new Response(stalled, {
          status: 206,
          headers: { 'content-range': `bytes 0-63/${full.byteLength}`, 'content-length': '64' },
        });
      },
    });
    await assert.rejects(
      () => timeoutStore.fetchByteRange({
        totalBytes: full.byteLength,
        offset: 0,
        length: 16,
        expectedLeafHashes: leafHashes,
        peerFetchers: [],
        originUrl: 'https://weights.example.com/stalled.bin',
      }),
      (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
    );
    assert.equal(stallCancelCalls, 1);

    // maxCacheBytes: 0 serves verified transient range without caching
    const uncachedStore = new MerkleSegmentStore({ segmentBytes: 64, maxCacheBytes: 0, zeroizeOnEvict: true });
    const transient = await uncachedStore.fetchByteRange({
      totalBytes: full.byteLength,
      offset: 10,
      length: 20,
      expectedLeafHashes: leafHashes,
      peerFetchers: [async (idx) => segments[idx]!.slice()],
    });
    assert.deepEqual(transient, full.subarray(10, 30));
    assert.equal(uncachedStore.cachedSegmentCount, 0);
  });

  it('pins resolved IP in native node:http (never calling globalThis.fetch), rejects 3xx, enforces shared peer+origin deadline and input checks', async () => {
    const { full, segments, leafHashes } = makeSegments(2, 64, 48);
    let redirectMode = false;
    const originServer = http.createServer((req, res) => {
      if (redirectMode) {
        res.writeHead(302, { location: 'http://127.0.0.1/' });
        res.end();
        return;
      }
      const segIdx = req.headers.range === 'bytes=0-63' ? 0 : 1;
      const body = segments[segIdx]!;
      const start = segIdx * 64;
      const end = start + body.byteLength - 1;
      res.writeHead(206, {
        'content-range': `bytes ${start}-${end}/${full.byteLength}`,
        'content-length': String(body.byteLength),
      });
      res.end(body);
    });
    await new Promise<void>((resolve) => originServer.listen(0, '127.0.0.1', resolve));
    const port = (originServer.address() as { port: number }).port;

    const origFetch = globalThis.fetch;
    let globalFetchCalls = 0;
    globalThis.fetch = async () => {
      globalFetchCalls++;
      throw new Error('globalThis.fetch must not be called when fetchImpl is omitted');
    };
    try {
      let lookupCalls = 0;
      const pinnedStore = new MerkleSegmentStore({
        segmentBytes: 64,
        allowPrivateAddresses: true,
        lookup: async () => {
          lookupCalls++;
          if (lookupCalls > 1) throw new Error('TOCTOU re-resolution detected');
          return [{ address: '127.0.0.1', family: 4 }];
        },
      });
      const got = await pinnedStore.fetchByteRange({
        totalBytes: full.byteLength,
        offset: 0,
        length: 32,
        expectedLeafHashes: leafHashes,
        peerFetchers: [],
        originUrl: `http://pinned.example.test:${port}/model.bin`,
      });
      assert.deepEqual(got, full.subarray(0, 32));
      assert.equal(globalFetchCalls, 0);
      assert.equal(lookupCalls, 1);

      // Aborted signal MUST reject even on cache hit.
      const aborted = new AbortController();
      aborted.abort();
      await assert.rejects(
        () => pinnedStore.fetchByteRange({
          totalBytes: full.byteLength,
          offset: 0,
          length: 16,
          expectedLeafHashes: leafHashes,
          peerFetchers: [],
          signal: aborted.signal,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
      );

      // 3xx redirect over native node:http MUST fail with BlockedOrigin.
      redirectMode = true;
      await assert.rejects(
        () => fetchOriginSegmentRange({
          originUrl: `http://127.0.0.1:${port}/redir.bin`,
          start: 0,
          endInclusive: 63,
          totalBytes: full.byteLength,
          expectedHashHex: leafHashes[0]!,
          timeoutMs: 2_000,
          allowPrivateAddresses: true,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'BlockedOrigin',
      );
      redirectMode = false;

      // Hanging peerFetcher ignoring signal MUST hit shared timeout without falling through to origin.
      let originHit = false;
      const deadlineStore = new MerkleSegmentStore({
        segmentBytes: 64,
        timeoutMs: 50,
        allowPrivateAddresses: true,
        fetchImpl: async () => { originHit = true; return new Response(segments[0], { status: 206 }); },
      });
      const t0 = Date.now();
      await assert.rejects(
        () => deadlineStore.fetchByteRange({
          totalBytes: full.byteLength,
          offset: 0,
          length: 16,
          expectedLeafHashes: leafHashes,
          peerFetchers: [() => new Promise(() => {})],
          originUrl: `http://127.0.0.1:${port}/model.bin`,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
      );
      assert.equal(originHit, false);
      assert.ok(Date.now() - t0 < 1_000);

      // Input validation in fetchOriginSegmentRange.
      await assert.rejects(
        () => fetchOriginSegmentRange({
          originUrl: `http://127.0.0.1:${port}/model.bin`,
          start: 10, endInclusive: 5, totalBytes: 64,
          expectedHashHex: leafHashes[0]!, timeoutMs: 1000, allowPrivateAddresses: true,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidRange',
      );
      await assert.rejects(
        () => fetchOriginSegmentRange({
          originUrl: `http://127.0.0.1:${port}/model.bin`,
          start: 0, endInclusive: 63, totalBytes: 64,
          expectedHashHex: 'not-a-sha256', timeoutMs: 1000, allowPrivateAddresses: true,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'InvalidInput',
      );
      await assert.rejects(
        () => fetchOriginSegmentRange({
          originUrl: `http://127.0.0.1:${port}/model.bin`,
          start: 0, endInclusive: 63, totalBytes: 64,
          expectedHashHex: leafHashes[0]!, timeoutMs: Number.NaN, allowPrivateAddresses: true,
        }),
        (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
      );

      // P2-4: segment-http raceWithAbort attaches catch handler when already aborted
      let unhandled = 0;
      const onUnhandled = (): void => { unhandled++; };
      process.on('unhandledRejection', onUnhandled);
      try {
        const ac = new AbortController();
        ac.abort();
        const lateReject = new Promise<void>((_res, rej) => { setTimeout(() => rej(new Error('late')), 5); });
        await assert.rejects(
          () => raceWithAbort(lateReject, ac.signal),
          (e: unknown) => e instanceof ForgeError && e.code === 'Timeout',
        );
        await new Promise((r) => setTimeout(r, 25));
        assert.equal(unhandled, 0);
      } finally {
        process.removeListener('unhandledRejection', onUnhandled);
      }
    } finally {
      globalThis.fetch = origFetch;
      await new Promise<void>((resolve) => originServer.close(() => resolve()));
    }
  });
});
