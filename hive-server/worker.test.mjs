import assert from "node:assert/strict";
import test from "node:test";
import worker from "./worker.js";

function bytesToHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function canonical(v) {
  if (v === null) return "n";
  if (v === true) return "t";
  if (v === false) return "f";
  if (typeof v === "number") {
    const view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, v, false);
    return "d" + bytesToHex(view.buffer);
  }
  if (typeof v === "string") return "s" + bytesToHex(new TextEncoder().encode(v));
  if (Array.isArray(v)) return "[" + v.map(canonical).join(",") + "]";
  const keys = Object.keys(v).sort();
  return "{" + keys.map((k) => "s" + bytesToHex(new TextEncoder().encode(k)) + ":" + canonical(v[k])).join(",") + "}";
}

function memoryKv({ pageSize = 1000, withList = true } = {}) {
  const map = new Map();
  const kv = {
    map,
    async get(k) {
      return map.has(k) ? map.get(k) : null;
    },
    async put(k, v) {
      map.set(k, v);
    },
  };
  if (withList) {
    kv.list = async ({ prefix = "", cursor } = {}) => {
      const all = [...map.keys()].filter((k) => k.startsWith(prefix)).sort();
      const start = cursor ? Number(cursor) : 0;
      const slice = all.slice(start, start + pageSize);
      const next = start + slice.length;
      const done = next >= all.length;
      return {
        keys: slice.map((name) => ({ name })),
        list_complete: done,
        ...(done ? {} : { cursor: String(next) }),
      };
    };
  }
  return kv;
}

async function makeKeypair() {
  const kp = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
  const pubHex = bytesToHex(await crypto.subtle.exportKey("raw", kp.publicKey));
  return { kp, pubHex };
}

async function makeSignedGenome(genomeId = "genome_proto_test_01", { gainPct = 4.5, keypair } = {}) {
  const { kp, pubHex } = keypair || (await makeKeypair());
  const source = `kernel void tf_test_kernel_${genomeId}() {}\n`;
  const codeSha = bytesToHex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(source)));
  const pckg = {
    schema: "myelin.pckg.v2",
    genome_id: genomeId,
    published_at: "2026-12-16T00:00:00Z",
    publisher_pubkey: pubHex,
    hardware: { backend: "metal", chip_norm: "apple-m4" },
    target: { arch: "qwen", n: 4096, k: 4096, phase: "decode" },
    payload: { source, code_sha256: codeSha },
    proof: { bit_exact: true, gain_pct: gainPct },
  };
  const msg = "myelin.pckg.v2\n" + canonical(pckg);
  const sigHex = bytesToHex(await crypto.subtle.sign("Ed25519", kp.privateKey, new TextEncoder().encode(msg)));
  return { pckg: { ...pckg, signature: sigHex }, pubHex, kp };
}

async function makeSignedVote({ genomeId, codeSha, chipNorm = "apple-m4", gainPct = 4.5, kp, pubHex }) {
  const fields = { genome_id: genomeId, code_sha256: codeSha, chip_norm: chipNorm, gain_pct: gainPct };
  const msg = "myelin.vote.v2\n" + canonical(fields);
  const sigHex = bytesToHex(await crypto.subtle.sign("Ed25519", kp.privateKey, new TextEncoder().encode(msg)));
  return { ...fields, voter_pubkey: pubHex, signature: sigHex };
}

test("POST /v1/genomes rejects a signed genome with an added unsigned __proto__ member", async () => {
  const { pckg, pubHex } = await makeSignedGenome();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pubHex };

  // Inject top-level "__proto__" in raw JSON so JSON.parse attaches it as an own property.
  const baseJson = JSON.stringify(pckg);
  const poisonedJson = baseJson.slice(0, -1) + ',"__proto__":{"x":1}}';

  const badResp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: poisonedJson,
    }),
    env,
  );
  assert.equal(badResp.status, 400);
  const badBody = await badResp.json();
  assert.equal(badBody.ok, false);
  assert.equal(badBody.error, "invalid Ed25519 signature");
  assert.equal(kv.map.size, 0, "rejected genome must not claim the genome_id in KV");

  // The untampered signed genome still verifies and stores cleanly.
  const okResp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: baseJson,
    }),
    env,
  );
  assert.equal(okResp.status, 200);
  assert.equal((await okResp.json()).ok, true);
  assert.ok(kv.map.has(`genome:${pckg.genome_id}`));
});

test("POST /v1/genomes and /v1/votes reject oversized bodies with 413", async () => {
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: "a".repeat(64) };
  const bigGenome = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "x".repeat(260 * 1024),
    }),
    env,
  );
  assert.equal(bigGenome.status, 413);

  const bigVote = await worker.fetch(
    new Request("https://hive.example/v1/votes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "x".repeat(20 * 1024),
    }),
    env,
  );
  assert.equal(bigVote.status, 413);
});

test("POST /v1/genomes and /v1/votes reject out-of-range, non-finite, and non-numeric gain_pct", async () => {
  const pub = await makeKeypair();
  const voter = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voter.pubHex}` };

  // Seed one valid genome at boundary gain_pct values (0 and 500 accepted).
  const g0 = await makeSignedGenome("gain_bound_zero", { gainPct: 0, keypair: pub });
  const g500 = await makeSignedGenome("gain_bound_500", { gainPct: 500, keypair: pub });
  for (const g of [g0.pckg, g500.pckg]) {
    const ok = await worker.fetch(
      new Request("https://hive.example/v1/genomes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(g),
      }),
      env,
    );
    assert.equal(ok.status, 200);
  }

  for (const badGain of [-0.01, -5, 500.01, 10000, "4.5", null, true]) {
    const bad = await makeSignedGenome("gain_bad_pub", { gainPct: 4.5, keypair: pub });
    bad.pckg.proof.gain_pct = badGain;
    const resp = await worker.fetch(
      new Request("https://hive.example/v1/genomes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bad.pckg),
      }),
      env,
    );
    assert.equal(resp.status, 400, `expected 400 for publish gain_pct=${JSON.stringify(badGain)}`);
  }

  // Raw JSON 1e309 parses to Infinity in JS; NaN literal is rejected as invalid JSON.
  const infPub = JSON.stringify(g0.pckg).replace('"gain_pct":0', '"gain_pct":1e309');
  const infPubResp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: infPub,
    }),
    env,
  );
  assert.equal(infPubResp.status, 400);

  const nanPub = JSON.stringify(g0.pckg).replace('"gain_pct":0', '"gain_pct":NaN');
  const nanPubResp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: nanPub,
    }),
    env,
  );
  assert.equal(nanPubResp.status, 400);

  for (const badGain of [-1, 500.5, "12.0", "NaN", null, false]) {
    const vote = await makeSignedVote({
      genomeId: g0.pckg.genome_id,
      codeSha: g0.pckg.payload.code_sha256,
      gainPct: 4.5,
      kp: voter.kp,
      pubHex: voter.pubHex,
    });
    vote.gain_pct = badGain;
    const resp = await worker.fetch(
      new Request("https://hive.example/v1/votes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(vote),
      }),
      env,
    );
    assert.equal(resp.status, 400, `expected 400 for vote gain_pct=${JSON.stringify(badGain)}`);
  }

  const goodVote = await makeSignedVote({
    genomeId: g0.pckg.genome_id,
    codeSha: g0.pckg.payload.code_sha256,
    gainPct: 4.5,
    kp: voter.kp,
    pubHex: voter.pubHex,
  });
  const infVoteResp = await worker.fetch(
    new Request("https://hive.example/v1/votes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(goodVote).replace('"gain_pct":4.5', '"gain_pct":1e309'),
    }),
    env,
  );
  assert.equal(infVoteResp.status, 400);
});

test("GET /v1/genomes sorts safely when legacy KV records have non-numeric or non-finite gain_pct", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const gGood = await makeSignedGenome("sort_good", { gainPct: 12.5, keypair: pub });
  const gLegacy = await makeSignedGenome("sort_legacy_bad", { gainPct: 1.0, keypair: pub });
  const poisoned = { ...gLegacy.pckg, proof: { bit_exact: true, gain_pct: "not-a-number" } };
  await kv.put(`genome:${gGood.pckg.genome_id}`, JSON.stringify(gGood.pckg));
  await kv.put(`genome:${poisoned.genome_id}`, JSON.stringify(poisoned));
  await kv.put("index:genomes", JSON.stringify([poisoned.genome_id, gGood.pckg.genome_id]));

  const resp = await worker.fetch(new Request("https://hive.example/v1/genomes"), env);
  assert.equal(resp.status, 200);
  const body = await resp.json();
  assert.deepEqual(
    body.genomes.map((g) => g.genome_id),
    ["sort_good", "sort_legacy_bad"],
  );
});

test("GET /v1/genomes/:id handles valid, missing, and invalid ids", async () => {
  const { pckg, pubHex } = await makeSignedGenome("genome_lookup_01");
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pubHex };

  const put = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pckg),
    }),
    env,
  );
  assert.equal(put.status, 200);

  const okResp = await worker.fetch(new Request("https://hive.example/v1/genomes/genome_lookup_01"), env);
  assert.equal(okResp.status, 200);
  const okBody = await okResp.json();
  assert.equal(okBody.ok, true);
  assert.equal(okBody.genome.genome_id, "genome_lookup_01");

  const missResp = await worker.fetch(new Request("https://hive.example/v1/genomes/does_not_exist_99"), env);
  assert.equal(missResp.status, 404);
  assert.equal((await missResp.json()).ok, false);

  for (const badPath of ["/v1/genomes/", "/v1/genomes/%67enome_lookup_01", "/v1/genomes/bad%20id", "/v1/genomes/a/b", `/v1/genomes/${"a".repeat(65)}`]) {
    const badResp = await worker.fetch(new Request(`https://hive.example${badPath}`), env);
    assert.equal(badResp.status, 400, `expected 400 for ${badPath}`);
  }
});

test("GET /v1/genomes and /v1/stats discover genomes dropped from index:genomes via paginated kv.list", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv({ pageSize: 1, withList: true });
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const g1 = await makeSignedGenome("race_kept_01", { gainPct: 5.0, keypair: pub });
  const g2 = await makeSignedGenome("race_dropped_02", { gainPct: 18.0, keypair: pub });

  for (const g of [g1.pckg, g2.pckg]) {
    const r = await worker.fetch(
      new Request("https://hive.example/v1/genomes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(g),
      }),
      env,
    );
    assert.equal(r.status, 200);
  }

  // Simulate an index:genomes write race that overwrote the index and dropped g2.
  await kv.put("index:genomes", JSON.stringify([g1.pckg.genome_id]));

  const listResp = await worker.fetch(new Request("https://hive.example/v1/genomes"), env);
  assert.equal(listResp.status, 200);
  const listed = (await listResp.json()).genomes;
  assert.deepEqual(
    listed.map((g) => g.genome_id),
    ["race_dropped_02", "race_kept_01"],
  );

  const statsResp = await worker.fetch(new Request("https://hive.example/v1/stats"), env);
  assert.equal(statsResp.status, 200);
  assert.equal((await statsResp.json()).total_genomes, 2);

  // Mock KV without list() still falls back cleanly to index:genomes.
  const noListKv = memoryKv({ withList: false });
  await noListKv.put(`genome:${g1.pckg.genome_id}`, kv.map.get(`genome:${g1.pckg.genome_id}`));
  await noListKv.put("index:genomes", JSON.stringify([g1.pckg.genome_id]));
  const fbResp = await worker.fetch(new Request("https://hive.example/v1/genomes"), { HIVE_KV: noListKv, PUBLISHER_KEYS: pub.pubHex });
  assert.equal(fbResp.status, 200);
  assert.deepEqual(
    (await fbResp.json()).genomes.map((g) => g.genome_id),
    ["race_kept_01"],
  );
});

test("concurrent votes preserve all distinct voters via disjoint vote:${gid}:${voter} keys", async () => {
  const pub = await makeKeypair();
  const voterB = await makeKeypair();
  const voterC = await makeKeypair();
  const kv = memoryKv({ pageSize: 1, withList: true });
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voterB.pubHex},${voterC.pubHex}` };

  const { pckg } = await makeSignedGenome("vote_race_01", { gainPct: 7.2, keypair: pub });
  const pubResp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pckg),
    }),
    env,
  );
  assert.equal(pubResp.status, 200);
  const initialGenomeJson = kv.map.get(`genome:${pckg.genome_id}`);

  const voteB = await makeSignedVote({
    genomeId: pckg.genome_id,
    codeSha: pckg.payload.code_sha256,
    gainPct: 7.5,
    kp: voterB.kp,
    pubHex: voterB.pubHex,
  });
  const voteC = await makeSignedVote({
    genomeId: pckg.genome_id,
    codeSha: pckg.payload.code_sha256,
    gainPct: 8.1,
    kp: voterC.kp,
    pubHex: voterC.pubHex,
  });

  const respB = await worker.fetch(
    new Request("https://hive.example/v1/votes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(voteB),
    }),
    env,
  );
  assert.equal(respB.status, 200);

  // Simulate voter C reading a stale genome snapshot and overwriting genome:${gid} without voter B.
  await kv.put(`genome:${pckg.genome_id}`, initialGenomeJson);
  const respC = await worker.fetch(
    new Request("https://hive.example/v1/votes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(voteC),
    }),
    env,
  );
  assert.equal(respC.status, 200);
  assert.equal((await respC.json()).verifications, 3);

  // Even if genome:${gid} is clobbered back to only the original publisher, disjoint vote keys preserve all 3 voters.
  await kv.put(`genome:${pckg.genome_id}`, initialGenomeJson);
  assert.ok(kv.map.has(`vote:${pckg.genome_id}:${voterB.pubHex}`));
  assert.ok(kv.map.has(`vote:${pckg.genome_id}:${voterC.pubHex}`));

  const getOne = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${pckg.genome_id}`), env)).json();
  assert.equal(getOne.genome.hive.verifications, 3);
  assert.deepEqual(new Set(getOne.genome.hive.voters), new Set([pub.pubHex, voterB.pubHex, voterC.pubHex]));

  const listAll = await (await worker.fetch(new Request("https://hive.example/v1/genomes"), env)).json();
  assert.equal(listAll.genomes[0].hive.verifications, 3);

  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.total_verifications, 3);
});

test("GET /v1/genomes and /v1/genomes/:id exclude invalid, mismatched, or unpinned vote keys and legacy voters", async () => {
  const pub = await makeKeypair();
  const validVoter = await makeKeypair();
  const wrongShaVoter = await makeKeypair();
  const badJsonVoter = await makeKeypair();
  const badGainVoter = await makeKeypair();
  const wrongVoterField = await makeKeypair();
  const revokedVoter = await makeKeypair();
  const kv = memoryKv();
  const pinnedList = [pub, validVoter, wrongShaVoter, badJsonVoter, badGainVoter, wrongVoterField].map((k) => k.pubHex);
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pinnedList.join(",") };

  const { pckg } = await makeSignedGenome("vote_filter_01", { gainPct: 5.5, keypair: pub });
  const pubResp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pckg),
    }),
    env,
  );
  assert.equal(pubResp.status, 200);
  const gid = pckg.genome_id;
  const sha = pckg.payload.code_sha256;

  // Inject an unpinned/revoked voter into legacy g.hive.voters.
  const stored = JSON.parse(kv.map.get(`genome:${gid}`));
  stored.hive.voters.push(revokedVoter.pubHex, "not-a-hex-key");
  await kv.put(`genome:${gid}`, JSON.stringify(stored));

  // Inject valid and invalid per-voter KV records.
  await kv.put(
    `vote:${gid}:${validVoter.pubHex}`,
    JSON.stringify({ voter: validVoter.pubHex, code_sha256: sha, chip_norm: "apple-m4", gain_pct: 6.1, updated_at: 1 }),
  );
  await kv.put(
    `vote:${gid}:${wrongShaVoter.pubHex}`,
    JSON.stringify({ voter: wrongShaVoter.pubHex, code_sha256: "b".repeat(64), chip_norm: "apple-m4", gain_pct: 6.1, updated_at: 1 }),
  );
  await kv.put(`vote:${gid}:${badJsonVoter.pubHex}`, "{corrupt-json");
  await kv.put(
    `vote:${gid}:${badGainVoter.pubHex}`,
    JSON.stringify({ voter: badGainVoter.pubHex, code_sha256: sha, chip_norm: "apple-m4", gain_pct: 999, updated_at: 1 }),
  );
  await kv.put(
    `vote:${gid}:${wrongVoterField.pubHex}`,
    JSON.stringify({ voter: validVoter.pubHex, code_sha256: sha, chip_norm: "apple-m4", gain_pct: 6.1, updated_at: 1 }),
  );
  await kv.put(
    `vote:${gid}:${revokedVoter.pubHex}`,
    JSON.stringify({ voter: revokedVoter.pubHex, code_sha256: sha, chip_norm: "apple-m4", gain_pct: 6.1, updated_at: 1 }),
  );

  const expectedVoters = new Set([pub.pubHex, validVoter.pubHex]);

  const oneResp = await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), env);
  assert.equal(oneResp.status, 200);
  const oneBody = await oneResp.json();
  assert.equal(oneBody.genome.hive.verifications, 2);
  assert.deepEqual(new Set(oneBody.genome.hive.voters), expectedVoters);

  const listBody = await (await worker.fetch(new Request("https://hive.example/v1/genomes"), env)).json();
  assert.equal(listBody.genomes[0].hive.verifications, 2);
  assert.deepEqual(new Set(listBody.genomes[0].hive.voters), expectedVoters);

  const statsBody = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(statsBody.total_verifications, 2);
});

test("readJsonBody cancels streaming bodies immediately on overflow with 413", async () => {
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: "a".repeat(64) };

  for (const [path, chunkBytes] of [
    ["/v1/genomes", 100 * 1024],
    ["/v1/votes", 8 * 1024],
  ]) {
    let pulls = 0;
    let canceled = false;
    const stream = new ReadableStream({
      pull(controller) {
        pulls += 1;
        if (pulls > 10) {
          controller.close();
          return;
        }
        controller.enqueue(new Uint8Array(chunkBytes).fill(0x78));
      },
      cancel() {
        canceled = true;
      },
    });
    // Spoof a small Content-Length header to verify the streaming cap itself catches overflow.
    const req = new Request(`https://hive.example${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Content-Length": "16" },
      body: stream,
      duplex: "half",
    });
    const resp = await worker.fetch(req, env);
    assert.equal(resp.status, 413, `expected 413 for streaming overflow on ${path}`);
    assert.equal(canceled, true, `expected stream cancel() on overflow for ${path}`);
    assert.ok(pulls <= 4, `expected early cancel without draining stream on ${path}, got pulls=${pulls}`);
  }
});

test("POST /v1/genomes requires valid hardware.chip_norm and hardware.backend", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };

  const badHardwareCases = [
    undefined,
    null,
    "apple-m4",
    {},
    { chip_norm: "", backend: "metal" },
    { chip_norm: "---", backend: "metal" },
    { chip_norm: 42, backend: "metal" },
    { chip_norm: "apple-m4", backend: "" },
    { chip_norm: "apple-m4", backend: "   " },
    { chip_norm: "apple-m4", backend: null },
  ];

  for (const [i, hw] of badHardwareCases.entries()) {
    const { pckg } = await makeSignedGenome(`bad_hw_${i}`, { gainPct: 4.5, keypair: pub });
    const mutated = { ...pckg };
    delete mutated.signature;
    if (hw === undefined) delete mutated.hardware;
    else mutated.hardware = hw;
    const msg = "myelin.pckg.v2\n" + canonical(mutated);
    const sigHex = bytesToHex(await crypto.subtle.sign("Ed25519", pub.kp.privateKey, new TextEncoder().encode(msg)));
    const resp = await worker.fetch(
      new Request("https://hive.example/v1/genomes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...mutated, signature: sigHex }),
      }),
      env,
    );
    assert.equal(resp.status, 400, `expected 400 for hardware=${JSON.stringify(hw)}`);
    assert.match((await resp.json()).error, /hardware\.chip_norm/);
  }
});
