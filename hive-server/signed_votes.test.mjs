import assert from "node:assert/strict";
import test from "node:test";
import worker from "./worker.js";
import { bytesToHex, canonical, makeKeypair, makeSignedGenome, makeSignedVote, memoryKv } from "./test_support.mjs";

const VECTOR_FIELDS = {
  genome_id: "abc123def456789012345678",
  code_sha256: "a".repeat(64),
  chip_norm: "apple-m5-max",
  gain_pct: 12.5,
};
const VECTOR_SEED_HEX = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const VECTOR_PUB_HEX = "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8";
const VECTOR_SIG_HEX =
  "bd7073f9044264080f365c7bff250ed41e0f1df6457421cb8b7c364b68a4156d54490983169e3fbf759fd7cf155f190cf4d28286d19dd57180b19ad8eea3ff00";
const VECTOR_MESSAGE =
  "myelin.vote.v2\n" +
  "{s636869705f6e6f726d:s6170706c652d6d352d6d6178," +
  "s636f64655f736861323536:s61616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161616161," +
  "s6761696e5f706374:d4029000000000000," +
  "s67656e6f6d655f6964:s616263313233646566343536373839303132333435363738}";

async function publishGenome(env, genomeId, keypair) {
  const { pckg } = await makeSignedGenome(genomeId, { gainPct: 5.5, keypair });
  const resp = await worker.fetch(
    new Request("https://hive.example/v1/genomes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pckg),
    }),
    env,
  );
  assert.equal(resp.status, 200);
  return pckg;
}

function postJson(path, body, env) {
  return worker.fetch(
    new Request(`https://hive.example${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
    env,
  );
}

test("cross-language canonical vote message and Ed25519 signature vector", async () => {
  const message = "myelin.vote.v2\n" + canonical(VECTOR_FIELDS);
  assert.equal(message, VECTOR_MESSAGE);

  const publicKey = await crypto.subtle.importKey(
    "raw",
    Buffer.from(VECTOR_PUB_HEX, "hex"),
    { name: "Ed25519" },
    false,
    ["verify"],
  );
  assert.equal(
    await crypto.subtle.verify("Ed25519", publicKey, Buffer.from(VECTOR_SIG_HEX, "hex"), new TextEncoder().encode(message)),
    true,
  );
  const privateKey = await crypto.subtle.importKey(
    "pkcs8",
    Buffer.from("302e020100300506032b657004220420" + VECTOR_SEED_HEX, "hex"),
    { name: "Ed25519" },
    false,
    ["sign"],
  );
  const signed = bytesToHex(await crypto.subtle.sign("Ed25519", privateKey, new TextEncoder().encode(message)));
  assert.equal(signed, VECTOR_SIG_HEX);
});

test("unsigned hive.voters injection never increases verified consensus", async () => {
  const pub = await makeKeypair();
  const injected = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${injected.pubHex}` };

  const pckg = await publishGenome(env, "votes_unsigned_01", pub);
  const gid = pckg.genome_id;
  const stored = JSON.parse(kv.map.get(`genome:${gid}`));
  stored.hive = {
    origin: "registry",
    voters: [pub.pubHex, injected.pubHex],
    verifications: 2,
    updated_at: 1,
  };
  await kv.put(`genome:${gid}`, JSON.stringify(stored));

  const one = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), env)).json();
  assert.equal(one.genome.hive.verifications, 1);
  assert.deepEqual(one.genome.hive.voters, [pub.pubHex]);
  const listed = await (await worker.fetch(new Request("https://hive.example/v1/genomes"), env)).json();
  assert.equal(listed.genomes[0].hive.verifications, 1);
  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.total_verifications, 1);
});

test("revoked publisher keys and tampered stored genomes do not count publisher", async () => {
  const pub = await makeKeypair();
  const other = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${other.pubHex}` };
  const pckg = await publishGenome(env, "votes_revoked_01", pub);
  const gid = pckg.genome_id;

  const revokedEnv = { HIVE_KV: kv, PUBLISHER_KEYS: other.pubHex };
  const revoked = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), revokedEnv)).json();
  assert.equal(revoked.genome.hive.verifications, 0);
  assert.deepEqual(revoked.genome.hive.voters, []);
  const revokedStats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), revokedEnv)).json();
  assert.equal(revokedStats.total_verifications, 0);

  const tampered = JSON.parse(kv.map.get(`genome:${gid}`));
  tampered.proof.gain_pct = 99.5;
  await kv.put(`genome:${gid}`, JSON.stringify(tampered));
  const one = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), env)).json();
  assert.equal(one.genome.hive.verifications, 0);
  assert.deepEqual(one.genome.hive.voters, []);
  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.total_verifications, 0);
});

test("valid signed votes count once per unique voter and persist their full signed envelope", async () => {
  const pub = await makeKeypair();
  const voterB = await makeKeypair();
  const voterC = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voterB.pubHex},${voterC.pubHex}` };
  const pckg = await publishGenome(env, "votes_valid_01", pub);
  const gid = pckg.genome_id;
  const sha = pckg.payload.code_sha256;

  const voteB = await makeSignedVote({ genomeId: gid, codeSha: sha, gainPct: 6.1, kp: voterB.kp, pubHex: voterB.pubHex });
  assert.equal((await postJson("/v1/votes", voteB, env)).status, 200);
  assert.equal((await (await postJson("/v1/votes", voteB, env)).json()).verifications, 2);

  const voteB2 = await makeSignedVote({ genomeId: gid, codeSha: sha, gainPct: 7.2, kp: voterB.kp, pubHex: voterB.pubHex });
  assert.equal((await (await postJson("/v1/votes", voteB2, env)).json()).verifications, 2);

  const voteC = await makeSignedVote({ genomeId: gid, codeSha: sha, gainPct: 8.3, kp: voterC.kp, pubHex: voterC.pubHex });
  const resC = await postJson("/v1/votes", voteC, env);
  assert.equal(resC.status, 200);
  assert.equal((await resC.json()).verifications, 3);

  const storedVote = JSON.parse(kv.map.get(`vote:${gid}:${voterB.pubHex}`));
  assert.deepEqual(Object.keys(storedVote).sort(), [
    "chip_norm", "code_sha256", "gain_pct", "genome_id", "signature", "voter_pubkey",
  ]);
  assert.equal(storedVote.genome_id, gid);
  assert.equal(storedVote.code_sha256, sha);
  assert.equal(storedVote.voter_pubkey, voterB.pubHex);
  assert.equal(storedVote.signature, voteB2.signature);

  const one = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), env)).json();
  assert.equal(one.genome.hive.verifications, 3);
  assert.deepEqual(new Set(one.genome.hive.voters), new Set([pub.pubHex, voterB.pubHex, voterC.pubHex]));
  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.total_verifications, 3);
});

test("invalid vote submissions are refused and never count", async () => {
  const pub = await makeKeypair();
  const voter = await makeKeypair();
  const outsider = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voter.pubHex}` };
  const pckg = await publishGenome(env, "votes_invalid_01", pub);
  const gid = pckg.genome_id;
  const sha = pckg.payload.code_sha256;
  const good = await makeSignedVote({ genomeId: gid, codeSha: sha, gainPct: 6.1, kp: voter.kp, pubHex: voter.pubHex });

  const unsigned = { ...good };
  delete unsigned.signature;
  assert.equal((await postJson("/v1/votes", unsigned, env)).status, 400);
  assert.equal((await postJson("/v1/votes", { ...good, signature: "00".repeat(64) }, env)).status, 400);
  assert.equal((await postJson("/v1/votes", { ...good, voter_pubkey: outsider.pubHex }, env)).status, 403);

  const wrongId = await makeSignedVote({
    genomeId: "other_genome_01", codeSha: sha, gainPct: 6.1, kp: voter.kp, pubHex: voter.pubHex,
  });
  assert.equal((await postJson("/v1/votes", wrongId, env)).status, 404);

  const wrongSha = await makeSignedVote({
    genomeId: gid, codeSha: "b".repeat(64), gainPct: 6.1, kp: voter.kp, pubHex: voter.pubHex,
  });
  assert.equal((await postJson("/v1/votes", wrongSha, env)).status, 409);

  const badGain = await makeSignedVote({ genomeId: gid, codeSha: sha, gainPct: 999, kp: voter.kp, pubHex: voter.pubHex });
  assert.equal((await postJson("/v1/votes", badGain, env)).status, 400);

  const one = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), env)).json();
  assert.equal(one.genome.hive.verifications, 1);
});

test("same-id publish requires both signature and full signing message equality", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const pckg = await publishGenome(env, "votes_conflict_01", pub);
  const gid = pckg.genome_id;

  const again = await postJson("/v1/genomes", pckg, env);
  assert.equal(again.status, 200);
  assert.equal((await again.json()).verifications, 1);

  const stored = JSON.parse(kv.map.get(`genome:${gid}`));
  stored.published_at = "2027-01-01T00:00:00Z";
  await kv.put(`genome:${gid}`, JSON.stringify(stored));

  const conflict = await postJson("/v1/genomes", pckg, env);
  assert.equal(conflict.status, 409);
  assert.equal((await conflict.json()).ok, false);
});

async function resignGenome(pckg, keypair, change) {
  const fields = structuredClone(pckg);
  delete fields.signature;
  delete fields.hive;
  change(fields);
  const message = "myelin.pckg.v2\n" + canonical(fields);
  const signature = bytesToHex(await crypto.subtle.sign("Ed25519", keypair.kp.privateKey, new TextEncoder().encode(message)));
  return { ...fields, signature };
}

async function assertConsensus(env, gid, expected) {
  const one = await (await worker.fetch(new Request(`https://hive.example/v1/genomes/${gid}`), env)).json();
  assert.equal(one.genome.hive.verifications, expected);
  assert.equal(new Set(one.genome.hive.voters).size, expected);
  const listed = await (await worker.fetch(new Request("https://hive.example/v1/genomes"), env)).json();
  assert.equal(listed.genomes.find((g) => g.genome_id === gid).hive.verifications, expected);
  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.total_verifications, expected);
}

test("valid votes cannot endorse a tampered genome or a revoked publisher", async () => {
  const pub = await makeKeypair();
  const voter = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voter.pubHex}` };
  const pckg = await publishGenome(env, "invalid_genome_votes", pub);
  const vote = await makeSignedVote({
    genomeId: pckg.genome_id, codeSha: pckg.payload.code_sha256, kp: voter.kp, pubHex: voter.pubHex,
  });
  assert.equal((await postJson("/v1/votes", vote, env)).status, 200);
  const original = kv.map.get(`genome:${pckg.genome_id}`);
  for (const mode of ["tampered", "revoked"]) {
    await kv.put(`genome:${pckg.genome_id}`, original);
    const currentEnv = mode === "revoked" ? { ...env, PUBLISHER_KEYS: voter.pubHex } : env;
    if (mode === "tampered") {
      const changed = JSON.parse(original);
      changed.proof.gain_pct = 99;
      await kv.put(`genome:${pckg.genome_id}`, JSON.stringify(changed));
    }
    await assertConsensus(currentEnv, pckg.genome_id, 0);
    const before = new Map(kv.map);
    assert.equal((await postJson("/v1/votes", vote, currentEnv)).status, 409);
    assert.deepEqual(kv.map, before);
  }
});

test("a signed genome stored under another id cannot count its publisher", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const { pckg } = await makeSignedGenome("original_id", { keypair: pub });
  await kv.put("genome:alias_id", JSON.stringify(pckg));
  const response = await worker.fetch(new Request("https://hive.example/v1/genomes/alias_id"), env);
  assert.equal(response.status, 404);
  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.total_genomes, 0);
  assert.equal(stats.total_verifications, 0);
});

test("publish rejects signed non-string genome ids", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const { pckg } = await makeSignedGenome("typed_id", { keypair: pub });
  for (const id of [123, ["typed_id"]]) {
    const malformed = await resignGenome(pckg, pub, (g) => { g.genome_id = id; });
    assert.equal((await postJson("/v1/genomes", malformed, env)).status, 400);
    assert.equal(kv.map.size, 0);
  }
});

test("signed text rejects surrogate substitution while valid Unicode round-trips", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const { pckg } = await makeSignedGenome("unicode_signed", { keypair: pub });
  const signed = await resignGenome(pckg, pub, (g) => { g.note = "\ufffd"; });
  for (const note of ["\ud800", "\udc00"]) {
    assert.equal((await postJson("/v1/genomes", { ...signed, note }, env)).status, 400);
    assert.equal(kv.map.size, 0);
  }
  const unicode = await resignGenome(pckg, pub, (g) => { g.note = "é\n🚀"; });
  assert.equal((await postJson("/v1/genomes", unicode, env)).status, 200);
  await assertConsensus(env, pckg.genome_id, 1);
});

test("negative zero is rejected before signed values can change during persistence", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const { pckg } = await makeSignedGenome("negative_zero", { keypair: pub });
  const fields = { ...pckg, edge: 0 };
  delete fields.signature;
  const message = ("myelin.pckg.v2\n" + canonical(fields)).replace("s65646765:d0000000000000000", "s65646765:d8000000000000000");
  const signature = bytesToHex(await crypto.subtle.sign("Ed25519", pub.kp.privateKey, new TextEncoder().encode(message)));
  const body = JSON.stringify({ ...fields, signature }).replace('"edge":0', '"edge":-0');
  const response = await worker.fetch(new Request("https://hive.example/v1/genomes", { method: "POST", body }), env);
  assert.equal(response.status, 400);
  assert.equal(kv.map.size, 0);
});

test("stats count signed backend names without inherited object properties", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  for (const [i, backend] of ["__proto__", "constructor"].entries()) {
    const { pckg } = await makeSignedGenome(`backend_name_${i}`, { keypair: pub });
    const signed = await resignGenome(pckg, pub, (g) => { g.hardware.backend = backend; });
    assert.equal((await postJson("/v1/genomes", signed, env)).status, 200);
  }
  const stats = await (await worker.fetch(new Request("https://hive.example/v1/stats"), env)).json();
  assert.equal(stats.backends.__proto__, 1);
  assert.equal(stats.backends.constructor, 1);
});

test("persisted vote field mutations, legacy records and revoked voters never count", async () => {
  const pub = await makeKeypair();
  const voter = await makeKeypair();
  const kv = memoryKv({ pageSize: 1 });
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voter.pubHex}` };
  const pckg = await publishGenome(env, "stored_vote_checks", pub);
  const vote = await makeSignedVote({
    genomeId: pckg.genome_id, codeSha: pckg.payload.code_sha256, kp: voter.kp, pubHex: voter.pubHex,
  });
  const key = `vote:${pckg.genome_id}:${voter.pubHex}`;
  const mutations = [
    { genome_id: "other_id" }, { code_sha256: "b".repeat(64) }, { chip_norm: "another-chip" },
    { gain_pct: 99 }, { gain_pct: -1 }, { gain_pct: 501 }, { gain_pct: "4.5" },
    { voter_pubkey: pub.pubHex }, { signature: "00".repeat(64) }, { signature: null },
  ];
  for (const mutation of mutations) {
    await kv.put(key, JSON.stringify({ ...vote, ...mutation }));
    await assertConsensus(env, pckg.genome_id, 1);
  }
  const legacy = { voter: voter.pubHex, code_sha256: vote.code_sha256, gain_pct: 4.5 };
  for (const raw of [JSON.stringify(legacy), "null", "[]", "{bad", JSON.stringify(vote).replace('"gain_pct":4.5', '"gain_pct":1e309')]) {
    await kv.put(key, raw);
    await assertConsensus(env, pckg.genome_id, 1);
  }
  await kv.put(key, JSON.stringify(vote));
  await kv.put(`vote:${pckg.genome_id}:${voter.pubHex.toUpperCase()}`, JSON.stringify(vote));
  await assertConsensus(env, pckg.genome_id, 2);
  await assertConsensus({ ...env, PUBLISHER_KEYS: pub.pubHex }, pckg.genome_id, 1);
});

test("publisher self-votes and concurrent independent votes count unique signatures", async () => {
  const pub = await makeKeypair();
  const others = await Promise.all([makeKeypair(), makeKeypair()]);
  const kv = memoryKv({ pageSize: 1 });
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: [pub, ...others].map((k) => k.pubHex).join(",") };
  const pckg = await publishGenome(env, "unique_concurrent", pub);
  const snapshot = kv.map.get(`genome:${pckg.genome_id}`);
  const votes = await Promise.all([pub, ...others].map(({ kp, pubHex }) => makeSignedVote({
    genomeId: pckg.genome_id, codeSha: pckg.payload.code_sha256, kp, pubHex,
  })));
  const responses = await Promise.all(votes.map((v) => postJson("/v1/votes", v, env)));
  assert.ok(responses.every((r) => r.status === 200));
  await kv.put(`genome:${pckg.genome_id}`, snapshot);
  await assertConsensus(env, pckg.genome_id, 3);
  const forgedNotes = { ...pckg, hive: { voters: others.map((v) => v.pubHex), verifications: 999 } };
  assert.equal((await (await postJson("/v1/genomes", forgedNotes, env)).json()).verifications, 3);
});

test("publisher keys and source digests must be strings without coercion", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const { pckg } = await makeSignedGenome("typed_fields", { keypair: pub });
  for (const change of [
    (g) => { g.publisher_pubkey = [pub.pubHex]; },
    (g) => { g.payload.code_sha256 = [g.payload.code_sha256]; },
  ]) {
    const signed = await resignGenome(pckg, pub, change);
    assert.equal((await postJson("/v1/genomes", signed, env)).status, 400);
    assert.equal(kv.map.size, 0);
  }
});

test("the Worker accepts fixed genome and vote signature vectors directly", async () => {
  const codeSha = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
  const pckg = {
    schema: "myelin.pckg.v2", genome_id: "canonical_vector_01", publisher_pubkey: VECTOR_PUB_HEX,
    hardware: { backend: "metal", chip_norm: "apple-m4" },
    payload: { source: "x", code_sha256: codeSha }, proof: { bit_exact: true, gain_pct: 12.5 },
    signature: "afe97d375c23b42355a0e7da2e22f83f0c7538099d7f39c7dc3efaaa3b441c992" +
      "252aad6ebd9ba9f965f708188fa5b643f1e6fb9f3c0b8ccfbfbbf2ea3261f0e",
  };
  const vote = {
    genome_id: pckg.genome_id, code_sha256: codeSha, chip_norm: "apple-m4", gain_pct: 12.5,
    voter_pubkey: VECTOR_PUB_HEX,
    signature: "4c3db977b346f7b8787e5892575098287efc1d3190b023b3a3cf67bc1324c4c96" +
      "c916dfbc774656b272b5296549ef3a2329c54b40b50a9fb1f79d6319405510f",
  };
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: VECTOR_PUB_HEX };
  const reordered = Object.fromEntries(Object.entries(pckg).reverse());
  assert.equal((await postJson("/v1/genomes", reordered, env)).status, 200);
  assert.equal((await postJson("/v1/votes", vote, env)).status, 200);
  await assertConsensus(env, pckg.genome_id, 1);
  assert.equal((await postJson("/v1/genomes", { ...pckg, proof: { bit_exact: true, gain_pct: 13 } }, env)).status, 400);
  assert.equal((await postJson("/v1/votes", { ...vote, chip_norm: "changed" }, env)).status, 400);
});

test("fully signed same-id content conflicts preserve the original and votes", async () => {
  const pub = await makeKeypair();
  const other = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${other.pubHex}` };
  const pckg = await publishGenome(env, "signed_conflict", pub);
  const before = new Map(kv.map);
  for (const signed of [
    await resignGenome(pckg, pub, (g) => { g.proof.gain_pct = 10; }),
    await resignGenome(pckg, other, (g) => { g.publisher_pubkey = other.pubHex; }),
  ]) {
    assert.equal((await postJson("/v1/genomes", signed, env)).status, 409);
    assert.deepEqual(kv.map, before);
  }
  assert.equal((await postJson("/v1/genomes", pckg, { ...env, PUBLISHER_KEYS: other.pubHex })).status, 400);
  assert.equal((await postJson("/v1/genomes", pckg, { ...env, PUBLISHER_KEYS: "" })).status, 400);
  assert.deepEqual(kv.map, before);
});

test("vote text and negative zero cannot change signed envelopes during persistence", async () => {
  const pub = await makeKeypair();
  const voter = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: `${pub.pubHex},${voter.pubHex}` };
  const pckg = await publishGenome(env, "vote_encoding", pub);
  const vote = await makeSignedVote({
    genomeId: pckg.genome_id, codeSha: pckg.payload.code_sha256, chipNorm: "\ufffd", kp: voter.kp, pubHex: voter.pubHex,
  });
  assert.equal((await postJson("/v1/votes", { ...vote, chip_norm: "\ud800" }, env)).status, 400);
  const fields = { genome_id: pckg.genome_id, code_sha256: pckg.payload.code_sha256, chip_norm: null, gain_pct: 0 };
  const message = ("myelin.vote.v2\n" + canonical(fields)).replace("d0000000000000000", "d8000000000000000");
  const signature = bytesToHex(await crypto.subtle.sign("Ed25519", voter.kp.privateKey, new TextEncoder().encode(message)));
  const body = JSON.stringify({ ...fields, voter_pubkey: voter.pubHex, signature }).replace('"gain_pct":0', '"gain_pct":-0');
  assert.equal((await worker.fetch(new Request("https://hive.example/v1/votes", { method: "POST", body }), env)).status, 400);
  await assertConsensus(env, pckg.genome_id, 1);
  const optional = await makeSignedVote({
    genomeId: pckg.genome_id, codeSha: pckg.payload.code_sha256, chipNorm: null, kp: voter.kp, pubHex: voter.pubHex,
  });
  delete optional.chip_norm;
  assert.equal((await postJson("/v1/votes", optional, env)).status, 200);
  const stored = JSON.parse(kv.map.get(`vote:${pckg.genome_id}:${voter.pubHex}`));
  assert.equal(stored.chip_norm, null);
  await assertConsensus(env, pckg.genome_id, 2);
});

test("signed vote digests are never coerced and boundary gains survive persistence", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const pckg = await publishGenome(env, "vote_digest_type", pub);
  const before = new Map(kv.map);
  const malformed = await makeSignedVote({
    genomeId: pckg.genome_id, codeSha: [pckg.payload.code_sha256], kp: pub.kp, pubHex: pub.pubHex,
  });
  assert.equal((await postJson("/v1/votes", malformed, env)).status, 409);
  assert.deepEqual(kv.map, before);
  for (const gainPct of [0, 500]) {
    const vote = await makeSignedVote({
      genomeId: pckg.genome_id, codeSha: pckg.payload.code_sha256, gainPct, kp: pub.kp, pubHex: pub.pubHex,
    });
    assert.equal((await postJson("/v1/votes", vote, env)).status, 200);
    assert.deepEqual(JSON.parse(kv.map.get(`vote:${pckg.genome_id}:${pub.pubHex}`)), vote);
    await assertConsensus(env, pckg.genome_id, 1);
  }
});

test("extra genome fields, nested signatures and ASCII object keys remain signed", async () => {
  const pub = await makeKeypair();
  const kv = memoryKv();
  const env = { HIVE_KV: kv, PUBLISHER_KEYS: pub.pubHex };
  const { pckg } = await makeSignedGenome("extra_fields", { keypair: pub });
  const signed = await resignGenome(pckg, pub, (g) => {
    g.extra = { signature: "nested", hive: [null, false, true, 1, 1.5, [], {}] };
  });
  assert.equal((await postJson("/v1/genomes", signed, env)).status, 200);
  const tampered = structuredClone(signed);
  tampered.extra.signature = "changed";
  assert.equal((await postJson("/v1/genomes", tampered, env)).status, 400);
  const nonAsciiKey = { ...signed, "é": 1 };
  assert.equal((await postJson("/v1/genomes", nonAsciiKey, env)).status, 400);
  assert.equal((await postJson("/v1/genomes", { ...signed, hive: { verifications: 99 } }, env)).status, 200);
  await assertConsensus(env, pckg.genome_id, 1);
});
