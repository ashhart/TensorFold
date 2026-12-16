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

function memoryKv() {
  const map = new Map();
  return {
    map,
    async get(k) {
      return map.has(k) ? map.get(k) : null;
    },
    async put(k, v) {
      map.set(k, v);
    },
  };
}

async function makeSignedGenome(genomeId = "genome_proto_test_01") {
  const kp = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
  const pubHex = bytesToHex(await crypto.subtle.exportKey("raw", kp.publicKey));
  const source = "kernel void tf_test_kernel() {}\n";
  const codeSha = bytesToHex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(source)));
  const pckg = {
    schema: "myelin.pckg.v2",
    genome_id: genomeId,
    published_at: "2026-12-16T00:00:00Z",
    publisher_pubkey: pubHex,
    hardware: { backend: "metal", chip_norm: "apple-m4" },
    target: { arch: "qwen", n: 4096, k: 4096, phase: "decode" },
    payload: { source, code_sha256: codeSha },
    proof: { bit_exact: true, gain_pct: 4.5 },
  };
  const msg = "myelin.pckg.v2\n" + canonical(pckg);
  const sigHex = bytesToHex(await crypto.subtle.sign("Ed25519", kp.privateKey, new TextEncoder().encode(msg)));
  return { pckg: { ...pckg, signature: sigHex }, pubHex };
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
