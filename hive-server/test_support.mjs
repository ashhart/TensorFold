export function bytesToHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function canonical(v) {
  if (v === null) return "n";
  if (v === true) return "t";
  if (v === false) return "f";
  if (typeof v === "number") {
    if (!Number.isFinite(v) || Object.is(v, -0)) throw new Error("signed numbers must be finite, without negative zero");
    const view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, v, false);
    return "d" + bytesToHex(view.buffer);
  }
  if (typeof v === "string") {
    if (/[\uD800-\uDFFF]/u.test(v)) throw new Error("signed strings must contain Unicode scalar values");
    return "s" + bytesToHex(new TextEncoder().encode(v));
  }
  if (Array.isArray(v)) return "[" + v.map(canonical).join(",") + "]";
  if (typeof v !== "object") throw new Error("unsignable value");
  const keys = Object.keys(v).sort();
  for (const k of keys) if (!/^[\x00-\x7f]*$/.test(k)) throw new Error("signed keys are ASCII");
  return "{" + keys.map((k) => "s" + bytesToHex(new TextEncoder().encode(k)) + ":" + canonical(v[k])).join(",") + "}";
}

export function memoryKv({ pageSize = 1000, withList = true } = {}) {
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

export async function makeKeypair() {
  const kp = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
  const pubHex = bytesToHex(await crypto.subtle.exportKey("raw", kp.publicKey));
  return { kp, pubHex };
}

export async function makeSignedGenome(genomeId = "genome_proto_test_01", { gainPct = 4.5, keypair } = {}) {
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

export async function makeSignedVote({ genomeId, codeSha, chipNorm = "apple-m4", gainPct = 4.5, kp, pubHex }) {
  const fields = { genome_id: genomeId, code_sha256: codeSha, chip_norm: chipNorm, gain_pct: gainPct };
  const msg = "myelin.vote.v2\n" + canonical(fields);
  const sigHex = bytesToHex(await crypto.subtle.sign("Ed25519", kp.privateKey, new TextEncoder().encode(msg)));
  return { ...fields, voter_pubkey: pubHex, signature: sigHex };
}
