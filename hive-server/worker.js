/**
 * TensorFold Myelin Hive registry: a Cloudflare Worker with KV.
 * Accepts genomes and votes signed (Ed25519, WebCrypto) by publisher keys pinned in PUBLISHER_KEYS only.
 * A stored genome_id never takes other content. The signed encoding is web/tensorfold_web/myelin_hive.py's.
 */

const SCHEMA = "myelin.pckg.v2";
const VOTE_SCHEMA = "myelin.vote.v2";
const MAX_SOURCE_BYTES = 128 * 1024;
const MAX_GENOME_BODY_BYTES = 256 * 1024;
const MAX_VOTE_BODY_BYTES = 16 * 1024;
const GENOME_ID = /^[A-Za-z0-9_-]{1,64}$/;
const UNSIGNED = new Set(["signature", "hive"]);

function hexToBytes(hex) {
  if (typeof hex !== "string" || hex.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(hex)) return null;
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function bytesToHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Hex(text) {
  return bytesToHex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
}

// The signed encoding: typed values, UTF-8 hex strings, float64 bits for every number, sorted ASCII keys.
function canonical(v) {
  if (v === null) return "n";
  if (v === true) return "t";
  if (v === false) return "f";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) throw new Error("a signed number must be finite");
    const view = new DataView(new ArrayBuffer(8));
    view.setFloat64(0, v, false);
    return "d" + bytesToHex(view.buffer);
  }
  if (typeof v === "string") return "s" + bytesToHex(new TextEncoder().encode(v));
  if (Array.isArray(v)) return "[" + v.map(canonical).join(",") + "]";
  if (typeof v === "object") {
    const keys = Object.keys(v).sort();
    for (const k of keys) if (!/^[\x00-\x7f]*$/.test(k)) throw new Error("signed keys are ASCII");
    return "{" + keys.map((k) => "s" + bytesToHex(new TextEncoder().encode(k)) + ":" + canonical(v[k])).join(",") + "}";
  }
  throw new Error("unsignable value");
}

function signingMessage(p) {
  const signed = Object.create(null);
  for (const k of Object.keys(p)) if (!UNSIGNED.has(k)) signed[k] = p[k];
  return SCHEMA + "\n" + canonical(signed);
}

function voteMessage(v) {
  const f = { genome_id: v.genome_id, code_sha256: v.code_sha256, chip_norm: v.chip_norm, gain_pct: v.gain_pct };
  for (const k of Object.keys(f)) if (f[k] === undefined) f[k] = null;
  return VOTE_SCHEMA + "\n" + canonical(f);
}

function pinnedKeys(env) {
  return new Set(String(env.PUBLISHER_KEYS || "").split(",").map((k) => k.trim().toLowerCase()).filter((k) => /^[0-9a-f]{64}$/.test(k)));
}

async function verifyEd25519(pubkeyHex, msgText, sigHex) {
  const pk = hexToBytes(pubkeyHex);
  const sig = hexToBytes(sigHex);
  if (!pk || !sig || pk.length !== 32 || sig.length !== 64) return false;
  try {
    const key = await crypto.subtle.importKey("raw", pk, { name: "Ed25519" }, false, ["verify"]);
    return await crypto.subtle.verify("Ed25519", key, sig, new TextEncoder().encode(msgText));
  } catch {
    return false;
  }
}

async function verifyPckg(p, pinned) {
  if (!p || typeof p !== "object" || Array.isArray(p) || p.schema !== SCHEMA) return [false, "unsupported schema"];
  if (!GENOME_ID.test(String(p.genome_id || ""))) return [false, "invalid genome_id"];
  const pay = p.payload || {};
  const src = String(pay.source || "");
  if (!src || new TextEncoder().encode(src).length > MAX_SOURCE_BYTES) return [false, "missing or oversized kernel source"];
  if ((await sha256Hex(src)) !== String(pay.code_sha256 || "")) return [false, "code_sha256 mismatch"];
  if ((p.proof || {}).bit_exact !== true) return [false, "only genomes whose output bytes matched their baseline are accepted"];
  const pub = String(p.publisher_pubkey || "").toLowerCase();
  if (!pub || !p.signature) return [false, "unsigned genome: a publisher_pubkey and signature are required"];
  if (!pinned.has(pub)) return [false, "publisher key is not pinned on this registry"];
  let msg;
  try {
    msg = signingMessage(p);
  } catch {
    return [false, "malformed signed fields"];
  }
  if (!(await verifyEd25519(pub, msg, p.signature))) return [false, "invalid Ed25519 signature"];
  return [true, "ok"];
}

function normalizeBackend(raw) {
  const val = String(raw || "").trim().toLowerCase();
  if (val.startsWith("metal")) return "metal";
  if (val.startsWith("cuda")) return "cuda";
  if (val.startsWith("rocm") || val.startsWith("hip")) return "rocm";
  return val;
}

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
    },
  });
}

async function readJsonBody(request, maxBytes) {
  const clen = Number(request.headers.get("content-length") || "0");
  if (Number.isFinite(clen) && clen > maxBytes) return { tooLarge: true, data: null };
  const buf = await request.arrayBuffer().catch(() => null);
  if (!buf) return { tooLarge: false, data: null };
  if (buf.byteLength > maxBytes) return { tooLarge: true, data: null };
  try {
    return { tooLarge: false, data: JSON.parse(new TextDecoder().decode(buf)) };
  } catch {
    return { tooLarge: false, data: null };
  }
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return json({ ok: true });
    const url = new URL(request.url);
    const kv = env.HIVE_KV;
    const pinned = pinnedKeys(env);

    if (request.method === "GET" && url.pathname === "/v1/health") {
      return json({ ok: true, service: "tensorfold-myelin-hive", schema: SCHEMA, pinned_publishers: pinned.size });
    }

    if (request.method === "GET" && (url.pathname === "/v1/genomes" || url.pathname === "/v1/stats")) {
      const chip = (url.searchParams.get("chip") || "").trim().toLowerCase();
      const arch = (url.searchParams.get("arch") || "").trim().toLowerCase();
      const backend = normalizeBackend(url.searchParams.get("backend") || "");
      const ids = JSON.parse((await kv.get("index:genomes")) || "[]");
      const items = [];
      for (const gid of ids) {
        const raw = await kv.get(`genome:${gid}`);
        if (!raw) continue;
        const g = JSON.parse(raw);
        if (chip && String((g.hardware || {}).chip_norm || "").toLowerCase() !== chip) continue;
        if (arch && String((g.target || {}).arch || "").toLowerCase() !== arch) continue;
        if (backend && normalizeBackend((g.hardware || {}).backend || "") !== backend) continue;
        items.push(g);
      }
      items.sort((a, b) => Number((b.proof || {}).gain_pct || 0) - Number((a.proof || {}).gain_pct || 0));
      if (url.pathname === "/v1/stats") {
        const chips = [...new Set(items.map((g) => (g.hardware || {}).chip_norm).filter(Boolean))];
        const backends = {};
        for (const g of items) {
          const b = normalizeBackend((g.hardware || {}).backend || "") || "unknown";
          backends[b] = (backends[b] || 0) + 1;
        }
        const votes = items.reduce((acc, g) => acc + Number((g.hive || {}).verifications || 1), 0);
        return json({ ok: true, total_genomes: items.length, chips, backends, total_verifications: votes });
      }
      return json({ genomes: items });
    }

    if (request.method === "POST" && url.pathname === "/v1/genomes") {
      const parsed = await readJsonBody(request, MAX_GENOME_BODY_BYTES);
      if (parsed.tooLarge) return json({ ok: false, error: "request body too large" }, 413);
      const pckg = parsed.data;
      const [ok, why] = await verifyPckg(pckg, pinned);
      if (!ok) return json({ ok: false, error: why }, 400);
      const gid = String(pckg.genome_id);
      const existingRaw = await kv.get(`genome:${gid}`);
      if (existingRaw) {
        const existing = JSON.parse(existingRaw);
        if (existing.signature !== pckg.signature || signingMessage(existing) !== signingMessage(pckg)) {
          return json({ ok: false, error: "genome_id already published with other content" }, 409);
        }
        return json({ ok: true, genome_id: gid, verifications: Number((existing.hive || {}).verifications || 1) });
      }
      const pub = String(pckg.publisher_pubkey).toLowerCase();
      const stored = { ...pckg, hive: { origin: "registry", verifications: 1, voters: [pub], updated_at: Date.now() } };
      await kv.put(`genome:${gid}`, JSON.stringify(stored));
      const idx = JSON.parse((await kv.get("index:genomes")) || "[]");
      if (!idx.includes(gid)) {
        idx.push(gid);
        await kv.put("index:genomes", JSON.stringify(idx));
      }
      return json({ ok: true, genome_id: gid, verifications: 1 });
    }

    if (request.method === "POST" && url.pathname === "/v1/votes") {
      const parsed = await readJsonBody(request, MAX_VOTE_BODY_BYTES);
      if (parsed.tooLarge) return json({ ok: false, error: "request body too large" }, 413);
      const v = parsed.data;
      if (!v || !v.genome_id || !v.voter_pubkey || !v.signature) return json({ ok: false, error: "missing vote fields" }, 400);
      const voter = String(v.voter_pubkey).toLowerCase();
      if (!pinned.has(voter)) return json({ ok: false, error: "voter key is not pinned on this registry" }, 403);
      let msg;
      try {
        msg = voteMessage(v);
      } catch {
        return json({ ok: false, error: "malformed vote" }, 400);
      }
      if (!(await verifyEd25519(voter, msg, v.signature))) return json({ ok: false, error: "invalid vote Ed25519 signature" }, 400);
      const raw = await kv.get(`genome:${v.genome_id}`);
      if (!raw) return json({ ok: false, error: "genome not found" }, 404);
      const g = JSON.parse(raw);
      if (String(v.code_sha256 || "") !== String((g.payload || {}).code_sha256 || "")) {
        return json({ ok: false, error: "the vote names other code than this genome's" }, 409);
      }
      const voters = new Set((g.hive && g.hive.voters) || []);
      voters.add(voter);
      g.hive = { ...(g.hive || {}), verifications: voters.size, voters: [...voters], updated_at: Date.now() };
      await kv.put(`genome:${v.genome_id}`, JSON.stringify(g));
      return json({ ok: true, genome_id: v.genome_id, verifications: voters.size });
    }

    return json({ ok: false, error: "not found" }, 404);
  },
};
