/**
 * TensorFold Global Myelin Hive — Cloudflare Worker + KV Registry (hive.tensorfold.dev)
 * Verifies SHA-256 payload/bundle integrity AND RFC 8032 Ed25519 signatures via WebCrypto.
 */

const SCHEMA = "myelin.pckg.v1";
const MAX_SOURCE_BYTES = 128 * 1024;
const RATE_WINDOW_MS = 60_000;
const RATE_MAX_WRITES = 30;
const ipHits = new Map();

function hexToBytes(hex) {
  if (typeof hex !== "string" || hex.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(hex)) return null;
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function bytesToHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return bytesToHex(digest);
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

async function computeBundleSha(p) {
  const hw = p.hardware || {};
  const tgt = p.target || {};
  const pay = p.payload || {};
  const prf = p.proof || {};
  const gain = Number(prf.gain_pct || 0).toFixed(2);
  const exact = prf.bit_exact ? "true" : "false";
  const raw = `${SCHEMA}|${hw.chip_norm || ""}|${tgt.arch || ""}|${tgt.kind || ""}|${tgt.role || ""}|${pay.dna || ""}|${pay.code_sha256 || ""}|${prf.receipt_hash || ""}|${gain}|${exact}`;
  return sha256Hex(raw);
}

async function verifyPckg(p) {
  if (!p || typeof p !== "object" || p.schema !== SCHEMA) return [false, "unsupported schema"];
  const pay = p.payload || {};
  const prf = p.proof || {};
  const src = String(pay.source || "");
  if (!src || src.length > MAX_SOURCE_BYTES) return [false, "missing or oversized kernel source"];
  if (!prf.bit_exact) return [false, "only strict 0-ULP bit-exact genomes admitted"];
  const actualCode = await sha256Hex(src);
  if (actualCode !== String(pay.code_sha256 || "")) return [false, "code_sha256 mismatch"];
  const expectedBundle = await computeBundleSha(p);
  if (prf.bundle_sha256 && expectedBundle !== String(prf.bundle_sha256)) return [false, "bundle_sha256 mismatch"];
  if (!p.publisher_pubkey || !p.signature) return [false, "Ed25519 publisher_pubkey and signature required"];
  const signMsg = `${SCHEMA}|${expectedBundle}|${actualCode}`;
  if (!(await verifyEd25519(p.publisher_pubkey, signMsg, p.signature))) return [false, "invalid Ed25519 signature"];
  return [true, "ok"];
}

function checkRateLimit(ip) {
  const now = Date.now();
  const prev = (ipHits.get(ip) || []).filter((t) => now - t < RATE_WINDOW_MS);
  if (prev.length >= RATE_MAX_WRITES) return false;
  prev.push(now);
  ipHits.set(ip, prev);
  return true;
}

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
    },
  });
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return json({ ok: true });
    const url = new URL(request.url);
    const kv = env.HIVE_KV;

    if (request.method === "GET" && url.pathname === "/v1/health") {
      return json({ ok: true, service: "tensorfold-myelin-hive", schema: SCHEMA, ed25519: true });
    }

    if (request.method === "GET" && (url.pathname === "/v1/genomes" || url.pathname === "/v1/stats")) {
      const chip = (url.searchParams.get("chip") || "").trim().toLowerCase();
      const arch = (url.searchParams.get("arch") || "").trim().toLowerCase();
      const idxRaw = (await kv.get("index:genomes")) || "[]";
      const ids = JSON.parse(idxRaw);
      const items = [];
      for (const gid of ids) {
        const raw = await kv.get(`genome:${gid}`);
        if (!raw) continue;
        const g = JSON.parse(raw);
        if (chip && String((g.hardware || {}).chip_norm || "").toLowerCase() !== chip) continue;
        if (arch && String((g.target || {}).arch || "").toLowerCase() !== arch) continue;
        items.push(g);
      }
      items.sort((a, b) => Number((b.proof || {}).gain_pct || 0) - Number((a.proof || {}).gain_pct || 0));
      if (url.pathname === "/v1/stats") {
        const chips = [...new Set(items.map((g) => (g.hardware || {}).chip_norm).filter(Boolean))];
        const votes = items.reduce((acc, g) => acc + Number((g.hive || {}).verifications || 1), 0);
        return json({ ok: true, total_genomes: items.length, chips, total_verifications: votes });
      }
      return json({ genomes: items });
    }

    if (request.method === "POST" && url.pathname === "/v1/genomes") {
      const ip = request.headers.get("CF-Connecting-IP") || "anon";
      if (!checkRateLimit(ip)) return json({ ok: false, error: "rate limit exceeded" }, 429);
      const pckg = await request.json().catch(() => null);
      const [ok, why] = await verifyPckg(pckg);
      if (!ok) return json({ ok: false, error: why }, 400);
      const gid = String(pckg.genome_id || "");
      if (!gid || gid.length > 64) return json({ ok: false, error: "invalid genome_id" }, 400);

      const existingRaw = await kv.get(`genome:${gid}`);
      const existing = existingRaw ? JSON.parse(existingRaw) : null;
      const voters = new Set((existing && existing.hive && existing.hive.voters) || [pckg.publisher_pubkey]);
      voters.add(pckg.publisher_pubkey);
      const stored = { ...pckg, hive: { origin: "registry", verifications: voters.size, voters: [...voters], updated_at: Date.now() } };
      await kv.put(`genome:${gid}`, JSON.stringify(stored));
      if (!existing) {
        const idx = JSON.parse((await kv.get("index:genomes")) || "[]");
        if (!idx.includes(gid)) {
          idx.push(gid);
          await kv.put("index:genomes", JSON.stringify(idx));
        }
      }
      return json({ ok: true, genome_id: gid, verifications: voters.size });
    }

    if (request.method === "POST" && url.pathname === "/v1/votes") {
      const ip = request.headers.get("CF-Connecting-IP") || "anon";
      if (!checkRateLimit(ip)) return json({ ok: false, error: "rate limit exceeded" }, 429);
      const v = await request.json().catch(() => null);
      if (!v || !v.genome_id || !v.voter_pubkey || !v.signature) return json({ ok: false, error: "missing vote fields" }, 400);
      const msg = `myelin.vote.v1|${v.genome_id}|${v.chip_norm || ""}|${Number(v.gain_pct || 0).toFixed(2)}`;
      if (!(await verifyEd25519(v.voter_pubkey, msg, v.signature))) return json({ ok: false, error: "invalid vote Ed25519 signature" }, 400);
      const raw = await kv.get(`genome:${v.genome_id}`);
      if (!raw) return json({ ok: false, error: "genome not found" }, 404);
      const g = JSON.parse(raw);
      const voters = new Set((g.hive && g.hive.voters) || []);
      voters.add(v.voter_pubkey);
      g.hive = { ...(g.hive || {}), verifications: voters.size, voters: [...voters], updated_at: Date.now() };
      await kv.put(`genome:${v.genome_id}`, JSON.stringify(g));
      return json({ ok: true, genome_id: v.genome_id, verifications: voters.size });
    }

    return json({ ok: false, error: "not found" }, 404);
  },
};
