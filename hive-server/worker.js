/**
 * TensorFold Myelin Hive registry: a Cloudflare Worker with KV.
 * Accepts genomes and votes signed (Ed25519, WebCrypto) by publisher keys pinned in PUBLISHER_KEYS only.
 * A stored genome_id never takes other content. The signed encoding is documented in README.md.
 */

const SCHEMA = "myelin.pckg.v2";
const VOTE_SCHEMA = "myelin.vote.v2";
const MAX_SOURCE_BYTES = 128 * 1024;
const MAX_GENOME_BODY_BYTES = 256 * 1024;
const MAX_VOTE_BODY_BYTES = 16 * 1024;
const MIN_GAIN_PCT = 0;
const MAX_GAIN_PCT = 500;
const GENOME_ID = /^[A-Za-z0-9_-]{1,64}$/;
const HEX64 = /^[0-9a-f]{64}$/;
const UNSIGNED = new Set(["signature", "hive"]);

function isValidGainPct(v) {
  return typeof v === "number" && Number.isFinite(v) && v >= MIN_GAIN_PCT && v <= MAX_GAIN_PCT;
}

function safeGainPct(g) {
  const v = g && typeof g === "object" && g.proof && typeof g.proof === "object" ? g.proof.gain_pct : 0;
  return isValidGainPct(v) ? v : 0;
}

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

function normalizeChip(raw) {
  const s = String(raw || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return s || "unknown-chip";
}

function hardwareNamed(p) {
  const hw = p && typeof p === "object" && p.hardware && typeof p.hardware === "object" && !Array.isArray(p.hardware)
    ? p.hardware
    : null;
  if (!hw || typeof hw.chip_norm !== "string" || typeof hw.backend !== "string") return false;
  return normalizeChip(hw.chip_norm) !== "unknown-chip" && Boolean(normalizeBackend(hw.backend));
}

async function verifyPckg(p, pinned) {
  if (!p || typeof p !== "object" || Array.isArray(p) || p.schema !== SCHEMA) return [false, "unsupported schema"];
  if (typeof p.genome_id !== "string" || !GENOME_ID.test(p.genome_id)) return [false, "invalid genome_id"];
  const pay = p.payload && typeof p.payload === "object" && !Array.isArray(p.payload) ? p.payload : null;
  const proof = p.proof && typeof p.proof === "object" && !Array.isArray(p.proof) ? p.proof : null;
  if (!pay || !proof) return [false, "payload and proof must be objects"];
  const src = typeof pay.source === "string" ? pay.source : "";
  if (!src || new TextEncoder().encode(src).length > MAX_SOURCE_BYTES) return [false, "missing or oversized kernel source"];
  if ((await sha256Hex(src)) !== pay.code_sha256) return [false, "code_sha256 mismatch"];
  if (proof.bit_exact !== true) return [false, "only genomes whose output bytes matched their baseline are accepted"];
  if (!isValidGainPct(proof.gain_pct)) return [false, "proof.gain_pct must be a finite number between 0 and 500"];
  if (!hardwareNamed(p)) return [false, "hardware.chip_norm and hardware.backend are required"];
  const pub = typeof p.publisher_pubkey === "string" ? p.publisher_pubkey.toLowerCase() : "";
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

async function listKeysByPrefix(kv, prefix) {
  if (!kv || typeof kv.list !== "function") return [];
  const names = [];
  const seenCursors = new Set();
  let cursor;
  for (;;) {
    const page = await kv.list(cursor ? { prefix, cursor } : { prefix });
    const keys = page && Array.isArray(page.keys) ? page.keys : [];
    for (const entry of keys) {
      if (entry && typeof entry.name === "string" && entry.name.startsWith(prefix)) names.push(entry.name);
    }
    if (!page || page.list_complete || !page.cursor || seenCursors.has(page.cursor)) break;
    seenCursors.add(page.cursor);
    cursor = page.cursor;
  }
  return names;
}

async function listGenomeIds(kv) {
  const idSet = new Set();
  const rawIdx = await kv.get("index:genomes");
  if (rawIdx) {
    try {
      const idx = JSON.parse(rawIdx);
      if (Array.isArray(idx)) {
        for (const gid of idx) if (typeof gid === "string" && GENOME_ID.test(gid)) idSet.add(gid);
      }
    } catch {
      // Ignore corrupted index; fall through to prefix scan.
    }
  }
  const prefix = "genome:";
  for (const name of await listKeysByPrefix(kv, prefix)) {
    const gid = name.slice(prefix.length);
    if (GENOME_ID.test(gid)) idSet.add(gid);
  }
  return [...idSet];
}

async function collectVoters(kv, gid, g, pinned) {
  const voters = new Set();
  if (g.genome_id !== gid || !(await verifyPckg(g, pinned))[0]) return voters;
  const expectedSha = String((g.payload && typeof g.payload === "object" ? g.payload.code_sha256 : "") || "");
  const shaValid = HEX64.test(expectedSha);
  const pub = g.publisher_pubkey.toLowerCase();
  voters.add(pub);
  // Unsigned legacy hive.voters is display metadata only: consensus counts verified signed vote envelopes.
  if (shaValid) {
    const prefix = `vote:${gid}:`;
    for (const name of await listKeysByPrefix(kv, prefix)) {
      const voter = name.slice(prefix.length).toLowerCase();
      if (!HEX64.test(voter) || !pinned.has(voter)) continue;
      const rawVote = await kv.get(name);
      if (!rawVote) continue;
      let rec;
      try {
        rec = JSON.parse(rawVote);
      } catch {
        continue;
      }
      if (!rec || typeof rec !== "object" || Array.isArray(rec)) continue;
      if (typeof rec.voter_pubkey !== "string" || rec.voter_pubkey.toLowerCase() !== voter) continue;
      if (rec.genome_id !== gid || rec.code_sha256 !== expectedSha) continue;
      if (!isValidGainPct(rec.gain_pct)) continue;
      let msg;
      try {
        msg = voteMessage(rec);
      } catch {
        continue;
      }
      if (await verifyEd25519(voter, msg, rec.signature)) voters.add(voter);
    }
  }
  return voters;
}

async function loadGenomeWithVotes(kv, gid, pinned) {
  const raw = await kv.get(`genome:${gid}`);
  if (!raw) return null;
  let g;
  try {
    g = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!g || typeof g !== "object" || Array.isArray(g) || g.genome_id !== gid) return null;
  const hive = g.hive && typeof g.hive === "object" && !Array.isArray(g.hive) ? { ...g.hive } : {};
  const voters = await collectVoters(kv, gid, g, pinned);
  hive.voters = [...voters];
  hive.verifications = voters.size;
  return { ...g, hive };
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
  if (!request.body || typeof request.body.getReader !== "function") {
    const buf = await request.arrayBuffer().catch(() => null);
    if (!buf) return { tooLarge: false, data: null };
    if (buf.byteLength > maxBytes) return { tooLarge: true, data: null };
    try {
      return { tooLarge: false, data: JSON.parse(new TextDecoder().decode(buf)) };
    } catch {
      return { tooLarge: false, data: null };
    }
  }
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        return { tooLarge: true, data: null };
      }
      chunks.push(value);
    }
  } catch {
    return { tooLarge: false, data: null };
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Already released or canceled.
    }
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return { tooLarge: false, data: JSON.parse(new TextDecoder().decode(out)) };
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

    if (request.method === "GET" && url.pathname.startsWith("/v1/genomes/")) {
      const gid = url.pathname.slice("/v1/genomes/".length);
      if (!GENOME_ID.test(gid)) return json({ ok: false, error: "invalid genome_id" }, 400);
      const genome = await loadGenomeWithVotes(kv, gid, pinned);
      if (!genome) return json({ ok: false, error: "genome not found" }, 404);
      return json({ ok: true, genome });
    }

    if (request.method === "GET" && (url.pathname === "/v1/genomes" || url.pathname === "/v1/stats")) {
      const chip = (url.searchParams.get("chip") || "").trim().toLowerCase();
      const arch = (url.searchParams.get("arch") || "").trim().toLowerCase();
      const backend = normalizeBackend(url.searchParams.get("backend") || "");
      const ids = await listGenomeIds(kv);
      const items = [];
      for (const gid of ids) {
        const g = await loadGenomeWithVotes(kv, gid, pinned);
        if (!g) continue;
        if (chip && String((g.hardware || {}).chip_norm || "").toLowerCase() !== chip) continue;
        if (arch && String((g.target || {}).arch || "").toLowerCase() !== arch) continue;
        if (backend && normalizeBackend((g.hardware || {}).backend || "") !== backend) continue;
        items.push(g);
      }
      items.sort((a, b) => safeGainPct(b) - safeGainPct(a));
      if (url.pathname === "/v1/stats") {
        const chips = [...new Set(items.map((g) => (g.hardware || {}).chip_norm).filter(Boolean))];
        const backends = Object.create(null);
        for (const g of items) {
          const b = normalizeBackend((g.hardware || {}).backend || "") || "unknown";
          backends[b] = (backends[b] || 0) + 1;
        }
        const votes = items.reduce((acc, g) => {
          const n = Number((g.hive || {}).verifications);
          return acc + (Number.isFinite(n) && n >= 0 ? n : 0);
        }, 0);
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
        const existing = await loadGenomeWithVotes(kv, gid, pinned);
        let sameMsg = false;
        if (existing) {
          try {
            sameMsg = existing.signature === pckg.signature && signingMessage(existing) === signingMessage(pckg);
          } catch {
            sameMsg = false;
          }
        }
        if (!sameMsg) {
          return json({ ok: false, error: "genome_id already published with other content" }, 409);
        }
        const existingVotes = Number((existing.hive || {}).verifications);
        return json({ ok: true, genome_id: gid, verifications: Number.isFinite(existingVotes) && existingVotes >= 0 ? existingVotes : 0 });
      }
      const pub = String(pckg.publisher_pubkey).toLowerCase();
      const stored = { ...pckg, hive: { origin: "registry", verifications: 1, voters: [pub], updated_at: Date.now() } };
      await kv.put(`genome:${gid}`, JSON.stringify(stored));
      let idx = [];
      try {
        const parsedIdx = JSON.parse((await kv.get("index:genomes")) || "[]");
        if (Array.isArray(parsedIdx)) idx = parsedIdx;
      } catch {
        idx = [];
      }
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
      if (
        !v ||
        typeof v !== "object" ||
        Array.isArray(v) ||
        typeof v.genome_id !== "string" ||
        typeof v.voter_pubkey !== "string" ||
        typeof v.signature !== "string" ||
        !v.genome_id ||
        !v.voter_pubkey ||
        !v.signature
      ) {
        return json({ ok: false, error: "missing vote fields" }, 400);
      }
      const gid = v.genome_id;
      if (!GENOME_ID.test(gid)) return json({ ok: false, error: "invalid genome_id" }, 400);
      if (!isValidGainPct(v.gain_pct)) return json({ ok: false, error: "gain_pct must be a finite number between 0 and 500" }, 400);
      const voter = String(v.voter_pubkey).toLowerCase();
      if (!pinned.has(voter)) return json({ ok: false, error: "voter key is not pinned on this registry" }, 403);
      let msg;
      try {
        msg = voteMessage(v);
      } catch {
        return json({ ok: false, error: "malformed vote" }, 400);
      }
      if (!(await verifyEd25519(voter, msg, v.signature))) return json({ ok: false, error: "invalid vote Ed25519 signature" }, 400);
      const g = await loadGenomeWithVotes(kv, gid, pinned);
      if (!g) return json({ ok: false, error: "genome not found" }, 404);
      if (!(await verifyPckg(g, pinned))[0]) return json({ ok: false, error: "stored genome is not verified" }, 409);
      const expectedSha = String((g.payload && typeof g.payload === "object" ? g.payload.code_sha256 : "") || "");
      const voteSha = v.code_sha256;
      if (!HEX64.test(expectedSha) || voteSha !== expectedSha) {
        return json({ ok: false, error: "the vote names other code than this genome's" }, 409);
      }
      const now = Date.now();
      const voteRec = {
        genome_id: gid,
        code_sha256: expectedSha,
        chip_norm: v.chip_norm === undefined ? null : v.chip_norm,
        gain_pct: v.gain_pct,
        voter_pubkey: voter,
        signature: v.signature,
      };
      await kv.put(`vote:${gid}:${voter}`, JSON.stringify(voteRec));
      const voters = await collectVoters(kv, gid, g, pinned);
      g.hive = { ...(g.hive || {}), verifications: voters.size, voters: [...voters], updated_at: now };
      await kv.put(`genome:${gid}`, JSON.stringify(g));
      return json({ ok: true, genome_id: gid, verifications: voters.size });
    }

    return json({ ok: false, error: "not found" }, 404);
  },
};
