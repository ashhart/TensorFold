// Bit-exact Qwen27 BF16 top-k + binary64 keyed sampler and safe pick-to-id copy.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint Q27_SLICES = 32u;
constant constexpr uint Q27_KMAX = 64u;
constant constexpr uint Q27_INVALID = 0xffffffffu;

struct Q27Pick { uint token, nonfinite; };
struct Q27SliceCand { ushort word, pad; uint id; };
struct Q27SampleRule {
  uint seed_lo, seed_hi, pos_lo, pos_hi;
  ulong temp_bits, top_p_bits, min_log_bits;
  uint top_k, vocab, stride, row_in, pick_out, has_min_p;
};
struct Q27CopyArgs { uint from_slot, vocab; };

static inline ushort q27_bf16_key(ushort w) {
  return (w & 0x8000u) ? ushort(0u - w) : ushort(w ^ 0x8000u);
}

static inline bool q27_better(ushort ka, uint ida, ushort kb, uint idb) {
  return (ka > kb) || (ka == kb && ida < idb);
}

// Pass 1: 32 slices x 256 threads per row find exact top-k BF16 candidates and detect nonfinite words.
kernel void tf_q27_bf16_topk_slices(const device ushort* logits [[buffer(0)]],
                                    const device Q27SampleRule* rules [[buffer(1)]],
                                    device Q27SliceCand* cands [[buffer(2)]],
                                    device uint* slice_nf [[buffer(3)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_threadgroup]]) {
  const uint slice = gid.x;
  const uint job = gid.y;
  const Q27SampleRule r = rules[job];
  const uint k = min(r.top_k, min(Q27_KMAX, r.vocab));
  const uint slice_len = (r.vocab + Q27_SLICES - 1u) / Q27_SLICES;
  const uint begin = min(slice * slice_len, r.vocab);
  const uint end = min(begin + slice_len, r.vocab);
  const device ushort* row = logits + ulong(r.row_in) * ulong(r.stride);

  threadgroup ushort tg_key[256];
  threadgroup ushort tg_word[256];
  threadgroup uint tg_id[256];
  threadgroup uint tg_lane[256];
  threadgroup uint tg_nf[256];

  ushort my_key = 0u, my_word = 0u;
  uint my_id = Q27_INVALID, nf = 0u;
  for (uint t = begin + lane; t < end; t += 256u) {
    const ushort w = row[t];
    if ((w & 0x7f80u) == 0x7f80u) {
      nf = 1u;
    } else {
      const ushort kw = q27_bf16_key(w);
      if (my_id == Q27_INVALID || q27_better(kw, t, my_key, my_id)) {
        my_key = kw; my_word = w; my_id = t;
      }
    }
  }
  tg_nf[lane] = nf;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 128u; step > 0u; step >>= 1u) {
    if (lane < step) tg_nf[lane] |= tg_nf[lane + step];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0u) slice_nf[job * Q27_SLICES + slice] = tg_nf[0];

  const uint base_out = (job * Q27_SLICES + slice) * Q27_KMAX;
  for (uint rank = 0u; rank < k; rank++) {
    tg_key[lane] = my_key;
    tg_word[lane] = my_word;
    tg_id[lane] = my_id;
    tg_lane[lane] = lane;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 128u; step > 0u; step >>= 1u) {
      if (lane < step) {
        const uint oid = tg_id[lane + step];
        const ushort okey = tg_key[lane + step];
        if (oid != Q27_INVALID && (tg_id[lane] == Q27_INVALID || q27_better(okey, oid, tg_key[lane], tg_id[lane]))) {
          tg_key[lane] = okey;
          tg_word[lane] = tg_word[lane + step];
          tg_id[lane] = oid;
          tg_lane[lane] = tg_lane[lane + step];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ushort win_key = tg_key[0];
    const ushort win_word = tg_word[0];
    const uint win_id = tg_id[0];
    const uint win_lane = tg_lane[0];
    if (lane == 0u) cands[base_out + rank] = { win_word, 0u, win_id };
    if (lane == win_lane && win_id != Q27_INVALID) {
      ushort nk = 0u, nw = 0u;
      uint nid = Q27_INVALID;
      for (uint t = begin + lane; t < end; t += 256u) {
        const ushort w = row[t];
        if ((w & 0x7f80u) == 0x7f80u) continue;
        const ushort kw = q27_bf16_key(w);
        if (kw > win_key || (kw == win_key && t <= win_id)) continue;
        if (nid == Q27_INVALID || q27_better(kw, t, nk, nid)) {
          nk = kw; nw = w; nid = t;
        }
      }
      my_key = nk; my_word = nw; my_id = nid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Exact IEEE-754 binary64 software arithmetic on Metal ulong.
static inline ulong f64_neg(ulong a) { return a ^ (1ULL << 63); }
static inline bool f64_is_nan(ulong a) { return (a & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL; }
static inline bool f64_is_zero(ulong a) { return (a & 0x7fffffffffffffffULL) == 0ULL; }

static inline bool f64_gt(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  if (f64_is_zero(a) && f64_is_zero(b)) return false;
  long sa = (a >> 63) ? -long(a & 0x7fffffffffffffffULL) : long(a);
  long sb = (b >> 63) ? -long(b & 0x7fffffffffffffffULL) : long(b);
  return sa > sb;
}
static inline bool f64_lt(ulong a, ulong b) { return f64_gt(b, a); }
static inline bool f64_ge(ulong a, ulong b) { return !(f64_is_nan(a) || f64_is_nan(b)) && !f64_gt(b, a); }

static inline ulong f64_pack_rne(ulong sign, int exp, ulong sig_grs) {
  if (sig_grs == 0ULL) return sign;
  if (exp <= 0) {
    int shift = 1 - exp;
    if (shift >= 58) return sign;
    ulong sticky = (sig_grs & ((1ULL << shift) - 1ULL)) != 0ULL ? 1ULL : 0ULL;
    sig_grs = (sig_grs >> shift) | sticky;
    exp = 0;
  }
  ulong grs = sig_grs & 7ULL;
  ulong mant = sig_grs >> 3;
  if (grs > 4ULL || (grs == 4ULL && (mant & 1ULL))) {
    mant += 1ULL;
    if (exp == 0) { if (mant == (1ULL << 52)) exp = 1; }
    else if (mant == (1ULL << 53)) { mant >>= 1; exp += 1; }
  }
  if (exp >= 2047) return sign | 0x7ff0000000000000ULL;
  return sign | (ulong(exp) << 52) | (mant & 0x000fffffffffffffULL);
}

static inline void f64_unpack(ulong a, thread ulong& sign, thread int& exp, thread ulong& mant) {
  sign = a & (1ULL << 63);
  int e = int((a >> 52) & 0x7ffULL);
  ulong m = a & 0x000fffffffffffffULL;
  if (e == 0) {
    if (m == 0ULL) { exp = 0; mant = 0ULL; return; }
    uint lz = uint(clz(m)) - 11u;
    mant = m << lz; exp = 1 - int(lz);
  } else {
    exp = e; mant = m | (1ULL << 52);
  }
}

static inline ulong f64_add(ulong a, ulong b) {
  ulong sa = a & (1ULL << 63), sb = b & (1ULL << 63);
  ulong ea = (a >> 52) & 0x7ffULL, eb = (b >> 52) & 0x7ffULL;
  if (ea == 0x7ffULL || eb == 0x7ffULL) {
    if (f64_is_nan(a) || f64_is_nan(b)) return 0x7ff8000000000000ULL;
    if (ea == 0x7ffULL && eb == 0x7ffULL) return (sa == sb) ? a : 0x7ff8000000000000ULL;
    return (ea == 0x7ffULL) ? a : b;
  }
  if (f64_is_zero(a)) return f64_is_zero(b) ? (sa & sb) : b;
  if (f64_is_zero(b)) return a;
  ulong s1, s2, m1, m2; int e1, e2;
  f64_unpack(a, s1, e1, m1); f64_unpack(b, s2, e2, m2);
  if (e1 < e2 || (e1 == e2 && m1 < m2)) {
    ulong t = s1; s1 = s2; s2 = t;
    int te = e1; e1 = e2; e2 = te;
    t = m1; m1 = m2; m2 = t;
  }
  int diff = e1 - e2;
  ulong g1 = m1 << 3, g2 = 0ULL;
  if (diff == 0) g2 = m2 << 3;
  else if (diff < 56) {
    ulong m2s = m2 << 3;
    g2 = (m2s >> diff) | ((m2s & ((1ULL << diff) - 1ULL)) != 0ULL ? 1ULL : 0ULL);
  } else g2 = (m2 != 0ULL) ? 1ULL : 0ULL;
  if (s1 == s2) {
    ulong sum = g1 + g2;
    if (sum >= (1ULL << 56)) { sum = (sum >> 1) | (sum & 1ULL); e1 += 1; }
    return f64_pack_rne(s1, e1, sum);
  }
  ulong d = g1 - g2;
  if (d == 0ULL) return 0ULL;
  uint lz = uint(clz(d));
  if (lz > 8u) { uint sh = lz - 8u; d <<= sh; e1 -= int(sh); }
  return f64_pack_rne(s1, e1, d);
}

static inline ulong f64_sub(ulong a, ulong b) { return f64_add(a, f64_neg(b)); }

static inline ulong q27_mulhi(ulong a, ulong b) {
  const ulong a0 = a & 0xffffffffULL, a1 = a >> 32;
  const ulong b0 = b & 0xffffffffULL, b1 = b >> 32;
  const ulong p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const ulong mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
  return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static inline ulong f64_mul(ulong a, ulong b) {
  ulong s = (a ^ b) & (1ULL << 63);
  ulong ea = (a >> 52) & 0x7ffULL, eb = (b >> 52) & 0x7ffULL;
  if (ea == 0x7ffULL || eb == 0x7ffULL) {
    if (f64_is_nan(a) || f64_is_nan(b) || f64_is_zero(a) || f64_is_zero(b)) return 0x7ff8000000000000ULL;
    return s | 0x7ff0000000000000ULL;
  }
  if (f64_is_zero(a) || f64_is_zero(b)) return s;
  ulong s1, s2, m1, m2; int e1, e2;
  f64_unpack(a, s1, e1, m1); f64_unpack(b, s2, e2, m2);
  ulong a64 = m1 << 5, b64 = m2 << 6;
  ulong hi = q27_mulhi(a64, b64), lo = a64 * b64;
  int exp = e1 + e2 - 1023;
  ulong sig;
  if (hi >= (1ULL << 52)) {
    exp += 1;
    sig = (hi << 3) | (lo >> 61) | ((lo & ((1ULL << 61) - 1ULL)) != 0ULL ? 1ULL : 0ULL);
  } else {
    sig = (hi << 4) | (lo >> 60) | ((lo & ((1ULL << 60) - 1ULL)) != 0ULL ? 1ULL : 0ULL);
  }
  return f64_pack_rne(s, exp, sig);
}

static inline ulong f64_div(ulong a, ulong b) {
  ulong s = (a ^ b) & (1ULL << 63);
  ulong ea = (a >> 52) & 0x7ffULL, eb = (b >> 52) & 0x7ffULL;
  if (ea == 0x7ffULL || eb == 0x7ffULL) {
    if (f64_is_nan(a) || f64_is_nan(b) || (ea == 0x7ffULL && eb == 0x7ffULL)) return 0x7ff8000000000000ULL;
    return (ea == 0x7ffULL) ? (s | 0x7ff0000000000000ULL) : s;
  }
  if (f64_is_zero(b)) return f64_is_zero(a) ? 0x7ff8000000000000ULL : (s | 0x7ff0000000000000ULL);
  if (f64_is_zero(a)) return s;
  ulong s1, s2, m1, m2; int e1, e2;
  f64_unpack(a, s1, e1, m1); f64_unpack(b, s2, e2, m2);
  int exp = e1 - e2 + 1023;
  if (m1 < m2) { m1 <<= 1; exp -= 1; }
  ulong rem = m1, q = 0ULL;
  for (int i = 0; i < 55; i++) {
    q <<= 1;
    if (rem >= m2) { rem -= m2; q |= 1ULL; }
    rem <<= 1;
  }
  return f64_pack_rne(s, exp, (q << 1) | (rem != 0ULL ? 1ULL : 0ULL));
}

static inline ulong bf16_to_f64(ushort w) {
  ulong s = ulong(w & 0x8000u) << 48;
  uint e = (w >> 7) & 0xffu;
  ulong m = ulong(w & 0x7fu);
  if (e == 0u) {
    if (m == 0ULL) return s;
    uint lz = uint(clz(m)) - 56u;
    int exp = (1 - 127 + 1023) - int(lz);
    return s | (ulong(exp) << 52) | (((m << lz) & 0x7fu) << 45);
  }
  if (e == 0xffu) return s | 0x7ff0000000000000ULL | (m << 45);
  return s | (ulong(int(e) - 127 + 1023) << 52) | (m << 45);
}

static inline ulong f64_from_i32(int n) {
  if (n == 0) return 0ULL;
  ulong s = (n < 0) ? (1ULL << 63) : 0ULL;
  ulong v = (n < 0) ? ulong(-long(n)) : ulong(n);
  uint lz = uint(clz(v));
  int exp = 1023 + int(63u - lz);
  ulong mant = (lz == 63u) ? 0ULL : ((v << (lz + 1u)) >> 12);
  return s | (ulong(exp) << 52) | mant;
}

static inline int f64_to_i32_round(ulong a) {
  ulong sa = a & (1ULL << 63);
  int e = int((a >> 52) & 0x7ffULL) - 1023;
  if (e < -1) return 0;
  ulong m = (a & 0x000fffffffffffffULL) | (1ULL << 52);
  if (e >= 30) return sa ? -1000000 : 1000000;
  int sh = 52 - e;
  ulong iv = (m + (1ULL << (sh - 1))) >> sh;
  return sa ? -int(iv) : int(iv);
}

static inline ulong f64_scale_exp2(ulong a, int k) {
  if (f64_is_zero(a)) return a;
  ulong s, m; int e;
  f64_unpack(a, s, e, m);
  return f64_pack_rne(s, e + k, m << 3);
}

constant ulong Q27_EXP_HI[32] = {
  0x3ff0000000000000ULL, 0x3ff059b0d3158574ULL, 0x3ff0b5586cf9890fULL, 0x3ff11301d0125b51ULL,
  0x3ff172b83c7d517bULL, 0x3ff1d4873168b9aaULL, 0x3ff2387a6e756238ULL, 0x3ff29e9df51fdee1ULL,
  0x3ff306fe0a31b715ULL, 0x3ff371a7373aa9cbULL, 0x3ff3dea64c123422ULL, 0x3ff44e086061892dULL,
  0x3ff4bfdad5362a27ULL, 0x3ff5342b569d4f82ULL, 0x3ff5ab07dd485429ULL, 0x3ff6247eb03a5585ULL,
  0x3ff6a09e667f3bcdULL, 0x3ff71f75e8ec5f74ULL, 0x3ff7a11473eb0187ULL, 0x3ff82589994cce13ULL,
  0x3ff8ace5422aa0dbULL, 0x3ff93737b0cdc5e5ULL, 0x3ff9c49182a3f090ULL, 0x3ffa5503b23e255dULL,
  0x3ffae89f995ad3adULL, 0x3ffb7f76f2fb5e47ULL, 0x3ffc199bdd85529cULL, 0x3ffcb720dcef9069ULL,
  0x3ffd5818dcfba487ULL, 0x3ffdfc97337b9b5fULL, 0x3ffea4afa2a490daULL, 0x3fff50765b6e4540ULL,
};
constant ulong Q27_EXP_LO[32] = {
  0x0000000000000000ULL, 0x3c8d73e2a475b465ULL, 0x3c98a62e4adc610bULL, 0xbc96c51039449b3aULL,
  0xbc819041b9d78a76ULL, 0x3c9e016e00a2643cULL, 0x3c99b07eb6c70573ULL, 0x3c8612e8afad1255ULL,
  0x3c86f46ad23182e4ULL, 0xbc963aeabf42eae2ULL, 0x3c8ada0911f09ebcULL, 0x3c489b7a04ef80d0ULL,
  0x3c7d4397afec42e2ULL, 0xbc807abe1db13cadULL, 0x3c96324c054647adULL, 0xbc9383c17e40b497ULL,
  0xbc9bdd3413b26456ULL, 0xbc816e4786887a99ULL, 0xbc841577ee04992fULL, 0xbc9d4c1dd41532d8ULL,
  0x3c96e9f156864b27ULL, 0xbc675fc781b57ebcULL, 0x3c7c7c46b071f2beULL, 0xbc9d2f6edb8d41e1ULL,
  0x3c97a1cd345dcc81ULL, 0xbc75584f7e54ac3bULL, 0x3c811065895048ddULL, 0x3c7503cbd1e949dbULL,
  0x3c82ed02d75b3707ULL, 0xbc91a5cd4f184b5cULL, 0xbc9e9c23179c2893ULL, 0x3c99d3e12dd8a18bULL,
};
constant ulong Q27_LOG_C[25] = {
  0x3fe6000000000000ULL, 0x3fe7000000000000ULL, 0x3fe8000000000000ULL, 0x3fe9000000000000ULL,
  0x3fea000000000000ULL, 0x3feb000000000000ULL, 0x3fec000000000000ULL, 0x3fed000000000000ULL,
  0x3fee000000000000ULL, 0x3fef000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0800000000000ULL,
  0x3ff1000000000000ULL, 0x3ff1800000000000ULL, 0x3ff2000000000000ULL, 0x3ff2800000000000ULL,
  0x3ff3000000000000ULL, 0x3ff3800000000000ULL, 0x3ff4000000000000ULL, 0x3ff4800000000000ULL,
  0x3ff5000000000000ULL, 0x3ff5800000000000ULL, 0x3ff6000000000000ULL, 0x3ff6800000000000ULL,
  0x3ff7000000000000ULL,
};
constant ulong Q27_LOG_HI[25] = {
  0xbfd7fafa3bd8151cULL, 0xbfd522ae0738a3d8ULL, 0xbfd269621134db92ULL, 0xbfcf991c6cb3b379ULL,
  0xbfca93ed3c8ad9e3ULL, 0xbfc5bf406b543db2ULL, 0xbfc1178e8227e47cULL, 0xbfb9335e5d594989ULL,
  0xbfb08598b59e3a07ULL, 0xbfa0415d89e74444ULL, 0x0000000000000000ULL, 0x3f9f829b0e783300ULL,
  0x3faf0a30c01162a6ULL, 0x3fb6f0d28ae56b4cULL, 0x3fbe27076e2af2e6ULL, 0x3fc29552f81ff523ULL,
  0x3fc5ff3070a793d4ULL, 0x3fc9525a9cf456b4ULL, 0x3fcc8ff7c79a9a22ULL, 0x3fcfb9186d5e3e2bULL,
  0x3fd1675cababa60eULL, 0x3fd2e8e2bae11d31ULL, 0x3fd4618bc21c5ec2ULL, 0x3fd5d1bdbf5809caULL,
  0x3fd739d7f6bbd007ULL,
};
constant ulong Q27_LOG_LO[25] = {
  0x3c5219024acd3b77ULL, 0x3c68f7e9b38a6979ULL, 0xbc7e0efadd9db02bULL, 0xbc6f665066f980a2ULL,
  0xbc6bcafa9de97203ULL, 0x3c21f5b44c0df7e7ULL, 0x3c50e63a5f01c691ULL, 0x3c5478a85704ccb7ULL,
  0x3c5dd7009902bf32ULL, 0xbc4c05cf1d753622ULL, 0x0000000000000000ULL, 0x3c333e3f04f1ef23ULL,
  0x3c485f325c5bbacdULL, 0xbc5906d99184b992ULL, 0xbc361578001e0162ULL, 0x3c6301771c407dbfULL,
  0xbc5bc60efafc6f6eULL, 0x3c6d904c1d4e2e26ULL, 0xbc64f689f8434012ULL, 0xbc6caaae64f21acbULL,
  0x3c2ce63eab883717ULL, 0xbc78f4cdb95ebdf9ULL, 0x3c7f42decdeccf1dULL, 0x3c74236383dc7fe1ULL,
  0xbc78c76ceb014b04ULL,
};

static inline ulong f64_exp(ulong x) {
  if (f64_lt(x, 0xc087500000000000ULL)) return 0ULL;
  if (f64_gt(x, 0x4086300000000000ULL)) return 0x7ff0000000000000ULL;
  int k = f64_to_i32_round(f64_mul(x, 0x40471547652b82feULL));
  ulong kf = f64_from_i32(k);
  ulong r = f64_sub(f64_sub(x, f64_mul(kf, 0x3f962e42fee00000ULL)), f64_mul(kf, 0x3d9a39ef35793c76ULL));
  ulong p = 0x3f2a01a01a01a01aULL;
  p = f64_add(f64_mul(p, r), 0x3f56c16c16c16c17ULL);
  p = f64_add(f64_mul(p, r), 0x3f81111111111111ULL);
  p = f64_add(f64_mul(p, r), 0x3fa5555555555555ULL);
  p = f64_add(f64_mul(p, r), 0x3fc5555555555555ULL);
  p = f64_add(f64_mul(p, r), 0x3fe0000000000000ULL);
  p = f64_add(f64_mul(p, r), 0x3ff0000000000000ULL);
  p = f64_mul(p, r);
  int q = (k >= 0) ? (k / 32) : ((k - 31) / 32);
  int j = k - q * 32;
  ulong hi = Q27_EXP_HI[j], lo = Q27_EXP_LO[j];
  return f64_scale_exp2(f64_add(hi, f64_add(lo, f64_mul(f64_add(hi, lo), p))), q);
}

static inline ulong f64_log(ulong x) {
  if (f64_is_zero(x)) return 0xfff0000000000000ULL;
  if (x >> 63) return 0x7ff8000000000000ULL;
  ulong s, m; int e;
  f64_unpack(x, s, e, m);
  int k = e - 1023;
  ulong mf = 0x3ff0000000000000ULL | (m & 0x000fffffffffffffULL);
  if (f64_gt(mf, 0x3ff6a09e667f3bcdULL)) {
    mf = f64_scale_exp2(mf, -1);
    k += 1;
  }
  int j = f64_to_i32_round(f64_scale_exp2(mf, 5)) - 22;
  if (j < 0) j = 0;
  if (j > 24) j = 24;
  ulong c = Q27_LOG_C[j];
  ulong u = f64_div(f64_sub(mf, c), f64_add(mf, c));
  ulong u2 = f64_mul(u, u);
  ulong p = 0x3fbc71c71c71c71cULL;
  p = f64_add(f64_mul(p, u2), 0x3fc2492492492492ULL);
  p = f64_add(f64_mul(p, u2), 0x3fc999999999999aULL);
  p = f64_add(f64_mul(p, u2), 0x3fd5555555555555ULL);
  ulong log_ratio = f64_scale_exp2(f64_add(u, f64_mul(f64_mul(u, u2), p)), 1);
  if (k == 0 && j == 10) return log_ratio;
  ulong kf = f64_from_i32(k);
  ulong hi = f64_add(f64_mul(kf, 0x3fe62e42fee00000ULL), Q27_LOG_HI[j]);
  ulong lo = f64_add(f64_mul(kf, 0x3dea39ef35793c76ULL), Q27_LOG_LO[j]);
  return f64_add(hi, f64_add(lo, log_ratio));
}

static inline ulong splitmix64(ulong v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  return v ^ (v >> 31);
}

// Exact uniform53: (x >> 11) * 2^-53 + 2^-54 as IEEE-754 binary64, nearest-even rounded.
static inline ulong uniform53_f64(ulong x) {
  ulong top = x >> 11; // 53 bits
  ulong v = (top << 1) | 1ULL; // 54-bit odd integer in [1, 2^54 - 1], exact value = v * 2^-54
  uint lz = uint(clz(v));
  int exp = (1023 - 54) + int(63u - lz);
  // mantissa: nearest-even 53-bit round of the exact product; see the host test's derivation.
  ulong mant;
  if (lz >= 11u) {
    mant = (v << (lz - 11u)) & 0xFFFFFFFFFFFFFULL;
  } else {
    mant = (v >> 1) + 1ULL; // the dropped bit is 1 and the half is 1: round up
    if (((v >> 1) & 1ULL) == 0ULL) mant -= 1ULL; // ...to even, when the kept bit is 0
    if (mant >= 0x20000000000000ULL) { mant >>= 1; exp += 1; }
    mant &= 0xFFFFFFFFFFFFFULL;
  }
  return (ulong(exp) << 52) | mant;
}

static inline ulong pairwise_sum_f64(const threadgroup ulong* a, uint n) {
  if (n < 8u) {
    ulong res = 0x8000000000000000ULL;
    for (uint i = 0u; i < n; i++) res = f64_add(res, a[i]);
    return res;
  }
  ulong r[8];
  for (uint j = 0u; j < 8u; j++) r[j] = a[j];
  uint i = 8u;
  const uint lim = n - (n % 8u);
  for (; i < lim; i += 8u) {
    for (uint j = 0u; j < 8u; j++) r[j] = f64_add(r[j], a[i + j]);
  }
  ulong res = f64_add(f64_add(f64_add(r[0], r[1]), f64_add(r[2], r[3])),
                      f64_add(f64_add(r[4], r[5]), f64_add(r[6], r[7])));
  for (; i < n; i++) res = f64_add(res, a[i]);
  return res;
}

// Pass 2: 64 threads per row merge 32 slice streams and run lanes.sampling.chooseOrdered in binary64.
kernel void tf_q27_bf16_topk_sample_f64(const device Q27SliceCand* cands [[buffer(0)]],
                                        const device uint* slice_nf [[buffer(1)]],
                                        const device Q27SampleRule* rules [[buffer(2)]],
                                        device Q27Pick* picks [[buffer(3)]],
                                        uint job [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_threadgroup]]) {
  const Q27SampleRule r = rules[job];
  const uint k = min(r.top_k, min(Q27_KMAX, r.vocab));

  threadgroup uint tg_nf[Q27_SLICES];
  threadgroup uint cursor[Q27_SLICES];
  threadgroup ushort merge_key[Q27_SLICES];
  threadgroup ushort merge_word[Q27_SLICES];
  threadgroup uint merge_id[Q27_SLICES];
  threadgroup uint merge_slice[Q27_SLICES];
  threadgroup ushort top_word[Q27_KMAX];
  threadgroup uint top_id[Q27_KMAX];
  threadgroup ulong scaled[Q27_KMAX];
  threadgroup ulong probs[Q27_KMAX];
  threadgroup ulong scores[Q27_KMAX];
  threadgroup uint keep_n;
  threadgroup uint any_nf;

  if (lane < Q27_SLICES) {
    tg_nf[lane] = slice_nf[job * Q27_SLICES + lane];
    cursor[lane] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint nf = 0u;
    for (uint s = 0u; s < Q27_SLICES; s++) nf |= tg_nf[s];
    any_nf = nf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (any_nf != 0u) {
    if (lane == 0u) picks[r.pick_out] = { Q27_INVALID, any_nf };
    return;
  }

  for (uint rank = 0u; rank < k; rank++) {
    if (lane < Q27_SLICES) {
      const uint c = cursor[lane];
      if (c < k) {
        const Q27SliceCand cand = cands[(job * Q27_SLICES + lane) * Q27_KMAX + c];
        merge_word[lane] = cand.word;
        merge_key[lane] = (cand.id == Q27_INVALID) ? 0u : q27_bf16_key(cand.word);
        merge_id[lane] = cand.id;
      } else {
        merge_word[lane] = 0u; merge_key[lane] = 0u; merge_id[lane] = Q27_INVALID;
      }
      merge_slice[lane] = lane;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 16u; step > 0u; step >>= 1u) {
      if (lane < step) {
        const uint oid = merge_id[lane + step];
        const ushort okey = merge_key[lane + step];
        const bool take = merge_id[lane] == Q27_INVALID || q27_better(okey, oid, merge_key[lane], merge_id[lane]);
        if (oid != Q27_INVALID && take) {
          merge_key[lane] = okey;
          merge_word[lane] = merge_word[lane + step];
          merge_id[lane] = oid;
          merge_slice[lane] = merge_slice[lane + step];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
      top_word[rank] = merge_word[0];
      top_id[rank] = merge_id[0];
      cursor[merge_slice[0]] += 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong seed = (ulong(r.seed_hi) << 32) | ulong(r.seed_lo);
  const ulong pos = (ulong(r.pos_hi) << 32) | ulong(r.pos_lo);
  const ulong key_base = splitmix64(splitmix64(seed + 0x9e3779b97f4a7c15ULL) ^ (pos * 0xd1b54a32d192ed03ULL));

  if (lane < k) {
    scaled[lane] = f64_div(bf16_to_f64(top_word[lane]), r.temp_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool do_top_p = f64_gt(r.top_p_bits, 0ULL) && f64_lt(r.top_p_bits, 0x3ff0000000000000ULL);
  if (do_top_p && lane < k) {
    probs[lane] = f64_exp(f64_sub(scaled[lane], scaled[0]));
  }
  if (lane < k) {
    const ulong u = uniform53_f64(splitmix64(key_base ^ ulong(top_id[lane])));
    const ulong gumbel = f64_neg(f64_log(f64_neg(f64_log(u))));
    scores[lane] = f64_add(scaled[lane], gumbel);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u) {
    uint keep = k;
    if (do_top_p) {
      const ulong total = pairwise_sum_f64(probs, k);
      ulong cum = 0ULL;
      uint below = 0u;
      for (uint j = 0u; j < k; j++) {
        const ulong pj = f64_div(probs[j], total);
        cum = f64_add(cum, pj);
        if (f64_lt(cum, r.top_p_bits)) below += 1u;
      }
      keep = min(keep, below + 1u);
    }
    if (r.has_min_p != 0u) {
      const ulong floor_val = f64_add(scaled[0], r.min_log_bits);
      uint n = 0u;
      for (uint j = 0u; j < keep; j++) {
        if (f64_ge(scaled[j], floor_val)) n += 1u;
      }
      keep = n;
    }
    keep_n = keep;
    uint best = 0u;
    ulong best_score = 0xfff0000000000000ULL;
    for (uint j = 0u; j < keep; j++) {
      if (j == 0u || f64_gt(scores[j], best_score)) {
        best = j;
        best_score = scores[j];
      }
    }
    picks[r.pick_out] = { top_id[best], 0u };
  }
}

// Safe 1-thread copy from a GPU pick handle into frame.ids[0]; a bad pick fails like the sync path.
kernel void tf_q27_copy_pick_to_id(const device Q27Pick* picks [[buffer(0)]],
                                   device uint* ids [[buffer(1)]],
                                   device uint* error_code [[buffer(3)]],
                                   constant Q27CopyArgs& p [[buffer(2)]]) {
  const Q27Pick pick = picks[p.from_slot];
  if (pick.nonfinite != 0u) { error_code[0] = 1u; return; } // NonfiniteLogits
  if (pick.token >= p.vocab) { error_code[0] = 2u; return; } // BadTopKResult
  error_code[0] = 0u;
  ids[0] = pick.token;
}
