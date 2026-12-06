// Device-position BF16 KV attention prep for Level Zero recorded replay (isolated unit keeps stock RoPE ISA).

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }

static inline float wg_sum(float v, local float *red, int nsg) {
  const float s = sub_group_reduce_add(v);
  const int sg = get_sub_group_id();
  if (get_sub_group_local_id() == 0) red[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float tot = 0.0f;
  for (int i = 0; i < nsg; i++) tot += red[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot;
}

static inline int partner_dim(int d, int half_d) {
  return d < half_d ? d + half_d : (d < 2 * half_d ? d - half_d : d);
}

static inline float apply_rope(float xn, float xpn, int d, int half_d, int pos, global const float *inv) {
  if (d >= 2 * half_d) return xn;
  const int i = d < half_d ? d : d - half_d;
  const float ang = (float)pos * inv[i];
  const float c = cos(ang), s = sin(ang);
  return d < half_d ? (xn * c - xpn * s) : (xpn * s + xn * c);
}

// Exact copy of fn_attn_prep reading pos0 from DPOS[0]. Grid: (R, NQ + NKV + 5), WG = 256.
KERNEL(256) void fn_attn_prep_dpos(global const ushort *P, global const int *DPOS, global const float *QW,
                                   global const float *KW, global const float *IW, global const float *INV,
                                   global ushort *Q, global ushort *KC, global ushort *VC, global ushort *IQ,
                                   global ushort *IKC, float eps, int PW, int NQ, int NKV) {
  local float red[16];
  const int r = get_group_id(0), head = get_group_id(1), d = get_local_id(0);
  const int NI = 4, IHD = 128, HD = 256, HALF = 32;
  const int pos = DPOS[0] + r;
  const long row = (long)r * PW;
  if (head >= NQ + NKV + NI) {
    if (d < IHD) IKC[(long)pos * IHD + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
    return;
  }
  const bool index = head >= NQ + NKV;
  const int width = index ? IHD : HD;
  const bool live = d < width;
  const long src = row + (head < NQ ? head * 2 * HD
                                    : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                       : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
  global const float *w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
  const float x = live ? bf(P[src + d]) : 0.0f;
  const float tot = wg_sum(x * x, red, 16);
  const float rinv = rsqrt(tot / (float)width + eps);
  if (!live) return;
  const int p = partner_dim(d, HALF);
  const float xn = rbf((x * rinv) * w[d]);
  const float xpn = rbf((bf(P[src + p]) * rinv) * w[p]);
  const ushort out = to_bf(apply_rope(xn, xpn, d, HALF, pos, INV));
  if (head < NQ) {
    Q[((long)r * NQ + head) * HD + d] = out;
  } else if (!index) {
    const long at = ((long)pos * NKV + (head - NQ)) * HD;
    KC[at + d] = out;
    VC[at + d] = P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d];
  } else {
    IQ[((long)r * NI + (head - NQ - NKV)) * IHD + d] = out;
  }
}
