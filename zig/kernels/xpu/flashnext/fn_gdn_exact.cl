// Bit-exact fused Gated DeltaNet step (fn_gdn_front + fn_gdn_rows + fn_gdn_norm + fn_shift_window) for Xe2 128-GRF.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
#define INLINE static inline __attribute__((always_inline))

#if defined(FN_QWEN4_FP8) || defined(FN_SHAPE_35)
#define FN_GDN_RATIO 2
#else
#define FN_GDN_RATIO 3
#endif

#define FN_GDN_WG (256 * FN_GDN_RATIO)
#define FN_GDN_CH (256 + 128 * FN_GDN_RATIO)

static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float tf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

INLINE void gdn_step(global const ushort *P, global ushort *CONV, global const ushort *CW, global const float *A_LOG,
                     global const float *DT_BIAS, global const ushort *NORM_W, global const float *STATE_IN,
                     global float *STATE_OUT, global ushort *OUT, float eps, const int rows, int inplace, int NK, int NV,
                     local float *xs, local float *ys, local float *gbs, local float *red) {
  const int kh = get_group_id(0), t = get_local_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int C = 2 * NK * 128 + NV * 128;
  const int PW = C + NV * 128 + 2 * NV;
  const int j = sg / 16, v0 = (sg % 16) * 8;
  const int hv = kh * FN_GDN_RATIO + j;
  const long sbase = (long)hv * (128 * 128);
  float s[8][8];
  for (int jj = 0; jj < 8; jj++)
    for (int i = 0; i < 8; i++)
      s[jj][i] = STATE_IN[sbase + (long)(v0 + jj) * 128 + i * 16 + lane];

  const bool conv_lane = t < FN_GDN_CH;
  const int c = t < 128 ? kh * 128 + t
                        : (t < 256 ? NK * 128 + kh * 128 + (t - 128) : 2 * NK * 128 + kh * FN_GDN_RATIO * 128 + (t - 256));
  ushort w0 = 0, w1 = 0, w2 = 0;
  ushort cw[4] = {0, 0, 0, 0};
  if (conv_lane) {
    w0 = CONV[c];
    w1 = CONV[C + c];
    w2 = CONV[2 * C + c];
    for (int tap = 0; tap < 4; tap++) cw[tap] = CW[(long)c * 4 + tap];
  }

  for (int r = 0; r < rows; r++) {
    if (conv_lane) {
      const ushort w3 = P[(long)r * PW + c];
      float acc = 0.0f;
      for (int tap = 0; tap < 4; tap++) {
        const float x = bf(tap == 0 ? w0 : (tap == 1 ? w1 : (tap == 2 ? w2 : w3)));
        acc += bf(cw[tap]) * x;
      }
      xs[t] = rbf(acc * tf_sigmoid(acc));
      w0 = w1;
      w1 = w2;
      w2 = w3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 2) {
      float v8[8], ss = 0.0f;
      for (int i = 0; i < 8; i++) {
        v8[i] = xs[sg * 128 + lane * 8 + i];
        ss += v8[i] * v8[i];
      }
      ss = sub_group_reduce_add(ss);
      float inv = rsqrt(ss + 1e-6f);
      if (sg == 0) inv *= rsqrt(128.0f);
      for (int i = 0; i < 8; i++) xs[sg * 128 + lane * 8 + i] = v8[i] * inv;
    } else if (sg == 2 && lane < FN_GDN_RATIO) {
      const int h = kh * FN_GDN_RATIO + lane;
      const float b = bf(P[(long)r * PW + C + NV * 128 + h]);
      const float a = bf(P[(long)r * PW + C + NV * 128 + NV + h]);
      gbs[lane * 2 + 0] = exp(-exp(A_LOG[h]) * softplus_f(a + DT_BIAS[h]));
      gbs[lane * 2 + 1] = rbf(tf_sigmoid(b));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
      float q8[8], k8[8];
      for (int i = 0; i < 8; i++) {
        q8[i] = xs[i * 16 + lane];
        k8[i] = xs[128 + i * 16 + lane];
      }
      const float g = gbs[j * 2 + 0];
      const float beta = gbs[j * 2 + 1];
      for (int jj = 0; jj < 8; jj++) {
        float kv = 0.0f;
        for (int i = 0; i < 8; i++) {
          s[jj][i] *= g;
          kv += s[jj][i] * k8[i];
        }
        kv = sub_group_reduce_add(kv);
        const float delta = (xs[256 + j * 128 + v0 + jj] - kv) * beta;
        float o = 0.0f;
        for (int i = 0; i < 8; i++) {
          s[jj][i] += k8[i] * delta;
          o += s[jj][i] * q8[i];
        }
        o = rbf(sub_group_reduce_add(o));
        if (lane == 0) ys[j * 128 + v0 + jj] = o;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool norm_lane = t < 128 * FN_GDN_RATIO;
    float y = 0.0f;
    if (norm_lane) {
      y = ys[t];
      const float sq = sub_group_reduce_add(y * y);
      if (lane == 0) red[sg] = sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (norm_lane) {
      const int jh = t / 128, d = t % 128;
      float tot = 0.0f;
      for (int i = 0; i < 8; i++) tot += red[jh * 8 + i];
      const float rinv = rsqrt(tot / 128.0f + eps);
      const int h = kh * FN_GDN_RATIO + jh;
      const float yn = rbf(rbf(y * rinv) * bf(NORM_W[d]));
      const float z = bf(P[(long)r * PW + C + h * 128 + d]);
      const float o = rbf(yn * tf_sigmoid(z));
      OUT[((long)r * NV + h) * 128 + d] = to_bf(o);
    }
  }

  for (int jj = 0; jj < 8; jj++)
    for (int i = 0; i < 8; i++)
      STATE_OUT[sbase + (long)(v0 + jj) * 128 + i * 16 + lane] = s[jj][i];
  if (inplace && conv_lane) {
    CONV[c] = w0;
    CONV[C + c] = w1;
    CONV[2 * C + c] = w2;
  }
}

KERNEL(FN_GDN_WG) void fn_gdn_step_1_exact(global const ushort *P, global ushort *CONV, global const ushort *CW,
                                           global const float *A_LOG, global const float *DT_BIAS,
                                           global const ushort *NORM_W, global const float *STATE_IN,
                                           global float *STATE_OUT, global ushort *OUT, float eps, int inplace,
                                           int NK, int NV) {
  local float xs[FN_GDN_CH];
  local float ys[128 * FN_GDN_RATIO];
  local float gbs[2 * FN_GDN_RATIO];
  local float red[8 * FN_GDN_RATIO];
  gdn_step(P, CONV, CW, A_LOG, DT_BIAS, NORM_W, STATE_IN, STATE_OUT, OUT, eps, 1, inplace, NK, NV, xs, ys, gbs, red);
}

KERNEL(FN_GDN_WG) void fn_gdn_step_mr_exact(global const ushort *P, global ushort *CONV, global const ushort *CW,
                                            global const float *A_LOG, global const float *DT_BIAS,
                                            global const ushort *NORM_W, global const float *STATE_IN,
                                            global float *STATE_OUT, global ushort *OUT, float eps, int rows,
                                            int inplace, int NK, int NV) {
  local float xs[FN_GDN_CH];
  local float ys[128 * FN_GDN_RATIO];
  local float gbs[2 * FN_GDN_RATIO];
  local float red[8 * FN_GDN_RATIO];
  gdn_step(P, CONV, CW, A_LOG, DT_BIAS, NORM_W, STATE_IN, STATE_OUT, OUT, eps, rows, inplace, NK, NV, xs, ys, gbs, red);
}
