// Inkling 2 glue: the short convs of a stream's rows with their rewind (glue_common.h).

// A conv input: the bf16 element, or the experts' sum (fp32 from 0, weights times bf16 outputs) rounded to bf16.
static inline float src_in(global const ushort *x, global const ushort *eo, global const float *ew, int t, int c, int C, int K) {
  if (!eo) return bf(x[(long)t * C + c]);
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += ew[(long)t * K + k] * bf(eo[((long)t * K + k) * C + c]);
  return bfr(acc);
}


// One stream's rows in a conv call: rows row0.. of the batch, the state slot they read and leave.
typedef struct {
  int row0, n, slot, pad;
} CSeg;

// Short causal conv, 4 taps, over a stream's rows with a 3-input bf16 state (sin to sout); static or dynamic taps.
KERNEL(128) void ink2_conv(global const ushort *x, global const ushort *w, global const ushort *dyn, global const ushort *sin,
                           global ushort *sout, global const ushort *base, global float *resid, global ushort *out,
                           global const CSeg *segs, global const ushort *eo, global const float *ew, int heads, int C, int mode,
                           int K, int pairs, long xs, long ws, long ds, long ss, long os, global ushort *log, long ls) {
  const int c = get_global_id(0), r0 = get_group_id(2) * 32;
  const int which = pairs > 1 ? get_group_id(1) % pairs : 0;
  const CSeg sg = segs[get_group_id(1) / pairs];
  if (c >= C || r0 >= sg.n) return;
  x += which * xs; w += which * ws; if (dyn) dyn += which * ds;
  sin += which * ss; sout += which * ss; out += which * os;
  const int hd = dyn ? c / (C / heads) : 0;
#define IN(t) (src_in(x, eo, ew, (t), c, C, K))
  const int t0 = sg.row0 + r0, t1 = sg.row0 + min(sg.n, r0 + 32), end = sg.row0 + sg.n;
  float h0 = r0 == 0 ? bf(sin[(long)sg.slot * 3 * C + c]) : IN(t0 - 3);
  float h1 = r0 == 0 ? bf(sin[((long)sg.slot * 3 + 1) * C + c]) : IN(t0 - 2);
  float h2 = r0 == 0 ? bf(sin[((long)sg.slot * 3 + 2) * C + c]) : IN(t0 - 1);
  // an exact window's inputs, the three before it first: log row j is the state a kept prefix of j rows leaves
  global ushort *lg = log ? log + which * ls + (long)sg.slot * CONV_LOG * CLW : 0;
  if (lg && r0 == 0) {
    lg[c] = to_bf(h0);
    lg[CLW + c] = to_bf(h1);
    lg[2 * CLW + c] = to_bf(h2);
  }
  for (int t = t0; t < t1; t++) {
    const long at = (long)t * C + c;
    const float xi = IN(t);
    if (lg) lg[(long)(t - sg.row0 + 3) * CLW + c] = to_bf(xi);
    float y;
    if (dyn) {
      global const ushort *d = dyn + ((long)t * heads + hd) * 4;
      y = (bf(w[c]) + bf(d[0])) * xi + (bf(w[C + c]) + bf(d[1])) * h2;
      y += (bf(w[2 * C + c]) + bf(d[2])) * h1;
      y += (bf(w[3 * C + c]) + bf(d[3])) * h0;
      y = (y + xi) / 3.0f;
    } else {
      global const ushort *tap = w + (long)c * 4;
      y = bf(tap[0]) * h0 + bf(tap[1]) * h1;
      y += bf(tap[2]) * h2;
      y += bf(tap[3]) * xi;
      y = (y + xi) / 2.2360679774997896f;
    }
    if (mode == 0) out[at] = to_bf(y);
    else if (mode == 1) resid[at] = (base ? bf(base[at]) : 0.0f) + BFR_Y(y);
    else out[at] = to_bf(resid[at] + BFR_Y(y));
    h0 = h1; h1 = h2; h2 = xi;
  }
  if (r0 != 0) return;
  // y: the taps in one chain (static: oldest first; dynamic: current token first), then (y + x) / 2.236... or / 3
  const bool last = t1 == end; // else the stream's last three inputs, recomputed
  global ushort *so = sout + (long)sg.slot * 3 * C;
  so[c] = to_bf(last ? h0 : IN(end - 3));
  so[C + c] = to_bf(last ? h1 : IN(end - 2));
  so[2 * C + c] = to_bf(last ? h2 : IN(end - 1));
#undef IN
}

// A kept prefix of c rows: each conv state of the slot is log rows c..c+2; grid {cdiv(HIDDEN, 128), visits * 4 convs}.
KERNEL(128) void ink2_conv_keep(global const ushort *log, global ushort *kst, global ushort *vst, global ushort *ast, global ushort *mst, int slot, int nslots, int c) {
  const int col = get_global_id(0), v = get_group_id(1) / 4, kind = get_group_id(1) % 4;
  const int w = kind < 2 ? KV_WIDTH : HIDDEN;
  if (col >= w) return;
  global ushort *st = kind == 0 ? kst : kind == 1 ? vst : kind == 2 ? ast : mst;
  global const ushort *src = log + ((long)(v * 4 + kind) * nslots + slot) * CONV_LOG * CLW;
  for (int j = 0; j < 3; j++) st[((long)(v * nslots + slot) * 3 + j) * w + col] = src[(long)(c + j) * CLW + col];
}
