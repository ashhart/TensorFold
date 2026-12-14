#define DORY_M3_GU_SELECT()                                                                    \
  const uint col = 32u * tg.x;                                                                 \
  if (col >= a.ng + a.nu) return;                                                              \
  const bool is_g = col < a.ng;                                                                \
  const device uchar* tr = is_g ? tr_g : tr_u;                                                 \
  device float* dst = is_g ? sums_g : sums_u;                                                  \
  const uint n_out = is_g ? a.ng : a.nu;                                                       \
  const uint meta_out = is_g ? a.meta_g : a.meta_u;                                            \
  const ulong ks_out = is_g ? a.ksg : a.ksu;                                                   \
  const ulong ns_out = is_g ? a.nsg : a.nsu;                                                   \
  const uint w0 = is_g ? col : (col - a.ng)

#define DORY_M3_QKVG_SELECT()                                                                  \
  const uint col = 32u * tg.x;                                                                 \
  const uint b1 = a.nq;                                                                        \
  const uint b2 = b1 + a.nk;                                                                   \
  const uint b3 = b2 + a.nv;                                                                   \
  if (col >= b3 + a.ng) return;                                                                \
  const device uchar* tr;                                                                      \
  device float* dst;                                                                           \
  uint n_out, meta_out, w0;                                                                    \
  ulong ks_out, ns_out;                                                                        \
  if (col < b1)      { tr = tr_q; dst = sq;   n_out = a.nq; meta_out = a.meta_q; ks_out = a.ksq; ns_out = a.nsq; w0 = col; }      \
  else if (col < b2) { tr = tr_k; dst = sk;   n_out = a.nk; meta_out = a.meta_k; ks_out = a.ksk; ns_out = a.nsk; w0 = col - b1; } \
  else if (col < b3) { tr = tr_v; dst = sv;   n_out = a.nv; meta_out = a.meta_v; ks_out = a.ksv; ns_out = a.nsv; w0 = col - b2; } \
  else               { tr = tr_g; dst = sg_s; n_out = a.ng; meta_out = a.meta_g; ks_out = a.ksg; ns_out = a.nsg; w0 = col - b3; }

#define DORY_M3_PART8_LEN (8u * 256u)
#define DORY_M3_PART16_LEN (8u * 256u)

#define DORY_M3_FAMILY(TAG, MODE)                                                              \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_##TAG##_m8(          \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART8_LEN];                                      \
    dory_exl3_m3_tile<MODE, 8u, false, 8u>(                                                    \
        X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, 0u, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(DORY_M3_TILE_THREADS)]] void tf_dory_exl3_m3_##TAG##_m16( \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART16_LEN];                                     \
    dory_exl3_m3_tile<MODE, 16u, false>(                                                       \
        X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, 16u * tg.y, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_##TAG##_sk4_m8(      \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART8_LEN];                                      \
    dory_exl3_m3_tile<MODE, 8u, true, 8u>(                                                     \
        X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, 0u, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(DORY_M3_TILE_THREADS)]] void tf_dory_exl3_m3_##TAG##_sk4_m16( \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART16_LEN];                                     \
    dory_exl3_m3_tile<MODE, 16u, true>(                                                        \
        X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, 16u * tg.y, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_##TAG##_gu_m8(       \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART8_LEN];                                      \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_tile<MODE, 8u, false, 8u>(                                                    \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(DORY_M3_TILE_THREADS)]] void tf_dory_exl3_m3_##TAG##_gu_m16( \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART16_LEN];                                     \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_tile<MODE, 16u, false>(                                                       \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 16u * tg.y, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_##TAG##_qkvg_m8(     \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART8_LEN];                                      \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_tile<MODE, 8u, false, 8u>(                                                    \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(DORY_M3_TILE_THREADS)]] void tf_dory_exl3_m3_##TAG##_qkvg_m16( \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART16_LEN];                                     \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_tile<MODE, 16u, false>(                                                       \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 16u * tg.y, 0u, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_##TAG##_sk_gu_m8(    \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART8_LEN];                                      \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_tile<MODE, 8u, true, 8u>(                                                     \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(DORY_M3_TILE_THREADS)]] void tf_dory_exl3_m3_##TAG##_sk_gu_m16( \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART16_LEN];                                     \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_tile<MODE, 16u, true>(                                                        \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 16u * tg.y, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_##TAG##_sk_qkvg_m8(  \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART8_LEN];                                      \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_tile<MODE, 8u, true, 8u>(                                                     \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, tg.z, sg, lane, part); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(DORY_M3_TILE_THREADS)]] void tf_dory_exl3_m3_##TAG##_sk_qkvg_m16( \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float part[DORY_M3_PART16_LEN];                                     \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_tile<MODE, 16u, true>(                                                        \
        X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 16u * tg.y, tg.z, sg, lane, part); \
  }

#define DORY_M3_MV_FAMILY(TAG, MODE)                                                           \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_m1(          \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    dory_exl3_m3_mv1<MODE, false>(X, tr, sums, lut, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, 0u, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_m1(       \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    dory_exl3_m3_mv1<MODE, true>(X, tr, sums, lut, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, tg.z, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_gu_m1(       \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_mv1<MODE, false>(X, tr, dst, lut, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_qkvg_m1(     \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_mv1<MODE, false>(X, tr, dst, lut, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_gu_m1(    \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_mv1<MODE, true>(X, tr, dst, lut, n_out, a.k, meta_out, ks_out, ns_out, w0, tg.z, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_qkvg_m1(  \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_mv1<MODE, true>(X, tr, dst, lut, n_out, a.k, meta_out, ks_out, ns_out, w0, tg.z, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_m4(          \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    dory_exl3_m3_mv4<MODE, false>(X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, 0u, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_m4(       \
      const device half* X [[buffer(0)]], const device uchar* tr [[buffer(1)]],                \
      device float* sums [[buffer(2)]], constant DoryExl3M3Args& a [[buffer(3)]],              \
      const device half* lut [[buffer(4)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    dory_exl3_m3_mv4<MODE, true>(X, tr, sums, lut, a.rows, a.n, a.k, a.meta, a.ks, a.ns, 32u * tg.x, tg.z, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_gu_m4(       \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_mv4<MODE, false>(X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_qkvg_m4(     \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_mv4<MODE, false>(X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, 0u, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_gu_m4(    \
      const device half* X [[buffer(0)]], const device uchar* tr_g [[buffer(1)]],              \
      const device uchar* tr_u [[buffer(2)]], device float* sums_g [[buffer(3)]],              \
      device float* sums_u [[buffer(4)]], constant DoryExl3M3GuArgs& a [[buffer(5)]],          \
      const device half* lut [[buffer(6)]],                                                    \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_GU_SELECT();                                                                       \
    dory_exl3_m3_mv4<MODE, true>(X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, tg.z, tid, lane, red); \
  }                                                                                            \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_m3_##TAG##_sk_qkvg_m4(  \
      const device half* X [[buffer(0)]], const device uchar* tr_q [[buffer(1)]],              \
      const device uchar* tr_k [[buffer(2)]], const device uchar* tr_v [[buffer(3)]],          \
      const device uchar* tr_g [[buffer(4)]], device float* sq [[buffer(5)]],                  \
      device float* sk [[buffer(6)]], device float* sv [[buffer(7)]],                          \
      device float* sg_s [[buffer(8)]], constant DoryExl3M3QkvgArgs& a [[buffer(9)]],          \
      const device half* lut [[buffer(10)]],                                                   \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    alignas(8) threadgroup float red[8 * 32];                                                  \
    DORY_M3_QKVG_SELECT();                                                                     \
    dory_exl3_m3_mv4<MODE, true>(X, tr, dst, lut, a.rows, n_out, a.k, meta_out, ks_out, ns_out, w0, tg.z, tid, lane, red); \
  }

DORY_M3_FAMILY(k3, 3u)
DORY_M3_FAMILY(k4, 4u)
DORY_M3_FAMILY(k5, 5u)
DORY_M3_FAMILY(gen, 0u)

DORY_M3_MV_FAMILY(k3, 3u)
DORY_M3_MV_FAMILY(k4, 4u)
DORY_M3_MV_FAMILY(k5, 5u)

// Fused EXL3-K5 (mcg) lm_head m>=2 matmul + 128-pt FWHT + svh + logit_eff + TG argmax.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_m3_k5_head_m16_argmax(
    const device half* X [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    const device float* logit_eff [[buffer(3)]],
    device DoryArgmaxPair* partial [[buffer(4)]],
    constant DoryExl3M3HeadM16Args& a [[buffer(5)]],
    const device half* lut [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col0 = tg.x * 128u;
  const uint r_base = tg.y * 16u;
  if (col0 >= a.n || r_base >= a.rows) return;
  const uint k_tiles = a.k >> 4u;
  const uint hx = dory_m3_hx(lane);
  const uint hy = dory_m3_hy(lane);
  const uint qoff = hy >> 1u;
  const uint odd = hy & 1u;
  const uint p0_c0 = 32u * hx + 8u * qoff + odd;
  const uint s5_0 = (5u * (p0_c0 + 1u) + 1280u - 16u) % 1280u;
  const uint w0a = s5_0 >> 5u;
  const uint o0 = s5_0 & 31u;
  const uint w0b = (w0a + 1u == 40u) ? 0u : (w0a + 1u);
  const uint w0c = (w0b + 1u == 40u) ? 0u : (w0b + 1u);
  const uint w1a = (w0a + 5u >= 40u) ? (w0a - 35u) : (w0a + 5u);
  const uint w1b = (w1a + 1u == 40u) ? 0u : (w1a + 1u);
  const uint w1c = (w1b + 1u == 40u) ? 0u : (w1b + 1u);
  const uint sh0 = 32u - o0;

  const device uchar* c_base = trellis + ulong((col0 >> 4u) + sg) * a.ns;
  const bool rok0 = (r_base + hy) < a.rows;
  const bool rok1 = (r_base + 8u + hy) < a.rows;
  const device half* xr0 = X + ulong(r_base + (rok0 ? hy : 0u)) * a.k + hx;
  const device half* xr1 = X + ulong(r_base + (rok1 ? (8u + hy) : 0u)) * a.k + hx;

  simdgroup_matrix<float, 8, 8> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
  for (uint kt = 0u; kt < k_tiles; ++kt) {
    const uint kb = kt << 4u;
    simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1;
    if (rok0) {
      const half2 p0 = *reinterpret_cast<const device half2*>(xr0 + kb);
      const half2 p1 = *reinterpret_cast<const device half2*>(xr0 + kb + 8u);
      a0.thread_elements()[0] = p0.x; a0.thread_elements()[1] = p0.y;
      a1.thread_elements()[0] = p1.x; a1.thread_elements()[1] = p1.y;
    } else {
      a0.thread_elements()[0] = 0.0h; a0.thread_elements()[1] = 0.0h;
      a1.thread_elements()[0] = 0.0h; a1.thread_elements()[1] = 0.0h;
    }
    if (rok1) {
      const half2 p0 = *reinterpret_cast<const device half2*>(xr1 + kb);
      const half2 p1 = *reinterpret_cast<const device half2*>(xr1 + kb + 8u);
      a2.thread_elements()[0] = p0.x; a2.thread_elements()[1] = p0.y;
      a3.thread_elements()[0] = p1.x; a3.thread_elements()[1] = p1.y;
    } else {
      a2.thread_elements()[0] = 0.0h; a2.thread_elements()[1] = 0.0h;
      a3.thread_elements()[0] = 0.0h; a3.thread_elements()[1] = 0.0h;
    }
    const device uint* tp = reinterpret_cast<const device uint*>(c_base + ulong(kt) * a.ks);
    const uint a0w = tp[w0a], a1w = tp[w0b], a2w = tp[w0c];
    const uint c0w = tp[w1a], c1w = tp[w1b], c2w = tp[w1c];
    const uint hi0 = (a0w << o0) | (a1w >> sh0);
    const uint lo0 = (a1w << o0) | (a2w >> sh0);
    const uint hi1 = (c0w << o0) | (c1w >> sh0);
    const uint lo1 = (c1w << o0) | (c2w >> sh0);
    b0.thread_elements()[0] = dory_m3_w(hi0 >> 16u, lut);
    b0.thread_elements()[1] = dory_m3_w(hi1 >> 16u, lut);
    b1.thread_elements()[0] = dory_m3_w(((hi0 << 4u) | (lo0 >> 28u)) & 0xFFFFu, lut);
    b1.thread_elements()[1] = dory_m3_w(((hi1 << 4u) | (lo1 >> 28u)) & 0xFFFFu, lut);
    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    simdgroup_multiply_accumulate(acc10, a2, b0, acc10);
    simdgroup_multiply_accumulate(acc11, a2, b1, acc11);
    b0.thread_elements()[0] = dory_m3_w((hi0 >> 6u) & 0xFFFFu, lut);
    b0.thread_elements()[1] = dory_m3_w((hi1 >> 6u) & 0xFFFFu, lut);
    b1.thread_elements()[0] = dory_m3_w(((hi0 << 14u) | (lo0 >> 18u)) & 0xFFFFu, lut);
    b1.thread_elements()[1] = dory_m3_w(((hi1 << 14u) | (lo1 >> 18u)) & 0xFFFFu, lut);
    simdgroup_multiply_accumulate(acc00, a1, b0, acc00);
    simdgroup_multiply_accumulate(acc01, a1, b1, acc01);
    simdgroup_multiply_accumulate(acc10, a3, b0, acc10);
    simdgroup_multiply_accumulate(acc11, a3, b1, acc11);
  }

  alignas(8) threadgroup float sm[16 * 128]; // 8,192 B (<= 8 KB exact)
  const uint off0 = hy * 128u + sg * 16u + hx;
  sm[off0] = acc00.thread_elements()[0];
  sm[off0 + 1u] = acc00.thread_elements()[1];
  sm[off0 + 8u] = acc01.thread_elements()[0];
  sm[off0 + 9u] = acc01.thread_elements()[1];
  const uint off1 = (8u + hy) * 128u + sg * 16u + hx;
  sm[off1] = acc10.thread_elements()[0];
  sm[off1 + 1u] = acc10.thread_elements()[1];
  sm[off1 + 8u] = acc11.thread_elements()[0];
  sm[off1 + 9u] = acc11.thread_elements()[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tgs = a.n / 128u;
  #pragma unroll
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint lr = sg + pass * 8u;
    const uint gr = r_base + lr;
    if (gr < a.rows) {
      float v[4];
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) v[j] = sm[lr * 128u + lane + 32u * j];
      dory_m3_fwht128(v, lane);
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = col0 + lane + 32u * j;
        const float sc = float(bfloat((v[j] * 0.08838834764831845f) * float(svh[col]))) * logit_eff[col];
        if (sc > bv || (sc == bv && col < bi)) { bv = sc; bi = col; }
      }
      for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0u) partial[ulong(gr) * n_tgs + tg.x] = { bv, bi };
    }
  }
}
