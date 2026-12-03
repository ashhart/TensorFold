#define DORY_EXL3_DEFINE_K(BITS, TAG)                                                        \
  DORY_EXL3_SINGLE_SMALL(BITS, tf_dory_exl3_##TAG##_m1, 1u, 256)                             \
  DORY_EXL3_SINGLE_SMALL(BITS, tf_dory_exl3_##TAG##_m2, 2u, 512)                             \
  DORY_EXL3_SINGLE_SMALL(BITS, tf_dory_exl3_##TAG##_m4, 4u, 1024)                            \
  DORY_EXL3_SINGLE_SMALL(BITS, tf_dory_exl3_##TAG##_m8, 8u, 2048)                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_m16(          \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    dory_exl3_m16_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,                 \
                             32u * tg.x, sg, lane, part);                                    \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_m32(          \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    dory_exl3_m32_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,                 \
                             32u * tg.x, sg, lane, part);                                    \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_pf(           \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    dory_exl3_pf_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,                  \
                            32u * tg.x, 32u * tg.y, sg, lane, part);                         \
  }                                                                                          \
  DORY_EXL3_SK4_SMALL(BITS, tf_dory_exl3_##TAG##_sk4_m1, 1u, 256)                            \
  DORY_EXL3_SK4_SMALL(BITS, tf_dory_exl3_##TAG##_sk4_m2, 2u, 512)                            \
  DORY_EXL3_SK4_SMALL(BITS, tf_dory_exl3_##TAG##_sk4_m4, 4u, 1024)                            \
  DORY_EXL3_SK4_SMALL(BITS, tf_dory_exl3_##TAG##_sk4_m8, 8u, 2048)                           \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_sk4_m16(      \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint3 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    dory_exl3_sk4_m16_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,             \
                                 32u * tg.x, tg.z, sg, lane, part);                          \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_sk4_m32(      \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint3 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    dory_exl3_sk4_m32_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,             \
                                 32u * tg.x, tg.z, sg, lane, part);                          \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_sk4_pf(       \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant DoryExl3Args& a [[buffer(3)]],                                                \
      uint3 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    dory_exl3_sk4_pf_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,              \
                                32u * tg.x, 32u * tg.y, tg.z, sg, lane, part);               \
  }                                                                                          \
  DORY_EXL3_GU_SMALL(BITS, tf_dory_exl3_##TAG##_gu_m1, 1u, 256)                              \
  DORY_EXL3_GU_SMALL(BITS, tf_dory_exl3_##TAG##_gu_m2, 2u, 512)                              \
  DORY_EXL3_GU_SMALL(BITS, tf_dory_exl3_##TAG##_gu_m4, 4u, 1024)                             \
  DORY_EXL3_GU_SMALL(BITS, tf_dory_exl3_##TAG##_gu_m8, 8u, 2048)                             \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_gu_m16(       \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant DoryExl3GuArgs& a [[buffer(5)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    DORY_EXL3_GU_SELECT();                                                                   \
    dory_exl3_m16_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,               \
                             sg, lane, part);                                                \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_gu_m32(       \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant DoryExl3GuArgs& a [[buffer(5)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    DORY_EXL3_GU_SELECT();                                                                   \
    dory_exl3_m32_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,               \
                             sg, lane, part);                                                \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_gu_pf(        \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant DoryExl3GuArgs& a [[buffer(5)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    DORY_EXL3_GU_SELECT();                                                                   \
    dory_exl3_pf_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0, 32u * tg.y,    \
                            sg, lane, part);                                                 \
  }                                                               \
  DORY_EXL3_QKVG_SMALL(BITS, tf_dory_exl3_##TAG##_qkvg_m1, 1u, 256)                          \
  DORY_EXL3_QKVG_SMALL(BITS, tf_dory_exl3_##TAG##_qkvg_m2, 2u, 512)                          \
  DORY_EXL3_QKVG_SMALL(BITS, tf_dory_exl3_##TAG##_qkvg_m4, 4u, 1024)                         \
  DORY_EXL3_QKVG_SMALL(BITS, tf_dory_exl3_##TAG##_qkvg_m8, 8u, 2048)                         \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_qkvg_m16(     \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant DoryExl3QkvgArgs& a [[buffer(9)]],                                            \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    DORY_EXL3_QKVG_SELECT();                                                                 \
    dory_exl3_m16_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,               \
                             sg, lane, part);                                                \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_qkvg_m32(     \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant DoryExl3QkvgArgs& a [[buffer(9)]],                                            \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    DORY_EXL3_QKVG_SELECT();                                                                 \
    dory_exl3_m32_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,               \
                             sg, lane, part);                                                \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_exl3_##TAG##_qkvg_pf(      \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant DoryExl3QkvgArgs& a [[buffer(9)]],                                            \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    DORY_EXL3_QKVG_SELECT();                                                                 \
    dory_exl3_pf_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0, 32u * tg.y,    \
                            sg, lane, part);                                                 \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_exl3_##TAG##_deq_f16(      \
      const device uchar* trellis [[buffer(0)]],                                             \
      device half* W [[buffer(1)]],                                                          \
      constant DoryExl3Args& a [[buffer(2)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    dory_exl3_deq_f16_tile<BITS>(trellis, W, a.n, a.k, a.ks, a.ns, 32u * tg.x, 4u * tg.y + sg, lane); \
  }

DORY_EXL3_DEFINE_K(3u, k3)
DORY_EXL3_DEFINE_K(4u, k4)
DORY_EXL3_DEFINE_K(5u, k5)

#undef DORY_EXL3_GU_SELECT
#undef DORY_EXL3_QKVG_SELECT
#undef DORY_EXL3_SINGLE_SMALL
#undef DORY_EXL3_GU_SMALL
#undef DORY_EXL3_QKVG_SMALL
#undef DORY_EXL3_SK4_SMALL
#undef DORY_EXL3_DEFINE_K
