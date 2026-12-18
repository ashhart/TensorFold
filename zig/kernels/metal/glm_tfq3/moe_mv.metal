// GLM-5.3-Flash TFQ3 4b fused shared-expert decode matvec helpers (after core/tfq3_moe_mv.metal).

template <uint N_BC>
inline void pw_mv_nosplit1_4b(
    const device uint* w_base, const device half* sc_base, constant PwV3Tables* T,
    const device half* X_r, ushort lane, short2 home, thread float& acc0, thread float& acc1
) {
  uint st = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  acc0 = 0.0f; acc1 = 0.0f;
  const device uint4* w4 = (const device uint4*)w_base;
  for (uint bc = 0u; bc < N_BC; ++bc) {
    float ba0 = 0.0f, ba1 = 0.0f;
    uint4 v = w4[(bc * 2u + 0u) * 32u + lane];
    uint cb = (bc << 7) + uint(home.x);
    half4 q0, q1;
    pw_v3_q8_4b(st, v.x, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +   0u, ba0, ba1);
    pw_v3_q8_4b(st, v.y, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +  16u, ba0, ba1);
    pw_v3_q8_4b(st, v.z, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +  32u, ba0, ba1);
    pw_v3_q8_4b(st, v.w, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +  48u, ba0, ba1);
    v = w4[(bc * 2u + 1u) * 32u + lane];
    pw_v3_q8_4b(st, v.x, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +  64u, ba0, ba1);
    pw_v3_q8_4b(st, v.y, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +  80u, ba0, ba1);
    pw_v3_q8_4b(st, v.z, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb +  96u, ba0, ba1);
    pw_v3_q8_4b(st, v.w, T, q0, q1); PW_MDOT1(q0, q1, X_r, cb + 112u, ba0, ba1);
    float sc = float(sc_base[bc]);
    acc0 = fma(pw_fin(ba0), sc, acc0); acc1 = fma(pw_fin(ba1), sc, acc1);
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
}

template <uint N_BC>
inline void pw_mv_nosplit4_4b(
    const device uint* w_base, const device half* sc_base, constant PwV3Tables* T,
    const device half* x0, const device half* x1, const device half* x2, const device half* x3,
    ushort lane, short2 home, thread float4& acc0, thread float4& acc1
) {
  uint st = 0x13579BDFu ^ (uint(lane) * 0x9E3779B1u);
  acc0 = float4(0.0f); acc1 = float4(0.0f);
  const device uint4* w4 = (const device uint4*)w_base;
  for (uint bc = 0u; bc < N_BC; ++bc) {
    float4 ba0 = float4(0.0f), ba1 = float4(0.0f);
    uint4 v = w4[(bc * 2u + 0u) * 32u + lane];
    uint cb = (bc << 7) + uint(home.x);
    half4 q0, q1;
    pw_v3_q8_4b(st, v.x, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +   0u, ba0, ba1);
    pw_v3_q8_4b(st, v.y, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +  16u, ba0, ba1);
    pw_v3_q8_4b(st, v.z, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +  32u, ba0, ba1);
    pw_v3_q8_4b(st, v.w, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +  48u, ba0, ba1);
    v = w4[(bc * 2u + 1u) * 32u + lane];
    pw_v3_q8_4b(st, v.x, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +  64u, ba0, ba1);
    pw_v3_q8_4b(st, v.y, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +  80u, ba0, ba1);
    pw_v3_q8_4b(st, v.z, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb +  96u, ba0, ba1);
    pw_v3_q8_4b(st, v.w, T, q0, q1); PW_MDOT4(q0, q1, x0, x1, x2, x3, cb + 112u, ba0, ba1);
    float sc = float(sc_base[bc]);
    acc0 = fma(pw_fin(ba0), sc, acc0); acc1 = fma(pw_fin(ba1), sc, acc1);
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
}
