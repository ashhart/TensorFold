// DeepSeek V4.1 FP8 block-32x32 projections on Metal 4 NAX (uint4 + 4-lane transpose + 16x32x16 tensor ops).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#pragma clang fp contract(off)

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct TfDsv41Fp8NaxArgs {
  uint K, N, R, pad0;
  long xs, ws, ss, ys;
};

static_assert(sizeof(TfDsv41Fp8NaxArgs) == 48u, "TfDsv41Fp8NaxArgs ABI mismatch");

constant ushort k_dsv41_e4m3_bf16[256] = {
  0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u,
  0x3C80u, 0x3C90u, 0x3CA0u, 0x3CB0u, 0x3CC0u, 0x3CD0u, 0x3CE0u, 0x3CF0u,
  0x3D00u, 0x3D10u, 0x3D20u, 0x3D30u, 0x3D40u, 0x3D50u, 0x3D60u, 0x3D70u,
  0x3D80u, 0x3D90u, 0x3DA0u, 0x3DB0u, 0x3DC0u, 0x3DD0u, 0x3DE0u, 0x3DF0u,
  0x3E00u, 0x3E10u, 0x3E20u, 0x3E30u, 0x3E40u, 0x3E50u, 0x3E60u, 0x3E70u,
  0x3E80u, 0x3E90u, 0x3EA0u, 0x3EB0u, 0x3EC0u, 0x3ED0u, 0x3EE0u, 0x3EF0u,
  0x3F00u, 0x3F10u, 0x3F20u, 0x3F30u, 0x3F40u, 0x3F50u, 0x3F60u, 0x3F70u,
  0x3F80u, 0x3F90u, 0x3FA0u, 0x3FB0u, 0x3FC0u, 0x3FD0u, 0x3FE0u, 0x3FF0u,
  0x4000u, 0x4010u, 0x4020u, 0x4030u, 0x4040u, 0x4050u, 0x4060u, 0x4070u,
  0x4080u, 0x4090u, 0x40A0u, 0x40B0u, 0x40C0u, 0x40D0u, 0x40E0u, 0x40F0u,
  0x4100u, 0x4110u, 0x4120u, 0x4130u, 0x4140u, 0x4150u, 0x4160u, 0x4170u,
  0x4180u, 0x4190u, 0x41A0u, 0x41B0u, 0x41C0u, 0x41D0u, 0x41E0u, 0x41F0u,
  0x4200u, 0x4210u, 0x4220u, 0x4230u, 0x4240u, 0x4250u, 0x4260u, 0x4270u,
  0x4280u, 0x4290u, 0x42A0u, 0x42B0u, 0x42C0u, 0x42D0u, 0x42E0u, 0x42F0u,
  0x4300u, 0x4310u, 0x4320u, 0x4330u, 0x4340u, 0x4350u, 0x4360u, 0x4370u,
  0x4380u, 0x4390u, 0x43A0u, 0x43B0u, 0x43C0u, 0x43D0u, 0x43E0u, 0x7FC0u,
  0x8000u, 0xBB00u, 0xBB80u, 0xBBC0u, 0xBC00u, 0xBC20u, 0xBC40u, 0xBC60u,
  0xBC80u, 0xBC90u, 0xBCA0u, 0xBCB0u, 0xBCC0u, 0xBCD0u, 0xBCE0u, 0xBCF0u,
  0xBD00u, 0xBD10u, 0xBD20u, 0xBD30u, 0xBD40u, 0xBD50u, 0xBD60u, 0xBD70u,
  0xBD80u, 0xBD90u, 0xBDA0u, 0xBDB0u, 0xBDC0u, 0xBDD0u, 0xBDE0u, 0xBDF0u,
  0xBE00u, 0xBE10u, 0xBE20u, 0xBE30u, 0xBE40u, 0xBE50u, 0xBE60u, 0xBE70u,
  0xBE80u, 0xBE90u, 0xBEA0u, 0xBEB0u, 0xBEC0u, 0xBED0u, 0xBEE0u, 0xBEF0u,
  0xBF00u, 0xBF10u, 0xBF20u, 0xBF30u, 0xBF40u, 0xBF50u, 0xBF60u, 0xBF70u,
  0xBF80u, 0xBF90u, 0xBFA0u, 0xBFB0u, 0xBFC0u, 0xBFD0u, 0xBFE0u, 0xBFF0u,
  0xC000u, 0xC010u, 0xC020u, 0xC030u, 0xC040u, 0xC050u, 0xC060u, 0xC070u,
  0xC080u, 0xC090u, 0xC0A0u, 0xC0B0u, 0xC0C0u, 0xC0D0u, 0xC0E0u, 0xC0F0u,
  0xC100u, 0xC110u, 0xC120u, 0xC130u, 0xC140u, 0xC150u, 0xC160u, 0xC170u,
  0xC180u, 0xC190u, 0xC1A0u, 0xC1B0u, 0xC1C0u, 0xC1D0u, 0xC1E0u, 0xC1F0u,
  0xC200u, 0xC210u, 0xC220u, 0xC230u, 0xC240u, 0xC250u, 0xC260u, 0xC270u,
  0xC280u, 0xC290u, 0xC2A0u, 0xC2B0u, 0xC2C0u, 0xC2D0u, 0xC2E0u, 0xC2F0u,
  0xC300u, 0xC310u, 0xC320u, 0xC330u, 0xC340u, 0xC350u, 0xC360u, 0xC370u,
  0xC380u, 0xC390u, 0xC3A0u, 0xC3B0u, 0xC3C0u, 0xC3D0u, 0xC3E0u, 0x7FC0u,
};

inline bfloat4 tf_fp8_nax_unpack4(uint q) {
  return as_type<bfloat4>(ushort4(
      k_dsv41_e4m3_bf16[q & 0xFFu], k_dsv41_e4m3_bf16[(q >> 8u) & 0xFFu],
      k_dsv41_e4m3_bf16[(q >> 16u) & 0xFFu], k_dsv41_e4m3_bf16[q >> 24u]));
}

inline float tf_fp8_nax_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23u);
}

inline short2 tf_fp8_nax_home(ushort l) {
  return short2(short((l & 8u) + ((l & 1u) << 2u)), short(((l & 16u) >> 2u) | ((l >> 1u) & 3u)));
}

// Lossless 4x4 uint32 transpose across lanes {base+0, base+1, base+8, base+9} for 64-byte coalesced W loads.
inline uint4 tf_fp8_nax_xpose4(uint4 q, bool p0, bool p1) {
  const uint2 s1 = simd_shuffle_xor(p0 ? uint2(q.x, q.z) : uint2(q.y, q.w), 1u);
  const uint a0 = p0 ? s1.x : q.x;
  const uint a1 = p0 ? q.y : s1.x;
  const uint a2 = p0 ? s1.y : q.z;
  const uint a3 = p0 ? q.w : s1.y;
  const uint2 s2 = simd_shuffle_xor(p1 ? uint2(a0, a1) : uint2(a2, a3), 8u);
  return uint4(p1 ? s2.x : a0, p1 ? s2.y : a1, p1 ? a2 : s2.x, p1 ? a3 : s2.y);
}

// 4-simdgroup split-K Metal 4 NAX block-FP8 projection (32 columns x TG_ROWS per TG, bit-invariant across row counts).
template <typename T, uint BANDS, bool ROWS8>
inline void tf_fp8_nax_run(const device bfloat* X_in, const device uchar* W_in, const device uchar* S_in,
                           device T* Y_in, constant TfDsv41Fp8NaxArgs& a, uint3 tg, uint sg, uint lane,
                           threadgroup float* tg_part) {
  using namespace mpp::tensor_ops;
  constexpr uint TG_ROWS = ROWS8 ? 8u : (16u * BANDS);
  constexpr uint E_CNT = ROWS8 ? 8u : 16u;
  const uint n0 = tg.x * 32u;
  const uint row0 = tg.y * TG_ROWS;
  if (n0 >= a.N || row0 >= a.R) return;

  const long bi = long(tg.z);
  const device bfloat* X = (const device bfloat*)((const device uchar*)X_in + bi * a.xs);
  const device uchar* W = W_in + bi * a.ws;
  const device uchar* S = S_in + bi * a.ss;
  device T* Y = (device T*)((device uchar*)Y_in + bi * a.ys);

  const short2 hm = tf_fp8_nax_home(ushort(lane));
  const uint hx = uint(hm.x), hy = uint(hm.y);
  const bool p0 = (lane & 1u) != 0u, p1 = (lane & 8u) != 0u;
  const uint groups = a.K / 32u;
  const uint pairs = a.K / 64u;

  const device uchar* w0 = W + ulong(n0 + hy) * a.K + hx * 4u;
  const device uchar* w1 = W + ulong(n0 + hy + 8u) * a.K + hx * 4u;
  const device uchar* w2 = W + ulong(n0 + hy + 16u) * a.K + hx * 4u;
  const device uchar* w3 = W + ulong(n0 + hy + 24u) * a.K + hx * 4u;
  const device uchar* Sn = S + ulong(tg.x) * groups;

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_mac = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_mac, execution_simdgroup> op_mac;
  auto la = op_mul.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rb = op_mul.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

  float tot[BANDS][E_CNT];
  #pragma clang loop unroll(full)
  for (uint bb = 0u; bb < BANDS; ++bb) {
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < E_CNT; ++e) tot[bb][e] = 0.0f;
  }

  uint4 n0v(0u), n1v(0u), n2v(0u), n3v(0u);
  if (sg < pairs) {
    const uint ko = sg * 64u;
    n0v = *(const device uint4*)(w0 + ko);
    n1v = *(const device uint4*)(w1 + ko);
    n2v = *(const device uint4*)(w2 + ko);
    n3v = *(const device uint4*)(w3 + ko);
  }

  for (uint pair = sg; pair < pairs; pair += 4u) {
    const uint4 q0 = n0v, q1 = n1v, q2 = n2v, q3 = n3v;
    const uint next_pair = pair + 4u;
    if (next_pair < pairs) {
      const uint nko = next_pair * 64u;
      n0v = *(const device uint4*)(w0 + nko);
      n1v = *(const device uint4*)(w1 + nko);
      n2v = *(const device uint4*)(w2 + nko);
      n3v = *(const device uint4*)(w3 + nko);
    }
    const uint4 t0 = tf_fp8_nax_xpose4(q0, p0, p1);
    const uint4 t1 = tf_fp8_nax_xpose4(q1, p0, p1);
    const uint4 t2 = tf_fp8_nax_xpose4(q2, p0, p1);
    const uint4 t3 = tf_fp8_nax_xpose4(q3, p0, p1);

    const uint g0 = pair * 2u;
    #pragma clang loop unroll(full)
    for (uint grp = 0u; grp < 2u; ++grp) {
      const float sc = tf_fp8_nax_e8m0(Sn[g0 + grp]);
      const uint k_base = (g0 + grp) * 32u;
      auto acc0 = op_mul.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
      auto acc1 = op_mul.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();

      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < 2u; ++kk) {
        const uint sub = grp * 2u + kk;
        const bfloat4 b0 = tf_fp8_nax_unpack4(t0[sub]);
        const bfloat4 b1 = tf_fp8_nax_unpack4(t1[sub]);
        const bfloat4 b2 = tf_fp8_nax_unpack4(t2[sub]);
        const bfloat4 b3 = tf_fp8_nax_unpack4(t3[sub]);
        rb[0] = b0[0]; rb[1] = b0[1]; rb[2] = b0[2]; rb[3] = b0[3];
        rb[4] = b1[0]; rb[5] = b1[1]; rb[6] = b1[2]; rb[7] = b1[3];
        rb[8] = b2[0]; rb[9] = b2[1]; rb[10] = b2[2]; rb[11] = b2[3];
        rb[12] = b3[0]; rb[13] = b3[1]; rb[14] = b3[2]; rb[15] = b3[3];

        const uint k_off = k_base + kk * 16u + hx;
        {
          const uint ra = row0 + hy;
          const uint rb_row = ra + 8u;
          const bfloat4 x0 = (ra < a.R) ? *(const device bfloat4*)(X + ulong(ra) * a.K + k_off) : bfloat4(bfloat(0.0f));
          const bfloat4 x1 = (!ROWS8 && rb_row < a.R) ? *(const device bfloat4*)(X + ulong(rb_row) * a.K + k_off) : bfloat4(bfloat(0.0f));
          la[0] = x0[0]; la[1] = x0[1]; la[2] = x0[2]; la[3] = x0[3];
          la[4] = x1[0]; la[5] = x1[1]; la[6] = x1[2]; la[7] = x1[3];
          if (kk == 0u) op_mul.run(la, rb, acc0);
          else op_mac.run(la, rb, acc0);
        }
        if (BANDS > 1u) {
          const uint ra = row0 + 16u + hy;
          const uint rb_row = ra + 8u;
          const bfloat4 x0 = (ra < a.R) ? *(const device bfloat4*)(X + ulong(ra) * a.K + k_off) : bfloat4(bfloat(0.0f));
          const bfloat4 x1 = (rb_row < a.R) ? *(const device bfloat4*)(X + ulong(rb_row) * a.K + k_off) : bfloat4(bfloat(0.0f));
          la[0] = x0[0]; la[1] = x0[1]; la[2] = x0[2]; la[3] = x0[3];
          la[4] = x1[0]; la[5] = x1[1]; la[6] = x1[2]; la[7] = x1[3];
          if (kk == 0u) op_mul.run(la, rb, acc1);
          else op_mac.run(la, rb, acc1);
        }
      }

      if (ROWS8) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 4; ++e) {
          tot[0][uint(e)] = fma(sc, acc0[e], tot[0][uint(e)]);
          tot[0][uint(4 + e)] = fma(sc, acc0[8 + e], tot[0][uint(4 + e)]);
        }
      } else {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) {
          tot[0][uint(e)] = fma(sc, acc0[e], tot[0][uint(e)]);
          if (BANDS > 1u) tot[1][uint(e)] = fma(sc, acc1[e], tot[1][uint(e)]);
        }
      }
    }
  }

  const uint sg_stride = BANDS * E_CNT * 32u;
  if (sg > 0u) {
    threadgroup float* dst = tg_part + (sg - 1u) * sg_stride;
    #pragma clang loop unroll(full)
    for (uint bb = 0u; bb < BANDS; ++bb) {
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < E_CNT; ++e) {
        dst[(bb * E_CNT + e) * 32u + lane] = tot[bb][e];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;

  #pragma clang loop unroll(full)
  for (uint bb = 0u; bb < BANDS; ++bb) {
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < E_CNT; ++e) {
      const uint idx = (bb * E_CNT + e) * 32u + lane;
      tot[bb][e] = (tot[bb][e] + tg_part[idx]) + (tg_part[sg_stride + idx] + tg_part[2u * sg_stride + idx]);
    }
    const uint ra = row0 + bb * 16u + hy;
    if (ra < a.R) {
      device T* yr = Y + ulong(ra) * a.N + n0 + hx;
      *(device vec<T, 4>*)yr = vec<T, 4>(T(tot[bb][0]), T(tot[bb][1]), T(tot[bb][2]), T(tot[bb][3]));
      const uint hi0 = ROWS8 ? 4u : 8u;
      *(device vec<T, 4>*)(yr + 16u) = vec<T, 4>(T(tot[bb][hi0]), T(tot[bb][hi0 + 1u]), T(tot[bb][hi0 + 2u]), T(tot[bb][hi0 + 3u]));
    }
    if (!ROWS8) {
      const uint rb_row = ra + 8u;
      if (rb_row < a.R) {
        device T* yr = Y + ulong(rb_row) * a.N + n0 + hx;
        *(device vec<T, 4>*)yr = vec<T, 4>(T(tot[bb][4]), T(tot[bb][5]), T(tot[bb][6]), T(tot[bb][7]));
        *(device vec<T, 4>*)(yr + 16u) = vec<T, 4>(T(tot[bb][12]), T(tot[bb][13]), T(tot[bb][14]), T(tot[bb][15]));
      }
    }
  }
}

#define TF_FP8_NAX_ARGS \
  const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], \
  const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]], \
  constant TfDsv41Fp8NaxArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_nax_r8(TF_FP8_NAX_ARGS) {
  threadgroup float tg_part[3u * 1u * 8u * 32u];
  tf_fp8_nax_run<T, 1u, true>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_nax_r16(TF_FP8_NAX_ARGS) {
  threadgroup float tg_part[3u * 1u * 16u * 32u];
  tf_fp8_nax_run<T, 1u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_nax_r32(TF_FP8_NAX_ARGS) {
  threadgroup float tg_part[3u * 2u * 16u * 32u];
  tf_fp8_nax_run<T, 2u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

template [[host_name("tf_dsv41_fp8_nax_r8_f32")]] [[kernel]] decltype(tf_dsv41_fp8_nax_r8<float>) tf_dsv41_fp8_nax_r8<float>;
template [[host_name("tf_dsv41_fp8_nax_r8_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_nax_r8<bfloat>) tf_dsv41_fp8_nax_r8<bfloat>;
template [[host_name("tf_dsv41_fp8_nax_r16_f32")]] [[kernel]] decltype(tf_dsv41_fp8_nax_r16<float>) tf_dsv41_fp8_nax_r16<float>;
template [[host_name("tf_dsv41_fp8_nax_r16_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_nax_r16<bfloat>) tf_dsv41_fp8_nax_r16<bfloat>;
template [[host_name("tf_dsv41_fp8_nax_r32_f32")]] [[kernel]] decltype(tf_dsv41_fp8_nax_r32<float>) tf_dsv41_fp8_nax_r32<float>;
template [[host_name("tf_dsv41_fp8_nax_r32_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_nax_r32<bfloat>) tf_dsv41_fp8_nax_r32<bfloat>;
#endif
