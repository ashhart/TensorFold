// Clean-room Metal 4.1 (M5/M6) hardware tensor-unit bucketed SwiGLU gate+up -> silu(gate)*up for qk4 experts.

struct MoeSwigluQkParams {
  uint total_slots;
  uint n_experts;
  int K;
  int N;
  int G;
  int sums_stride;
  ulong expert_stride;
};

// Bucketed NAX qk4 SwiGLU gate+up sharing LX across W_gate and W_up; grid (N / 32, n_experts, 1) of 128 threads.
kernel void moe_swiglu_gu_qk16_batched(const device bfloat* X [[buffer(0)]],
                                       const device uchar* W_gate [[buffer(1)]],
                                       const device uchar* W_up [[buffer(2)]],
                                       const device float* SUMS [[buffer(3)]],
                                       const device uint* expert_offsets [[buffer(4)]],
                                       const device uint* expert_counts [[buffer(5)]],
                                       device bfloat* Y [[buffer(6)]],
                                       constant MoeSwigluQkParams& p [[buffer(7)]],
                                       uint2 grp [[threadgroup_position_in_grid]],
                                       uint slice [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 16;
  constexpr int RUNS = 2;
  constexpr int VALUES = RUNS * SETS * 4;

  const uint tile = grp.x;
  const uint e = grp.y;
  if (e >= p.n_experts || (int)(tile * NT) >= p.N) return;
  const uint count = expert_counts[e];
  if (count == 0) return;

  const uint start_idx = expert_offsets[e];
  const device uchar* bg_blocks = W_gate + (size_t)e * (size_t)p.expert_stride + (size_t)tile * (size_t)p.G * BLOCK;
  const device uchar* bu_blocks = W_up + (size_t)e * (size_t)p.expert_stride + (size_t)tile * (size_t)p.G * BLOCK;
  const int first = p.G * (int)slice / SK;
  const int last = p.G * (int)(slice + 1) / SK;

  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)W_gate, dextents<int32_t, 2>(GS, NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const int n0 = (int)tile * NT + c0;

  threadgroup float partial[(SK - 1) * VALUES * 32];

  for (uint chunk = 0; chunk < count; chunk += ROWS) {
    const int first_row = (int)(start_idx + chunk);
    const int end_row = (int)min(start_idx + chunk + ROWS, start_idx + count);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));

    float Cg[VALUES];
    float Cu[VALUES];
    UNROLL for (int i = 0; i < VALUES; i++) { Cg[i] = 0.0f; Cu[i] = 0.0f; }

    for (int g = first; g < last; g++) {
      uint4 sbg[SETS];
      uint4 sbu[SETS];
      UNROLL for (int s = 0; s < SETS; s++) {
        sbg[s] = *(const device uint4*)(bg_blocks + (size_t)g * BLOCK + CODES + (c0 + 16 * s) * 4);
        sbu[s] = *(const device uint4*)(bu_blocks + (size_t)g * BLOCK + CODES + (c0 + 16 * s) * 4);
      }

      auto a = xs.slice(g * GS, first_row);
      LX.load(a);

      const int row_base = first_row + r0;
      const device float* gs = SUMS + (size_t)g * p.sums_stride;
      const float xs0 = (row_base < end_row) ? gs[row_base] : 0.0f;
      const float xs1 = (row_base + 8 < end_row) ? gs[row_base + 8] : 0.0f;

      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bg(
          (device uchar*)bg_blocks + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
      op.run(LX, bg, P);
      UNROLL for (int s = 0; s < SETS; s++) {
        UNROLL for (int j = 0; j < 4; j++) {
          const float sc = as_type<float>(sbg[s][j] << 16);
          const float bi = as_type<float>(sbg[s][j] & 0xFFFF0000u);
          Cg[accIdx(0, s, j)] = fma(sc, P[opPlace(0, s, j)], fma(bi, xs0, Cg[accIdx(0, s, j)]));
          Cg[accIdx(1, s, j)] = fma(sc, P[opPlace(1, s, j)], fma(bi, xs1, Cg[accIdx(1, s, j)]));
        }
      }

      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> bu(
          (device uchar*)bu_blocks + (size_t)g * BLOCK, dextents<int32_t, 2>(GS, NT));
      op.run(LX, bu, P);
      UNROLL for (int s = 0; s < SETS; s++) {
        UNROLL for (int j = 0; j < 4; j++) {
          const float sc = as_type<float>(sbu[s][j] << 16);
          const float bi = as_type<float>(sbu[s][j] & 0xFFFF0000u);
          Cu[accIdx(0, s, j)] = fma(sc, P[opPlace(0, s, j)], fma(bi, xs0, Cu[accIdx(0, s, j)]));
          Cu[accIdx(1, s, j)] = fma(sc, P[opPlace(1, s, j)], fma(bi, xs1, Cu[accIdx(1, s, j)]));
        }
      }
    }

    // Two-pass SK reduction reusing a single 6 KiB partial buffer (well under 16 KiB TGEM cliff).
    if (slice > 0) {
      UNROLL for (int i = 0; i < VALUES; i++) partial[((slice - 1) * VALUES + i) * 32 + lane] = Cg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
      UNROLL for (int s = 0; s < SK - 1; s++) {
        UNROLL for (int i = 0; i < VALUES; i++) Cg[i] += partial[(s * VALUES + i) * 32 + lane];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slice > 0) {
      UNROLL for (int i = 0; i < VALUES; i++) partial[((slice - 1) * VALUES + i) * 32 + lane] = Cu[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
      UNROLL for (int s = 0; s < SK - 1; s++) {
        UNROLL for (int i = 0; i < VALUES; i++) Cu[i] += partial[(s * VALUES + i) * 32 + lane];
      }
      UNROLL for (int k = 0; k < RUNS; k++) {
        const int m = first_row + r0 + 8 * k;
        if (m < end_row) {
          device bfloat* row = Y + (size_t)m * p.N;
          UNROLL for (int s = 0; s < SETS; s++) {
            float4 fv;
            UNROLL for (int j = 0; j < 4; j++) {
              const float gv = Cg[accIdx(k, s, j)];
              const float uv = Cu[accIdx(k, s, j)];
              fv[j] = (gv / (1.0f + exp(-gv))) * uv;
            }
            *(device vec<bfloat, 4>*)(row + n0 + 16 * s) = vec<bfloat, 4>(fv);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
