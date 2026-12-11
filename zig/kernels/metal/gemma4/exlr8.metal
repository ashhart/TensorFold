// Kindling AI EXLR8 row tables retain the core's FP32 reconstruction through the trained token-scale operation.
#pragma clang fp contract(off)
kernel void tf_gemma4_exlr8_lookup(const device uint* ids [[buffer(0)]], const device uchar* weights [[buffer(1)]],
    constant TfDenseJob& j [[buffer(2)]], device float* out [[buffer(3)]], constant uint& rows [[buffer(4)]],
    uint at [[thread_position_in_grid]]) {
  if (ulong(at) >= ulong(rows) * j.ins) return;
  out[at] = tf_e8_dense_v4(weights, j.format, ids[at / j.ins], j.in0 + at % j.ins,
      j.out_total, j.in_total, j.w, j.s, j.pad0);
}

// The projection is BF16; the lookup table is FP32 until multiplication by the trained BF16 scalar.
kernel void tf_gemma4_ple_exlr8(const device bfloat* p [[buffer(0)]], const device float* table [[buffer(1)]],
    const device bfloat* norm [[buffer(2)]], device bfloat* out [[buffer(3)]], constant uint& parts [[buffer(4)]],
    constant float4& scalars [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 at [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  // position inputs are all uint2 (Metal refuses a scalar beside a vector); a scalar would read the same .x
  const uint t = at.x;
  threadgroup float sums[2];
  const ulong base = (ulong(group.x) * parts + group.y) * 256 + t * 4;
  float x[4], acc = 0.0f;
  for (uint i = 0; i < 4; ++i) { x[i] = float(bfloat(float(p[base + i]) * scalars.x)); acc += x[i] * x[i]; }
  for (uint s = 1; s < 32; s *= 2) acc += simd_shuffle_xor(acc, s);
  if (lane == 0) sums[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = metal::precise::rsqrt((sums[0] + sums[1]) / 256.0f + scalars.w);
  for (uint i = 0; i < 4; ++i) {
    const float y = float(bfloat(float(norm[t * 4 + i]) * float(bfloat(x[i] * inv))));
    const float token = float(bfloat(table[base + i] * scalars.y));
    out[base + i] = bfloat(float(bfloat(y + token)) * scalars.z);
  }
}

// Gemma's existing BF16 GeGLU steps on the per-layer gate and one layer slice of each token's inputs.
kernel void tf_gemma4_exlr8_geglu(const device bfloat* gate [[buffer(0)]], const device bfloat* inputs [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant uint& layer [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
  const bfloat x = gate[ulong(at.y) * 256 + at.x];
  const bfloat cube = bfloat(metal::pow(float(x), 3.0f));
  const bfloat inner = bfloat(float(x) + float(bfloat(float(bfloat(0.044715f)) * float(cube))));
  const bfloat th = bfloat(metal::precise::tanh(float(bfloat(float(bfloat(0.7978845608028654f)) * float(inner)))));
  const bfloat gelu = bfloat(float(bfloat(0.5f * float(x))) * float(bfloat(1.0f + float(th))));
  out[ulong(at.y) * 256 + at.x] = bfloat(float(gelu) * float(inputs[ulong(at.y) * 10752 + layer * 256 + at.x]));
}
