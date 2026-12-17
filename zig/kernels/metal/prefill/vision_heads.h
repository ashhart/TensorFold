// Pack FP32 [head, chunk row, channel] into BF16 [image row, head * dim + channel].
template <uint DIM, uint WIDTH, bool CHECK_BOUNDS = true>
inline void tf_vis_pack_heads(const device float* src, device bfloat* dst, uint2 chunk, uint2 at) {
  if (CHECK_BOUNDS && (at.x >= WIDTH || at.y >= chunk.x)) return;
  const uint head = at.x / DIM, channel = at.x % DIM;
  dst[ulong(chunk.y + at.y) * WIDTH + at.x] = bfloat(src[(ulong(head) * chunk.x + at.y) * DIM + channel]);
}
