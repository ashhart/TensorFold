// Shared split-K attention merge accumulation (qwen3_5/attn_merge.metal and gemma4/glue.metal).
template <int HeadDim>
inline void tf_split_k_merge(const device float* PM, const device float* PL,
                             const device float* PO, size_t base, int nch,
                             device bfloat* out, uint lane) {
  constexpr int DPL = HeadDim / 32;
  float top = -INFINITY;
  for (int c = 0; c < nch; c++) top = metal::max(top, PM[base + c]);
  float lsum = 0.0f, acc[DPL];
  for (int i = 0; i < DPL; i++) acc[i] = 0.0f;
  for (int c = 0; c < nch; c++) {
    const float e = PL[base + c] > 0.0f ? metal::exp(PM[base + c] - top) : 0.0f;
    lsum = fma(PL[base + c], e, lsum);
    for (int i = 0; i < DPL; i++) acc[i] = fma(PO[(base + c) * HeadDim + lane * DPL + i], e, acc[i]);
  }
  for (int i = 0; i < DPL; i++) out[lane * DPL + i] = bfloat(acc[i] / lsum);
}
