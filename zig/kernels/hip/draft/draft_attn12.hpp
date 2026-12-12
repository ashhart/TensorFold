// gfx12 WMMA drafter attention launches (draft_attn_wmma12_impl): fp32 q/k rows, or 16-bit rows normed/rotated inline.

extern "C" {

__global__ void __launch_bounds__(256)
tf_draft_attn_wmma12_f16(const float* Q, const float* KB, const uint16_t* VB, const unsigned* mask,
                         const DraftSegment* segments, int block_rows, int heads, int kv_heads, int W, int window,
                         int layer, int parts, float* PM, float* PL, float* PO, unsigned int* flags, void* OUT) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    draft_attn_wmma12_impl<1>(Q, KB, VB, mask, segments, block_rows, heads, kv_heads, W, window, layer, parts, PM, PL,
                              PO, flags, OUT);
#else
    (void)Q; (void)KB; (void)VB; (void)mask; (void)segments; (void)block_rows; (void)heads; (void)kv_heads;
    (void)W; (void)window; (void)layer; (void)parts; (void)PM; (void)PL; (void)PO; (void)flags; (void)OUT;
    __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256)
tf_draft_attn_wmma12_bf16(const float* Q, const float* KB, const uint16_t* VB, const unsigned* mask,
                          const DraftSegment* segments, int block_rows, int heads, int kv_heads, int W, int window,
                          int layer, int parts, float* PM, float* PL, float* PO, unsigned int* flags, void* OUT) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    draft_attn_wmma12_impl<2>(Q, KB, VB, mask, segments, block_rows, heads, kv_heads, W, window, layer, parts, PM, PL,
                              PO, flags, OUT);
#else
    (void)Q; (void)KB; (void)VB; (void)mask; (void)segments; (void)block_rows; (void)heads; (void)kv_heads;
    (void)W; (void)window; (void)layer; (void)parts; (void)PM; (void)PL; (void)PO; (void)flags; (void)OUT;
    __builtin_trap();
#endif
}

// tf_draft_qk_rope then tf_draft_attn_wmma12_bf16 in one launch: q (rows, heads, 128) and k (rows, kv_heads, 128) bf16.
__global__ void __launch_bounds__(256)
tf_draft_attn_wmma12_rope_bf16(const void* Q, const void* K, const uint16_t* VB, const unsigned* mask,
                               const DraftSegment* segments, int block_rows, int heads, int kv_heads, int W, int window,
                               int layer, int parts, float* PM, float* PL, float* PO, unsigned int* flags, void* OUT,
                               const float* qn, const float* kn, const int* pos, float theta, float eps) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    draft_attn_wmma12_impl<2, true>(static_cast<const float*>(Q), static_cast<const float*>(K), VB, mask, segments,
                                    block_rows, heads, kv_heads, W, window, layer, parts, PM, PL, PO, flags, OUT, qn, kn,
                                    pos, theta, eps);
#else
    (void)Q; (void)K; (void)VB; (void)mask; (void)segments; (void)block_rows; (void)heads; (void)kv_heads;
    (void)W; (void)window; (void)layer; (void)parts; (void)PM; (void)PL; (void)PO; (void)flags; (void)OUT;
    (void)qn; (void)kn; (void)pos; (void)theta; (void)eps;
    __builtin_trap();
#endif
}

}  // extern "C"
