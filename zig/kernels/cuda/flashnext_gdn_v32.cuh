// 16 key / 32 value head (Qwen4-35B-A3B) and 8 / 16 half-head DeltaNet entries (included by flashnext_batch.cu).
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_v32(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb) {
    gdn_front<16, 32, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_v32(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * 16 * DK;
    gdn_front<16, 32, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * 32 * DV, ctl, log_rows);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_h8_v16(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb) {
    gdn_front<8, 16, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_v32(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* state, int rows, float* __restrict__ ys_out) {
    gdn_rows<16, 32>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_to_v32(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows<16, 32>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late_v32(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows_late<16, 32>(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_h8_v16(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* state, int rows, float* __restrict__ ys_out) {
    gdn_rows<8, 16>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_to_h8_v16(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows<8, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_v32(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<16, 32>(ys_in, P, norm_w, eps, out, xs);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_h8_v16(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<8, 16>(ys_in, P, norm_w, eps, out, xs);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_chain_tpr_v32(
        const float* qn, const float* kn, const float* v, const float* gb, const float* state_in, float* state_out,
        int rows, float* ys_out) {
    gdn_tpr::chain<16, 32, 2, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_chain_tpr_h8_v16(
        const float* qn, const float* kn, const float* v, const float* gb, const float* state_in, float* state_out,
        int rows, float* ys_out) {
    gdn_tpr::chain<8, 16, 2, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(gdn_fused::THREADS) fn_gdn_fused_v32(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out, int rows,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
        float* __restrict__ ys_out, int cut0, float* cut0_state, int cut1, float* cut1_state) {
    if (cut0 == 0 && cut1 == 0)
        gdn_fused::run<16, 32, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs, ys_out, 0, nullptr, 0, nullptr);
    else
        gdn_fused::run<16, 32, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs, ys_out, cut0, cut0_state, cut1, cut1_state);
}

extern "C" __global__ void __launch_bounds__(gdn_fused::THREADS) fn_gdn_fused_h8_v16(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out, int rows,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
        float* __restrict__ ys_out) {
    gdn_fused::run<8, 16, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs, ys_out, 0, nullptr, 0, nullptr);
}

extern "C" __global__ void fn_gdn_lanes_keep_v32(const fn_lanes::Lanes t) { gdn_lanes_keep<16, 32>(t); }

extern "C" __global__ void __launch_bounds__(256) fn_gdn_lanes_front_v32(
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows,
        const fn_lanes::Lanes t) {
    gdn_lanes_front<16, 32>(cw, a_log, dt_bias, qn, kn, v, gb, log_rows, t);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_lanes_chain_v32(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ gb,
        float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes t) {
    gdn_lanes_chain<16, 32>(qn, kn, v, gb, ys, log_rows, store_above, t);
}

extern "C" __global__ void fn_gdn_lanes_shift_v32(const fn_lanes::Lanes t) { gdn_lanes_shift<16, 32>(t); }
