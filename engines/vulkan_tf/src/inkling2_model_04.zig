//! Inkling2Model's functions, part 4 of 8: dispatchLoopNormPairQkvF16 to dispatchArgmax.
const gpu = @import("gpu.zig");
const gguf = @import("gguf.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kink2.ceilDiv;
const ControllerWeights = @import("inkling2.zig").ControllerWeights;
const GATE_RANK = @import("inkling2.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const LayerWeights = @import("inkling2.zig").LayerWeights;
const align256 = @import("inkling2.zig").align256;
const dispatchLoopCtrlApply = Inkling2Model.dispatchLoopCtrlApply;
const dispatchLoopCtrlDown = Inkling2Model.dispatchLoopCtrlDown;
const dispatchLoopNormPair = Inkling2Model.dispatchLoopNormPair;
const dispatchLoopNormPairF16 = Inkling2Model.dispatchLoopNormPairF16;
const dispatchRmsNorm = Inkling2Model.dispatchRmsNorm;
const dispatchRmsNormF16 = Inkling2Model.dispatchRmsNormF16;
const dispatchRmsNormF16InOut = Inkling2Model.dispatchRmsNormF16InOut;

pub fn dispatchLoopNormPairQkvF16(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    ar_q: BufferRef,
    ar_k: BufferRef,
    ar_v: BufferRef,
    msg_w_q: BufferRef,
    msg_w_k: BufferRef,
    msg_w_v: BufferRef,
    hm_f16_out: BufferRef,
    rows: u32,
) void {
    enc.setPipeline(self.p.loop_norm_pair_qkv_f16.?);
    enc.setRef(ar_q, 0);
    enc.setRef(ar_k, 1);
    enc.setRef(ar_v, 2);
    enc.setBuffer(self.bank0_buf, 0, 3);
    enc.setBuffer(self.bank1_buf, 0, 4);
    enc.setRef(msg_w_q, 5);
    enc.setRef(msg_w_k, 6);
    enc.setRef(msg_w_v, 7);
    enc.setRef(hm_f16_out, 8);
    enc.setU32Pair(rows, HIDDEN_SIZE, 9);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchLoopNormPairQkvF32(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    ar_q: BufferRef,
    ar_k: BufferRef,
    ar_v: BufferRef,
    msg_w_q: BufferRef,
    msg_w_k: BufferRef,
    msg_w_v: BufferRef,
    hm_f32_out: BufferRef,
    rows: u32,
) void {
    enc.setPipeline(self.p.loop_norm_pair_qkv_f32.?);
    enc.setRef(ar_q, 0);
    enc.setRef(ar_k, 1);
    enc.setRef(ar_v, 2);
    enc.setBuffer(self.bank0_buf, 0, 3);
    enc.setBuffer(self.bank1_buf, 0, 4);
    enc.setRef(msg_w_q, 5);
    enc.setRef(msg_w_k, 6);
    enc.setRef(msg_w_v, 7);
    enc.setRef(hm_f32_out, 8);
    enc.setU32Pair(rows, HIDDEN_SIZE, 9);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn dispatchLoopBlendRmsNorm(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    h_ref: BufferRef,
    msg_w_ref: BufferRef,
    f_ref: BufferRef,
    g_ref: BufferRef,
    norm_w: BufferRef,
    out_ref: BufferRef,
    rows: u32,
) void {
    enc.setPipeline(self.p.loop_blend_rms_norm.?);
    enc.setRef(h_ref, 0);
    enc.setBuffer(self.bank0_buf, 0, 1);
    enc.setBuffer(self.bank1_buf, 0, 2);
    enc.setRef(msg_w_ref, 3);
    enc.setRef(f_ref, 4);
    enc.setRef(g_ref, 5);
    enc.setRef(norm_w, 6);
    enc.setRef(out_ref, 7);
    enc.setU32Pair(rows, HIDDEN_SIZE, 8);
    enc.dispatchGroups(rows, 1, 1);
}

pub fn selectLoopCtrlUpPipe(self: *const Inkling2Model) ?Pipeline {
    if (self.cur_cfg.use_lds_v4 and self.p.loop_ctrl_up_blend_wmma_k64_v4 != null)
        return self.p.loop_ctrl_up_blend_wmma_k64_v4;
    return self.p.loop_ctrl_up_blend_wmma;
}

pub fn loopCtrlUpSupportsF16(self: *const Inkling2Model) bool {
    return self.cur_cfg.use_lds_v4 and self.p.loop_ctrl_up_blend_wmma_k64_v4 != null;
}

pub fn dispatchLoopCtrlUpBlendWmma(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    h_ref: BufferRef,
    msg_w_ref: BufferRef,
    zeta_f16_off: usize,
    ctrl: ControllerWeights,
    out_ref: BufferRef,
    rows: u32,
    out_f16: bool,
) void {
    const is_k64_v4 = self.loopCtrlUpSupportsF16();
    const pipe = if (is_k64_v4) self.p.loop_ctrl_up_blend_wmma_k64_v4.? else self.p.loop_ctrl_up_blend_wmma.?;
    const h_packed: u32 = if (out_f16 and is_k64_v4) (HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) else HIDDEN_SIZE;
    enc.setPipeline(pipe);
    enc.setRef(h_ref, 0);
    enc.setBuffer(self.bank0_buf, 0, 1);
    enc.setBuffer(self.bank1_buf, 0, 2);
    enc.setRef(msg_w_ref, 3);
    enc.setBuffer(self.x_f16_buf, zeta_f16_off, 4);
    enc.setRef(ctrl.forget, 5);
    enc.setRef(ctrl.gain, 6);
    enc.setRef(out_ref, 7);
    enc.setU32Pair(rows, h_packed, 8);
    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kprefill.LOOP_CTRL_WMMA_TILE_N), ceilDiv(rows, kprefill.LOOP_CTRL_WMMA_TILE_M), 1);
}

pub fn dispatchLoopCtrlUpBlendQkvWmma(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    ar_q: BufferRef,
    msg_w_q: BufferRef,
    ctrls: [4]ControllerWeights,
    y0: BufferRef,
    rows: u32,
    is_global_u32: u32,
    out_f16: bool,
) void {
    const h_packed: u32 = if (out_f16) (HIDDEN_SIZE | kprefill.LOOP_CTRL_OUT_F16_BIT) else HIDDEN_SIZE;
    enc.setPipeline(self.p.loop_ctrl_up_blend_qkv_k64_v4.?);
    enc.setRef(ar_q, 0);
    enc.setBuffer(self.bank0_buf, 0, 1);
    enc.setBuffer(self.bank1_buf, 0, 2);
    enc.setRef(msg_w_q, 3);
    enc.setBuffer(self.x_f16_buf, 0, 4);
    enc.setRef(ctrls[0].forget, 5);
    enc.setRef(ctrls[1].forget, 6);
    enc.setRef(ctrls[2].forget, 7);
    enc.setRef(ctrls[0].gain, 8);
    enc.setRef(ctrls[1].gain, 9);
    enc.setRef(ctrls[2].gain, 10);
    enc.setRef(y0, 11);
    enc.setU32Pair(rows, h_packed, 12);
    enc.setU32Pair(is_global_u32, 0, 13);
    enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kprefill.LOOP_CTRL_WMMA_TILE_N), ceilDiv(rows, kprefill.LOOP_CTRL_WMMA_TILE_M), 1);
}

pub fn selectDense128K64Pipe(self: *const Inkling2Model) ?Pipeline {
    if (!self.cur_cfg.use_dense_k64) return null;
    if (self.cur_cfg.use_lds_v4 and self.p.gemm_wmma_128x64_qk4_256_k64_v4 != null)
        return self.p.gemm_wmma_128x64_qk4_256_k64_v4;
    return self.p.gemm_wmma_128x64_qk4_256_k64;
}

pub fn selectF16NtK64Pipe(self: *const Inkling2Model, k: u32) ?Pipeline {
    if (k < 4096 or !self.cur_cfg.use_dense_k64) return null;
    if (self.cur_cfg.use_lds_v4 and self.p.gemm_wmma_64x64_f16_nt_k64_v4 != null)
        return self.p.gemm_wmma_64x64_f16_nt_k64_v4;
    return self.p.gemm_wmma_64x64_f16_nt_k64;
}

pub fn dispatchF16Wmma(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_off: usize, w_f16: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
    const f16_k64_pipe = self.selectF16NtK64Pipe(k);
    const pipe = if (rows >= 48 and f16_k64_pipe != null)
        f16_k64_pipe.?
    else if (rows >= 48 and self.p.gemm_wmma_64x64_f16_nt != null)
        self.p.gemm_wmma_64x64_f16_nt.?
    else
        self.p.gemm_wmma_f16_nt.?;
    enc.setPipeline(pipe);
    enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
    enc.setRef(w_f16, 1);
    enc.setRef(y_ref, 2);
    enc.setU32Pair(rows, n, 3);
    enc.setU32Pair(k, 0, 4);
    enc.dispatchGroups(ceilDiv(n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
}

pub fn dispatchSplitKReduce(self: *const Inkling2Model, enc: *gpu.Encoder, sk_buf_off: usize, y_ref: BufferRef, total_elems: u32, sk: u32) void {
    enc.setPipeline(self.p.splitk_reduce.?);
    enc.setBuffer(self.splitk_buf, sk_buf_off, 0);
    enc.setRef(y_ref, 1);
    enc.setU32Pair(total_elems, sk, 2);
    enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
}

pub fn dispatchSplitKReduceF16(self: *const Inkling2Model, enc: *gpu.Encoder, sk_buf_off: usize, out_f16_ref: BufferRef, total_elems: u32, sk: u32) void {
    enc.setPipeline(self.p.splitk_reduce.?);
    enc.setBuffer(self.splitk_buf, sk_buf_off, 0);
    enc.setRef(out_f16_ref, 1);
    enc.setU32Pair(total_elems, sk | kpack.SPLITK_OUT_F16_BIT, 2);
    enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
}

pub fn dispatchF16WmmaSplitK(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    x_f16_off: usize,
    w_f16: BufferRef,
    y_ref: BufferRef,
    rows: u32,
    k: u32,
    n: u32,
    sk: u32,
    sk_buf_off: usize,
) bool {
    const need = align256(@as(usize, sk) * @as(usize, rows) * @as(usize, n) * 4);
    const sk_pipe_opt: ?Pipeline = self.selectF16NtK64Pipe(k) orelse self.p.gemm_wmma_64x64_f16_nt;
    if (rows >= 48 and sk > 1 and sk_pipe_opt != null and self.p.splitk_reduce != null and sk_buf_off + need <= self.splitk_buf.len) {
        enc.setPipeline(sk_pipe_opt.?);
        enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
        enc.setRef(w_f16, 1);
        enc.setBuffer(self.splitk_buf, sk_buf_off, 2);
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, sk, 4);
        enc.dispatchGroups(ceilDiv(n, kprefill.WMMA_TILE_N), ceilDiv(rows, kprefill.WMMA_TILE_M64), sk);
        return true;
    }
    self.dispatchF16Wmma(enc, x_f16_off, w_f16, y_ref, rows, k, n);
    return false;
}

pub fn dispatchLoopControlQkv(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    ar_q: BufferRef,
    ar_k: BufferRef,
    ar_v: BufferRef,
    msg_w_q: BufferRef,
    msg_w_k: BufferRef,
    msg_w_v: BufferRef,
    ctrls: [4]ControllerWeights,
    lw: *const LayerWeights,
    q_norm_ref: BufferRef,
    k_norm_ref: BufferRef,
    v_norm_ref: BufferRef,
    rows: u32,
    out_f16: bool,
) bool {
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const row_2h_bytes: usize = row_h_bytes * 2;
    const row_r_bytes: usize = @as(usize, rows) * @as(usize, GATE_RANK) * 4;
    const z0 = self.zeta_buf.view(0);
    const z1 = self.zeta_buf.view(row_r_bytes);
    const z2 = self.zeta_buf.view(2 * row_r_bytes);
    const y0 = self.hm_norm_buf.view(0);
    const y1 = self.hm_norm_buf.view(row_h_bytes);
    const y2 = self.hm_norm_buf.view(2 * row_h_bytes);

    if (rows >= 16 and self.use_wmma and self.p.gemm_wmma_f16_nt != null and self.p.loop_norm_pair_f16 != null and self.p.loop_blend_rms_norm != null) {
        const hm_f16_stride: usize = @as(usize, rows) * (2 * @as(usize, HIDDEN_SIZE)) * 2;
        const z_f16_stride: usize = @as(usize, rows) * @as(usize, GATE_RANK) * 2;

        if (self.p.loop_norm_pair_qkv_f16 != null) {
            self.dispatchLoopNormPairQkvF16(enc, ar_q, ar_k, ar_v, msg_w_q, msg_w_k, msg_w_v, self.x_f16_buf.view(0), rows);
        } else {
            self.dispatchLoopNormPairF16(enc, ar_q, msg_w_q, self.x_f16_buf.view(0), rows);
            self.dispatchLoopNormPairF16(enc, ar_k, msg_w_k, self.x_f16_buf.view(hm_f16_stride), rows);
            self.dispatchLoopNormPairF16(enc, ar_v, msg_w_v, self.x_f16_buf.view(2 * hm_f16_stride), rows);
        }
        enc.barrier();

        const down_sk: u32 = 4;
        const down_sk_stride: usize = align256(@as(usize, down_sk) * @as(usize, rows) * @as(usize, GATE_RANK) * 4);
        const has_f16_sk = (self.p.gemm_wmma_64x64_f16_nt != null) or (self.selectF16NtK64Pipe(2 * HIDDEN_SIZE) != null);
        const qkv_sk: u32 = if (rows >= 48 and 3 * down_sk_stride <= self.splitk_buf.len and has_f16_sk and self.p.splitk_reduce != null) down_sk else 1;
        const used_down_sk = self.dispatchF16WmmaSplitK(enc, 0, ctrls[0].down, z0, rows, 2 * HIDDEN_SIZE, GATE_RANK, qkv_sk, 0);
        _ = self.dispatchF16WmmaSplitK(enc, hm_f16_stride, ctrls[1].down, z1, rows, 2 * HIDDEN_SIZE, GATE_RANK, qkv_sk, down_sk_stride);
        _ = self.dispatchF16WmmaSplitK(enc, 2 * hm_f16_stride, ctrls[2].down, z2, rows, 2 * HIDDEN_SIZE, GATE_RANK, qkv_sk, 2 * down_sk_stride);
        enc.barrier();
        if (used_down_sk) {
            const z_elems = rows * GATE_RANK;
            self.dispatchSplitKReduceF16(enc, 0, self.x_f16_buf.view(0), z_elems, down_sk);
            self.dispatchSplitKReduceF16(enc, down_sk_stride, self.x_f16_buf.view(z_f16_stride), z_elems, down_sk);
            self.dispatchSplitKReduceF16(enc, 2 * down_sk_stride, self.x_f16_buf.view(2 * z_f16_stride), z_elems, down_sk);
            enc.barrier();
        } else {
            self.dispatchF32ToF16(enc, z0, 0, 3 * rows * GATE_RANK);
            enc.barrier();
        }

        const use_qkv_blend = self.cur_cfg.use_qkv_blend and self.p.loop_ctrl_up_blend_qkv_k64_v4 != null;
        if (use_qkv_blend or self.selectLoopCtrlUpPipe() != null) {
            const up_supports_f16 = use_qkv_blend or self.loopCtrlUpSupportsF16();
            const use_y_f16 = out_f16 and self.cur_cfg.use_loop_y_f16 and self.p.rms_norm_f16_inout != null and up_supports_f16;
            if (use_y_f16) {
                const row_h_f16_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 2;
                const yf0 = self.hm_norm_buf.view(0);
                const yf1 = self.hm_norm_buf.view(row_h_f16_bytes);
                const yf2 = self.hm_norm_buf.view(2 * row_h_f16_bytes);
                if (use_qkv_blend) {
                    const is_global_u32: u32 = if (ar_k.gpu_addr != ar_q.gpu_addr) 1 else 0;
                    self.dispatchLoopCtrlUpBlendQkvWmma(enc, ar_q, msg_w_q, ctrls, yf0, rows, is_global_u32, true);
                } else {
                    self.dispatchLoopCtrlUpBlendWmma(enc, ar_q, msg_w_q, 0, ctrls[0], yf0, rows, true);
                    self.dispatchLoopCtrlUpBlendWmma(enc, ar_k, msg_w_k, z_f16_stride, ctrls[1], yf1, rows, true);
                    self.dispatchLoopCtrlUpBlendWmma(enc, ar_v, msg_w_v, 2 * z_f16_stride, ctrls[2], yf2, rows, true);
                }
                enc.barrier();

                self.dispatchRmsNormF16InOut(enc, yf0, lw.q_inp_norm, self.x_f16_buf.view(0), rows);
                self.dispatchRmsNormF16InOut(enc, yf1, lw.k_inp_norm, self.x_f16_buf.view(self.x_f16_stride), rows);
                self.dispatchRmsNormF16InOut(enc, yf2, lw.v_inp_norm, self.x_f16_buf.view(2 * self.x_f16_stride), rows);
                enc.barrier();
                return true;
            }

            if (use_qkv_blend) {
                const is_global_u32: u32 = if (ar_k.gpu_addr != ar_q.gpu_addr) 1 else 0;
                self.dispatchLoopCtrlUpBlendQkvWmma(enc, ar_q, msg_w_q, ctrls, y0, rows, is_global_u32, false);
            } else {
                self.dispatchLoopCtrlUpBlendWmma(enc, ar_q, msg_w_q, 0, ctrls[0], y0, rows, false);
                self.dispatchLoopCtrlUpBlendWmma(enc, ar_k, msg_w_k, z_f16_stride, ctrls[1], y1, rows, false);
                self.dispatchLoopCtrlUpBlendWmma(enc, ar_v, msg_w_v, 2 * z_f16_stride, ctrls[2], y2, rows, false);
            }
            enc.barrier();

            if (out_f16) {
                self.dispatchRmsNormF16(enc, y0, lw.q_inp_norm, self.x_f16_buf.view(0), rows);
                self.dispatchRmsNormF16(enc, y1, lw.k_inp_norm, self.x_f16_buf.view(self.x_f16_stride), rows);
                self.dispatchRmsNormF16(enc, y2, lw.v_inp_norm, self.x_f16_buf.view(2 * self.x_f16_stride), rows);
                enc.barrier();
                return true;
            }

            self.dispatchRmsNorm(enc, y0, lw.q_inp_norm, q_norm_ref, rows);
            self.dispatchRmsNorm(enc, y1, lw.k_inp_norm, k_norm_ref, rows);
            self.dispatchRmsNorm(enc, y2, lw.v_inp_norm, v_norm_ref, rows);
            enc.barrier();
            return false;
        }

        const g0 = self.hm_norm_buf.view(3 * row_h_bytes);
        const g1 = self.hm_norm_buf.view(4 * row_h_bytes);
        const g2 = self.hm_norm_buf.view(5 * row_h_bytes);

        self.dispatchF16Wmma(enc, 0, ctrls[0].forget, y0, rows, GATE_RANK, HIDDEN_SIZE);
        self.dispatchF16Wmma(enc, z_f16_stride, ctrls[1].forget, y1, rows, GATE_RANK, HIDDEN_SIZE);
        self.dispatchF16Wmma(enc, 2 * z_f16_stride, ctrls[2].forget, y2, rows, GATE_RANK, HIDDEN_SIZE);
        self.dispatchF16Wmma(enc, 0, ctrls[0].gain, g0, rows, GATE_RANK, HIDDEN_SIZE);
        self.dispatchF16Wmma(enc, z_f16_stride, ctrls[1].gain, g1, rows, GATE_RANK, HIDDEN_SIZE);
        self.dispatchF16Wmma(enc, 2 * z_f16_stride, ctrls[2].gain, g2, rows, GATE_RANK, HIDDEN_SIZE);
        enc.barrier();

        self.dispatchLoopBlendRmsNorm(enc, ar_q, msg_w_q, y0, g0, lw.q_inp_norm, q_norm_ref, rows);
        self.dispatchLoopBlendRmsNorm(enc, ar_k, msg_w_k, y1, g1, lw.k_inp_norm, k_norm_ref, rows);
        self.dispatchLoopBlendRmsNorm(enc, ar_v, msg_w_v, y2, g2, lw.v_inp_norm, v_norm_ref, rows);
        enc.barrier();
        return false;
    }

    const hm0 = self.hm_norm_buf.view(0);
    const hm1 = self.hm_norm_buf.view(row_2h_bytes);
    const hm2 = self.hm_norm_buf.view(2 * row_2h_bytes);
    if (self.p.loop_norm_pair_qkv_f32 != null) {
        self.dispatchLoopNormPairQkvF32(enc, ar_q, ar_k, ar_v, msg_w_q, msg_w_k, msg_w_v, hm0, rows);
    } else {
        self.dispatchLoopNormPair(enc, ar_q, msg_w_q, hm0, rows);
        self.dispatchLoopNormPair(enc, ar_k, msg_w_k, hm1, rows);
        self.dispatchLoopNormPair(enc, ar_v, msg_w_v, hm2, rows);
    }
    enc.barrier();

    self.dispatchLoopCtrlDown(enc, hm0, ctrls[0].down, z0, rows);
    self.dispatchLoopCtrlDown(enc, hm1, ctrls[1].down, z1, rows);
    self.dispatchLoopCtrlDown(enc, hm2, ctrls[2].down, z2, rows);
    enc.barrier();

    self.dispatchLoopCtrlApply(enc, ar_q, msg_w_q, z0, ctrls[0], y0, rows);
    self.dispatchLoopCtrlApply(enc, ar_k, msg_w_k, z1, ctrls[1], y1, rows);
    self.dispatchLoopCtrlApply(enc, ar_v, msg_w_v, z2, ctrls[2], y2, rows);
    enc.barrier();

    if (out_f16) {
        self.dispatchRmsNormF16(enc, y0, lw.q_inp_norm, self.x_f16_buf.view(0), rows);
        self.dispatchRmsNormF16(enc, y1, lw.k_inp_norm, self.x_f16_buf.view(self.x_f16_stride), rows);
        self.dispatchRmsNormF16(enc, y2, lw.v_inp_norm, self.x_f16_buf.view(2 * self.x_f16_stride), rows);
        enc.barrier();
        return true;
    }

    self.dispatchRmsNorm(enc, y0, lw.q_inp_norm, q_norm_ref, rows);
    self.dispatchRmsNorm(enc, y1, lw.k_inp_norm, k_norm_ref, rows);
    self.dispatchRmsNorm(enc, y2, lw.v_inp_norm, v_norm_ref, rows);
    enc.barrier();
    return false;
}

pub fn dispatchLoopControlSingle(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    h_ref: BufferRef,
    msg_w_ref: BufferRef,
    ctrl: ControllerWeights,
    norm_w: BufferRef,
    out_ref: BufferRef,
    rows: u32,
    out_f16: bool,
) bool {
    const row_h_bytes: usize = @as(usize, rows) * @as(usize, HIDDEN_SIZE) * 4;
    const hm0 = self.hm_norm_buf.view(0);
    const z0 = self.zeta_buf.view(0);
    const y0 = self.hm_norm_buf.view(0);
    const g0 = self.hm_norm_buf.view(row_h_bytes);

    if (rows >= 16 and self.use_wmma and self.p.gemm_wmma_f16_nt != null and self.p.loop_norm_pair_f16 != null and self.p.loop_blend_rms_norm != null) {
        self.dispatchLoopNormPairF16(enc, h_ref, msg_w_ref, self.x_f16_buf.view(0), rows);
        enc.barrier();

        const used_down_sk = self.dispatchF16WmmaSplitK(enc, 0, ctrl.down, z0, rows, 2 * HIDDEN_SIZE, GATE_RANK, 8, 0);
        enc.barrier();
        if (used_down_sk) {
            self.dispatchSplitKReduceF16(enc, 0, self.x_f16_buf.view(0), rows * GATE_RANK, 8);
            enc.barrier();
        } else {
            self.dispatchF32ToF16(enc, z0, 0, rows * GATE_RANK);
            enc.barrier();
        }

        if (self.selectLoopCtrlUpPipe() != null) {
            const use_y_f16 = out_f16 and self.cur_cfg.use_loop_y_f16 and self.p.rms_norm_f16_inout != null and self.loopCtrlUpSupportsF16();
            if (use_y_f16) {
                self.dispatchLoopCtrlUpBlendWmma(enc, h_ref, msg_w_ref, 0, ctrl, y0, rows, true);
                enc.barrier();

                self.dispatchRmsNormF16InOut(enc, y0, norm_w, self.x_f16_buf.view(0), rows);
                enc.barrier();
                return true;
            }

            self.dispatchLoopCtrlUpBlendWmma(enc, h_ref, msg_w_ref, 0, ctrl, y0, rows, false);
            enc.barrier();

            if (out_f16) {
                self.dispatchRmsNormF16(enc, y0, norm_w, self.x_f16_buf.view(0), rows);
                enc.barrier();
                return true;
            }

            self.dispatchRmsNorm(enc, y0, norm_w, out_ref, rows);
            enc.barrier();
            return false;
        }

        self.dispatchF16Wmma(enc, 0, ctrl.forget, y0, rows, GATE_RANK, HIDDEN_SIZE);
        self.dispatchF16Wmma(enc, 0, ctrl.gain, g0, rows, GATE_RANK, HIDDEN_SIZE);
        enc.barrier();

        self.dispatchLoopBlendRmsNorm(enc, h_ref, msg_w_ref, y0, g0, norm_w, out_ref, rows);
        enc.barrier();
        return false;
    }

    self.dispatchLoopNormPair(enc, h_ref, msg_w_ref, hm0, rows);
    enc.barrier();

    self.dispatchLoopCtrlDown(enc, hm0, ctrl.down, z0, rows);
    enc.barrier();

    self.dispatchLoopCtrlApply(enc, h_ref, msg_w_ref, z0, ctrl, y0, rows);
    enc.barrier();

    self.dispatchRmsNorm(enc, y0, norm_w, out_ref, rows);
    enc.barrier();
    return false;
}

pub fn dispatchFwht128(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, dst_ref: BufferRef, rows: u32, k_dim: u32) void {
    enc.setPipeline(self.p.fwht128.?);
    enc.setRef(src_ref, 0);
    enc.setRef(dst_ref, 1);
    enc.setU32Pair(rows, k_dim, 2);
    enc.dispatchGroups(k_dim / gguf.QK3_128_TILE_ELEMS, rows, 1);
}

pub fn dispatchShortConv(
    self: *const Inkling2Model,
    enc: *gpu.Encoder,
    x_ref: BufferRef,
    w_ref: BufferRef,
    dyn_addr: u64,
    hist_ref: BufferRef,
    out_ref: BufferRef,
    rows: u32,
    c_dim: u32,
    is_dyn: bool,
) bool {
    if (rows >= 64 and self.p.short_conv_prefill != null and self.p.short_conv_hist_update != null) {
        enc.setPipeline(self.p.short_conv_prefill.?);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setAddr(dyn_addr, 2);
        enc.setRef(hist_ref, 3);
        enc.setRef(out_ref, 4);
        enc.setU32Pair(rows, c_dim, 5);
        enc.setU32Pair(@intFromBool(is_dyn), 0, 6);
        enc.dispatchGroups(ceilDiv(c_dim, kink2.SHORT_CONV_PREFILL_TILE_C), ceilDiv(rows, kink2.SHORT_CONV_PREFILL_TILE_R), 1);
        return true;
    }
    enc.setPipeline(self.p.short_conv);
    enc.setRef(x_ref, 0);
    enc.setRef(w_ref, 1);
    enc.setAddr(dyn_addr, 2);
    enc.setRef(hist_ref, 3);
    enc.setRef(out_ref, 4);
    enc.setU32Pair(rows, c_dim, 5);
    enc.setU32Pair(@intFromBool(is_dyn), 0, 6);
    enc.dispatchGroups(ceilDiv(c_dim, kink2.VEC_WG_SIZE), 1, 1);
    return false;
}

pub fn dispatchShortConvHistUpdate(self: *const Inkling2Model, enc: *gpu.Encoder, x_ref: BufferRef, hist_ref: BufferRef, rows: u32, c_dim: u32) void {
    enc.setPipeline(self.p.short_conv_hist_update.?);
    enc.setRef(x_ref, 0);
    enc.setRef(hist_ref, 1);
    enc.setU32Pair(rows, c_dim, 2);
    enc.dispatchGroups(ceilDiv(c_dim, kink2.VEC_WG_SIZE), 1, 1);
}

pub fn dispatchF32ToF16Ref(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, dst_ref: BufferRef, n_elems: u32) void {
    enc.setPipeline(self.p.f32_to_f16);
    enc.setRef(src_ref, 0);
    enc.setRef(dst_ref, 1);
    enc.setU32Pair(n_elems, 0, 2);
    enc.dispatchGroups(ceilDiv(n_elems, kops.conv_elems_per_wg), 1, 1);
}

pub fn dispatchF32ToF16(self: *const Inkling2Model, enc: *gpu.Encoder, src_ref: BufferRef, dst_off: usize, n_elems: u32) void {
    self.dispatchF32ToF16Ref(enc, src_ref, self.x_f16_buf.view(dst_off), n_elems);
}

pub fn dispatchF16Proj(self: *const Inkling2Model, enc: *gpu.Encoder, x_f16_off: usize, w_f16: BufferRef, y_ref: BufferRef, rows: u32, k: u32, n: u32) void {
    if (rows >= 2 and self.use_wmma and self.p.gemm_wmma_f16_nt != null) {
        self.dispatchF16Wmma(enc, x_f16_off, w_f16, y_ref, rows, k, n);
    } else {
        enc.setPipeline(self.p.gemm_simd_f16);
        enc.setBuffer(self.x_f16_buf, x_f16_off, 0);
        enc.setRef(w_f16, 1);
        enc.setRef(y_ref, 2);
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, 1, 4);
        enc.dispatchGroups(ceilDiv(n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
    }
}

pub fn dispatchArgmax(self: *const Inkling2Model, enc: *gpu.Encoder, logits_ref: BufferRef, out_tok_ref: BufferRef, vocab: u32, n_rows: u32) void {
    enc.setPipeline(self.p.argmax_stage0);
    enc.setRef(logits_ref, 0);
    enc.setBuffer(self.argmax_vals_buf, 0, 1);
    enc.setBuffer(self.argmax_idxs_buf, 0, 2);
    enc.setU32Pair(vocab, n_rows, 3);
    enc.dispatchGroups(kink2.ARGMAX_STAGE0_GROUPS, n_rows, 1);
    enc.barrier();

    enc.setPipeline(self.p.argmax_stage1);
    enc.setBuffer(self.argmax_vals_buf, 0, 0);
    enc.setBuffer(self.argmax_idxs_buf, 0, 1);
    enc.setRef(out_tok_ref, 2);
    enc.setU32Pair(kink2.ARGMAX_STAGE0_GROUPS, n_rows, 3);
    enc.dispatchGroups(1, n_rows, 1);
}
