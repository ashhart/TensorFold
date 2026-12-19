//! model: qk, affine, BF16, TFQ3 (FWHT X, rotated, direct) and TFQ5 linear dispatch in their own module.
const std = @import("std");
const owner_mod = @import("model.zig");
const AffineMatrix = owner_mod.AffineMatrix;
const AffineParams = owner_mod.AffineParams;
const Bf16Matrix = owner_mod.Bf16Matrix;
const BufferRef = owner_mod.BufferRef;
const LinearWeight = owner_mod.LinearWeight;
const Model = owner_mod.Model;
const Tfq3Dims = owner_mod.Tfq3Dims;
const Tfq3Matrix = owner_mod.Tfq3Matrix;
const Tfq5Matrix = owner_mod.Tfq5Matrix;
const Tfq5Params = owner_mod.Tfq5Params;
const mtl = owner_mod.mtl;
const dispatchQkOpt = owner_mod.Model.dispatchQkOpt;
const prefill = owner_mod.Model.prefill;

fn turboGemvEnabled() bool {
    const State = struct {
        var init_done: bool = false;
        var enabled: bool = false;
    };
    if (!State.init_done) {
        if (std.c.getenv("MLX_TF_TURBO_GEMV")) |v| {
            const sl = std.mem.span(v);
            State.enabled = sl.len > 0 and !std.mem.eql(u8, sl, "0") and !std.mem.eql(u8, sl, "false");
        }
        State.init_done = true;
    }
    return State.enabled;
}

pub const Methods = struct {
    pub fn dispatchQk(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32) void {
        self.dispatchQkOpt(enc, x, w, sums, y, rows, parts, false);
    }

    pub fn dispatchAffine(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: AffineMatrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        const params = AffineParams{
            .rows = rows,
            .N = m.n,
            .K = m.k,
            .ldx = ldx,
            .ldo = ldo,
            .bits = m.bits,
            .gs = m.gs,
            .sb_dtype = @backingInt(m.sb_dtype),
            .add_res = if (add_residual) 1 else 0,
        };
        // Opt-in Metal 4 TGSM-xsum Q4G64 / Q6G64 GEMV (default off to preserve bit-exact affine order).
        if (turboGemvEnabled() and rows <= 4 and m.gs == 64 and m.k % 64 == 0 and (m.bits == 4 or m.bits == 6)) {
            const pso = if (m.bits == 4)
                (if (rows == 1) self.p.qmv_turbo_u4_g64_r1 else if (rows == 2) self.p.qmv_turbo_u4_g64_r2 else self.p.qmv_turbo_u4_g64_r4)
            else
                (if (rows == 1) self.p.qmv_turbo_u6_g64_r1 else if (rows == 2) self.p.qmv_turbo_u6_g64_r2 else self.p.qmv_turbo_u6_g64_r4);
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(m.biases, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (rows == 1) {
            const valid_gs = (m.gs == 32 or m.gs == 64 or m.gs == 128);
            if (valid_gs and m.k % 64 == 0 and (m.bits == 6 or m.bits == 8)) {
                enc.setPipeline(if (m.bits == 6) self.p.qmv_1_u6 else self.p.qmv_1_u8);
                enc.setRef(x, 0);
                enc.setRef(m.codes, 1);
                enc.setRef(m.scales, 2);
                enc.setRef(m.biases, 3);
                enc.setRef(y, 4);
                enc.setValue(params, 5);
                enc.dispatchGroups(.{ .width = (m.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.p.qmv_affine_any);
                enc.setRef(x, 0);
                enc.setRef(m.codes, 1);
                enc.setRef(m.scales, 2);
                enc.setRef(m.biases, 3);
                enc.setRef(y, 4);
                enc.setValue(params, 5);
                enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        } else if (self.p.has_tensor_ops and m.k % 64 == 0 and m.n % 32 == 0 and m.bits == 8 and (m.gs == 64 or m.gs == 128) and self.p.qmm_nax_u8_16 != null and self.p.qmm_nax_u8_32 != null) {
            const use32 = rows > 16;
            enc.setPipeline(if (use32) self.p.qmm_nax_u8_32.? else self.p.qmm_nax_u8_16.?);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(m.biases, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            const tile_rows: u32 = if (use32) 32 else 16;
            enc.dispatchGroups(.{ .width = (rows + tile_rows - 1) / tile_rows, .height = m.n / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (self.p.has_tensor_ops and m.k % 64 == 0 and m.n % 32 == 0 and m.bits == 6 and m.gs == 64 and self.p.qmm_nax_u6_16 != null) {
            enc.setPipeline(self.p.qmm_nax_u6_16.?);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(m.biases, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = m.n / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(self.p.qmm_affine_any);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(m.biases, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    pub fn dispatchBf16(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Bf16Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        if (rows <= 16) if (m.lbf11) |lb| if (self.p.lbf11) |*lp| {
            lp.encode(enc, x, lb, y, rows, ldx, ldo, add_residual);
            return;
        };
        const params = AffineParams{
            .rows = rows,
            .N = m.n,
            .K = m.k,
            .ldx = ldx,
            .ldo = ldo,
            .bits = 0,
            .gs = 0,
            .sb_dtype = 0,
            .add_res = if (add_residual) 1 else 0,
        };
        if (rows == 1) {
            enc.setPipeline(self.p.bf16_linear_mv1);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (self.c.arch != .ergo and self.p.has_tensor_ops and m.k % 64 == 0 and m.n % 32 == 0 and self.p.bf16_linear_nax_16 != null and self.p.bf16_linear_nax_32 != null) {
            const use32 = rows > 16;
            enc.setPipeline(if (use32) self.p.bf16_linear_nax_32.? else self.p.bf16_linear_nax_16.?);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            const tile_rows: u32 = if (use32) 32 else 16;
            enc.dispatchGroups(.{ .width = (rows + tile_rows - 1) / tile_rows, .height = m.n / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            // Ergo sums each row in the one-row kernel's order (verify equals step); other families keep main's kernel.
            enc.setPipeline(if (self.c.arch == .ergo) self.p.bf16_linear_mm_fma else self.p.bf16_linear_mm);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    pub fn dispatchTfq3FwhtX(self: *const Model, enc: *mtl.Encoder, x: BufferRef, k: u32, ldx: u32, rows: u32) void {
        const tp = self.p.tfq3.?;
        const xrot = self.tfq3_xrot_buf.?;
        const dims = Tfq3Dims{
            .rows = rows,
            .n = 0,
            .k = k,
            .ldx = ldx,
            .ldo = 0,
            .sr_split = 0,
            .ksplit = 1,
            .add_res = 0,
        };
        enc.setPipeline(tp.fwht_x);
        enc.setRef(x, 0);
        enc.setBuffer(xrot, 0, 1);
        enc.setValue(dims, 2);
        enc.dispatchGroups(.{ .width = k / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
    }

    pub fn dispatchTfq3Rotated(self: *const Model, enc: *mtl.Encoder, m: Tfq3Matrix, y: BufferRef, ldo: u32, rows: u32, add_residual: bool) bool {
        const tp = self.p.tfq3.?;
        const xrot = self.tfq3_xrot_buf.?;
        const bi: usize = m.bits - 3;
        const add_r: u32 = if (add_residual) 1 else 0;

        if (rows <= 4) {
            const n_bc = m.k / 128;
            const yr_need: usize = 8 * @as(usize, rows) * @as(usize, m.n);
            const use_2dsk8 = (n_bc >= 8 and m.n <= 8192 and m.k >= 2048 and yr_need <= self.tfq3_yr_elems);
            if (use_2dsk8) {
                const yr = self.tfq3_yr_buf.?;
                const dims = Tfq3Dims{
                    .rows = rows,
                    .n = m.n,
                    .k = m.k,
                    .ldx = m.k,
                    .ldo = ldo,
                    .sr_split = m.sr_split,
                    .ksplit = 8,
                    .add_res = add_r,
                };
                const pso = if (rows == 1) tp.dec_2dsk8_1[bi] else if (rows == 2) tp.dec_2dsk8_2[bi] else tp.dec_2dsk8_4[bi];
                enc.setPipeline(pso);
                enc.setRef(m.words, 0);
                enc.setRef(m.scales, 1);
                enc.setRef(m.tables, 2);
                enc.setBuffer(xrot, 0, 3);
                enc.setBuffer(yr, 0, 4);
                enc.setValue(dims, 5);
                enc.dispatchGroups(.{ .width = m.n / 32, .height = 8, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(tp.fwht_y);
                enc.setBuffer(yr, 0, 0);
                enc.setRef(y, 1);
                enc.setValue(dims, 2);
                enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                return true;
            } else {
                const dims = Tfq3Dims{
                    .rows = rows,
                    .n = m.n,
                    .k = m.k,
                    .ldx = m.k,
                    .ldo = ldo,
                    .sr_split = m.sr_split,
                    .ksplit = 1,
                    .add_res = add_r,
                };
                const pso = if (rows == 1) tp.dec_fused1[bi] else if (rows == 2) tp.dec_fused2[bi] else tp.dec_fused4[bi];
                enc.setPipeline(pso);
                enc.setRef(m.words, 0);
                enc.setRef(m.scales, 1);
                enc.setRef(m.tables, 2);
                enc.setBuffer(xrot, 0, 3);
                enc.setRef(y, 4);
                enc.setValue(dims, 5);
                enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                return false;
            }
        } else {
            const dims = Tfq3Dims{
                .rows = rows,
                .n = m.n,
                .k = m.k,
                .ldx = m.k,
                .ldo = ldo,
                .sr_split = m.sr_split,
                .ksplit = 1,
                .add_res = add_r,
            };
            enc.setPipeline(tp.prefill[bi]);
            enc.setRef(m.words, 0);
            enc.setRef(m.scales, 1);
            enc.setRef(m.tables, 2);
            enc.setBuffer(xrot, 0, 3);
            enc.setRef(y, 4);
            enc.setValue(dims, 5);
            enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = m.n / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return false;
        }
    }

    pub fn dispatchTfq3(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Tfq3Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        self.dispatchTfq3FwhtX(enc, x, m.k, ldx, rows);
        _ = self.dispatchTfq3Rotated(enc, m, y, ldo, rows, add_residual);
    }

    pub fn dispatchTfq5(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Tfq5Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        const tp = self.p.tfq5.?;
        const dummy = self.w.tfq5_store.?.dummyRef();
        const params = Tfq5Params{
            .rows = rows,
            .n = m.n,
            .k = m.k,
            .orig_n = m.orig_n,
            .orig_k = m.orig_k,
            .ldx = ldx,
            .ldo = ldo,
            .rate_x2 = m.rate_x2,
            .has_su = if (m.hasSu()) 1 else 0,
            .has_sv = if (m.hasSv()) 1 else 0,
            .is_mixed = if (m.isMixed()) 1 else 0,
            .add_res = if (add_residual) 1 else 0,
            .ksplit = 1,
            .row_off = 0,
            .k_off = 0,
        };
        // Ergo's verify rows (up to 9) take the one-row GEMV so they equal its step; other families keep main's split.
        const use_gemv = rows == 1 or (self.c.arch == .ergo and rows <= 9);
        if (use_gemv) {
            enc.setPipeline(tp.gemv_bf16);
        } else {
            enc.setPipeline(tp.gemm_bf16);
        }
        enc.setRef(m.words, 0);
        enc.setRef(m.scales, 1);
        enc.setRef(m.su orelse dummy, 2);
        enc.setRef(m.sv orelse dummy, 3);
        enc.setRef(m.lut_fp16, 4);
        enc.setRef(m.rb_rates orelse dummy, 5);
        enc.setRef(m.rb_woffs orelse dummy, 6);
        enc.setRef(x, 7);
        enc.setRef(y, 8);
        enc.setValue(params, 9);
        if (use_gemv) {
            enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = m.n / 128, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    }
};
