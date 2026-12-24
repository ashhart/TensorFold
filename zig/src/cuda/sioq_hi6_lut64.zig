//! CUDA launcher for SiOQ v0.9.8 HI6 + 64B int8 LUT, uniform HI6, FWHT-128 quant, and ReSET nvfp4r decode.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const Kernels = struct {
    dec_mod: Module,
    pre_mod: Module,
    quant_mod: Module,
    reset_mod: Module,
    hi6_m1: Function,
    hi6_m4: Function,
    hi6_m8: Function,
    hi6_prefill: Function,
    unif_m1: Function,
    unif_m4: Function,
    unif_m8: Function,
    unif_prefill: Function,
    hi6_q4_m1: Function,
    hi6_q4_m4: Function,
    hi6_q4_m8: Function,
    hi6_q4_prefill: Function,
    unif_q4_m1: Function,
    unif_q4_m4: Function,
    unif_q4_m8: Function,
    unif_q4_prefill: Function,
    quant_blk128: Function,
    quant_row: Function,
    quant_wide_blk128: Function,
    quant_wide_row: Function,
    rmsnorm_quant_blk128: Function,
    bf16_tc_prefill: Function,
    reset_m1: Function,
    reset_m2: Function,
    reset_m4: Function,
    reset_m8: Function,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var dec_mod = try Module.load(d, kernels.sioq_hi6_decode);
        errdefer dec_mod.unload();
        var pre_mod = try Module.load(d, kernels.sioq_hi6_prefill);
        errdefer pre_mod.unload();
        var quant_mod = try Module.load(d, kernels.sioq_hi6_quant);
        errdefer quant_mod.unload();
        var reset_mod = try Module.load(d, kernels.sioq_hi6_reset);
        errdefer reset_mod.unload();
        return .{
            .dec_mod = dec_mod,
            .pre_mod = pre_mod,
            .quant_mod = quant_mod,
            .reset_mod = reset_mod,
            .hi6_m1 = try dec_mod.function("tf_sioq_hi6_lut64_decode_m1"),
            .hi6_m4 = try dec_mod.function("tf_sioq_hi6_lut64_decode_m4"),
            .hi6_m8 = try dec_mod.function("tf_sioq_hi6_lut64_decode_m8"),
            .hi6_prefill = try pre_mod.function("tf_sioq_hi6_lut64_prefill"),
            .unif_m1 = try dec_mod.function("tf_sioq_hi6_unif_decode_m1"),
            .unif_m4 = try dec_mod.function("tf_sioq_hi6_unif_decode_m4"),
            .unif_m8 = try dec_mod.function("tf_sioq_hi6_unif_decode_m8"),
            .unif_prefill = try pre_mod.function("tf_sioq_hi6_unif_prefill"),
            .hi6_q4_m1 = try dec_mod.function("tf_sioq_hi6_lut64_q4_decode_m1"),
            .hi6_q4_m4 = try dec_mod.function("tf_sioq_hi6_lut64_q4_decode_m4"),
            .hi6_q4_m8 = try dec_mod.function("tf_sioq_hi6_lut64_q4_decode_m8"),
            .hi6_q4_prefill = try pre_mod.function("tf_sioq_hi6_lut64_q4_prefill"),
            .unif_q4_m1 = try dec_mod.function("tf_sioq_hi6_unif_q4_decode_m1"),
            .unif_q4_m4 = try dec_mod.function("tf_sioq_hi6_unif_q4_decode_m4"),
            .unif_q4_m8 = try dec_mod.function("tf_sioq_hi6_unif_q4_decode_m8"),
            .unif_q4_prefill = try pre_mod.function("tf_sioq_hi6_unif_q4_prefill"),
            .quant_blk128 = try quant_mod.function("tf_sioq_fwht128_quant_i8_blk128"),
            .quant_row = try quant_mod.function("tf_sioq_fwht128_quant_i8_row"),
            .quant_wide_blk128 = try quant_mod.function("tf_sioq_fwht_wide_quant_i8_blk128"),
            .quant_wide_row = try quant_mod.function("tf_sioq_fwht_wide_quant_i8_row"),
            .rmsnorm_quant_blk128 = try quant_mod.function("tf_sioq_rmsnorm_fwht128_quant_i8_blk128"),
            .bf16_tc_prefill = try pre_mod.function("tf_sioq_bf16_tc_prefill"),
            .reset_m1 = try reset_mod.function("tf_sioq_reset_nvfp4r_decode_m1"),
            .reset_m2 = try reset_mod.function("tf_sioq_reset_nvfp4r_decode_m2"),
            .reset_m4 = try reset_mod.function("tf_sioq_reset_nvfp4r_decode_m4"),
            .reset_m8 = try reset_mod.function("tf_sioq_reset_nvfp4r_decode_m8"),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.reset_mod.unload();
        self.quant_mod.unload();
        self.pre_mod.unload();
        self.dec_mod.unload();
        self.* = undefined;
    }

    /// Launch Class A I8_BLK128 HI6 + 64B int8 LUT GEMM.
    pub fn hi6Lut64Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        hi6_codes: u64,
        hi_scales_packed: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales_blk128);
        args.add(hi6_codes);
        args.add(hi_scales_packed);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.hi6_m1 else if (m <= 4) self.hi6_m4 else self.hi6_m8;
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
        return launch_.launch(self.hi6_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch Class A I8_BLK128 uniform HI6 GEMM.
    pub fn hi6UnifGemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        hi6_codes: u64,
        hi_scales_f16: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales_blk128);
        args.add(hi6_codes);
        args.add(hi_scales_f16);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.unif_m1 else if (m <= 4) self.unif_m4 else self.unif_m8;
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
        return launch_.launch(self.unif_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch flagged HI6 GEMM (lut64 or uniform, per-row act scale, optional BF16 output).
    pub fn hi6GemmQ4(
        self: Kernels,
        s: Stream,
        use_lut64: bool,
        per_row_act: bool,
        bf16_out: bool,
        act_i8: u64,
        act_scales: u64,
        hi6_codes: u64,
        hi_scales_packed: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        const flags: u32 = (if (per_row_act) @as(u32, 1) else 0) | (if (bf16_out) @as(u32, 2) else 0);
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hi6_codes);
        args.add(hi_scales_packed);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        args.add(flags);
        if (m <= 8) {
            const f = if (use_lut64)
                (if (m == 1) self.hi6_q4_m1 else if (m <= 4) self.hi6_q4_m4 else self.hi6_q4_m8)
            else
                (if (m == 1) self.unif_q4_m1 else if (m <= 4) self.unif_q4_m4 else self.unif_q4_m8);
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
        return launch_.launch(if (use_lut64) self.hi6_q4_prefill else self.unif_q4_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch BF16 tensor core prefill GEMM.
    pub fn bf16TcPrefill(self: Kernels, s: Stream, a_bf16: u64, b_bf16: u64, c_bf16: u64, m: u32, n: u32, k: u32) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 31) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(a_bf16);
        args.add(b_bf16);
        args.add(c_bf16);
        args.add(m);
        args.add(n);
        args.add(k);
        return launch_.launch(self.bf16_tc_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch signed FWHT-128 + symmetric INT8 quantization.
    pub fn quantFwht128I8(
        self: Kernels,
        s: Stream,
        per_row_act: bool,
        x_is_f32: bool,
        use_fwht: bool,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales: u64,
        m: u32,
        k: u32,
    ) !void {
        if (m == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        const flags: u32 = (if (rot_signs != 0) @as(u32, 1) else 0) |
            (if (x_is_f32) @as(u32, 2) else 0) |
            (if (use_fwht) @as(u32, 4) else 0);
        var args: launch_.Args = .{};
        args.add(x_in);
        args.add(rot_signs);
        args.add(act_i8);
        args.add(act_scales);
        args.add(m);
        args.add(k);
        args.add(flags);
        return launch_.launch(if (per_row_act) self.quant_row else self.quant_blk128, .{
            .grid = .{ .x = m, .y = 1, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch generalized signed FWHT-{128..4096} + symmetric INT8 quantization with stride and padding.
    pub fn quantFwhtWideI8(
        self: Kernels,
        s: Stream,
        per_row_act: bool,
        x_is_f32: bool,
        use_fwht: bool,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales: u64,
        m: u32,
        ldx: u32,
        out_k: u32,
        rot_width: u32,
        blk_lo: u32,
        valid_lo: u32,
        valid_hi: u32,
    ) !void {
        const eff_rw: u32 = if (rot_width > 128) rot_width else 128;
        if (m == 0 or out_k == 0 or eff_rw > 4096 or (eff_rw & (eff_rw - 1)) != 0 or (out_k % eff_rw) != 0) {
            return error.InvalidShape;
        }
        const flags: u32 = (if (rot_signs != 0) @as(u32, 1) else 0) |
            (if (x_is_f32) @as(u32, 2) else 0) |
            (if (use_fwht) @as(u32, 4) else 0);
        var args: launch_.Args = .{};
        args.add(x_in);
        args.add(rot_signs);
        args.add(act_i8);
        args.add(act_scales);
        args.add(m);
        args.add(ldx);
        args.add(out_k);
        args.add(eff_rw);
        args.add(blk_lo);
        args.add(valid_lo);
        args.add(valid_hi);
        args.add(flags);
        const f = if (per_row_act) self.quant_wide_row else self.quant_wide_blk128;
        const gx: u32 = if (per_row_act) m else out_k / eff_rw;
        const gy: u32 = if (per_row_act) 1 else m;
        return launch_.launch(f, .{ .grid = .{ .x = gx, .y = gy, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
    }

    /// Launch canonical ReSET small-M nvfp4r decode in slices of at most 8 rows.
    pub fn resetNvfp4rDecode(self: Kernels, s: Stream, x_f32: u64, w_e2m1: u64, w_e4m3: u64, global_scale: f32, out_y: u64, m: u32, n: u32, k: u32) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 15) != 0) return error.InvalidShape;
        const gx: u32 = (n + 3) / 4;
        var m0: u32 = 0;
        while (m0 < m) : (m0 += 8) {
            const mc: u32 = @min(8, m - m0);
            const f = if (mc == 1) self.reset_m1 else if (mc <= 2) self.reset_m2 else if (mc <= 4) self.reset_m4 else self.reset_m8;
            var args: launch_.Args = .{};
            args.add(x_f32 + @as(u64, m0) * @as(u64, k) * 4);
            args.add(w_e2m1);
            args.add(w_e4m3);
            args.add(global_scale);
            args.add(out_y + @as(u64, m0) * @as(u64, n) * 4);
            args.add(mc);
            args.add(n);
            args.add(k);
            try launch_.launch(f, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
    }
};
