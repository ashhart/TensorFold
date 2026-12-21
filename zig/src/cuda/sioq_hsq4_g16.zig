//! CUDA launcher for SiOQ v0.9.8 HSQ4_GAUSS_G16 blk128/rot, uniform HI6, FWHT-128 quant, and output cast.
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const OutDtype = @import("sioq_hi6_lut64_ops.zig").OutDtype;

pub const Kernels = struct {
    dec_mod: Module,
    pre_mod: Module,
    quant_mod: Module,
    hi6_dec_mod: ?Module = null,
    hi6_pre_mod: ?Module = null,
    quant_i8: Function,
    cast_out: Function,
    hsq4_m1_blk128: Function,
    hsq4_m4_blk128: Function,
    hsq4_m8_blk128: Function,
    hsq4_m1_rot: Function,
    hsq4_m4_rot: Function,
    hsq4_m8_rot: Function,
    hsq4_prefill_blk128: Function,
    hsq4_prefill_rot: Function,
    hi6_unif_m1: ?Function = null,
    hi6_unif_m4: ?Function = null,
    hi6_unif_m8: ?Function = null,
    hi6_unif_prefill: ?Function = null,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available or kernels.sioq_hsq4_decode.len == 0) return error.BuiltWithoutKernels;
        var dec_mod = try Module.load(d, kernels.sioq_hsq4_decode);
        errdefer dec_mod.unload();
        var pre_mod = try Module.load(d, kernels.sioq_hsq4_prefill);
        errdefer pre_mod.unload();
        var quant_mod = try Module.load(d, kernels.sioq_hsq4_quant);
        errdefer quant_mod.unload();
        const has_hi6 = (try d.currentCapability()) >= 80;
        // HI6 decode/prefill require sm_80+; keep them optional so HSQ4 loads on sm_70.
        var hi6_dec_mod: ?Module = if (has_hi6 and kernels.sioq_hi6_decode.len > 0) try Module.load(d, kernels.sioq_hi6_decode) else null;
        errdefer if (hi6_dec_mod) |*m| m.unload();
        var hi6_pre_mod: ?Module = if (has_hi6 and kernels.sioq_hi6_prefill.len > 0) try Module.load(d, kernels.sioq_hi6_prefill) else null;
        errdefer if (hi6_pre_mod) |*m| m.unload();
        return .{
            .dec_mod = dec_mod,
            .pre_mod = pre_mod,
            .quant_mod = quant_mod,
            .hi6_dec_mod = hi6_dec_mod,
            .hi6_pre_mod = hi6_pre_mod,
            .quant_i8 = try quant_mod.function("tf_sioq_bf16_fwht_quant_i8"),
            .cast_out = try quant_mod.function("tf_sioq_f32_to_out"),
            .hsq4_m1_blk128 = try dec_mod.function("tf_sioq_hsq4_g16_decode_m1_blk128"),
            .hsq4_m4_blk128 = try dec_mod.function("tf_sioq_hsq4_g16_decode_m4_blk128"),
            .hsq4_m8_blk128 = try dec_mod.function("tf_sioq_hsq4_g16_decode_m8_blk128"),
            .hsq4_m1_rot = try dec_mod.function("tf_sioq_hsq4_g16_decode_m1_rot"),
            .hsq4_m4_rot = try dec_mod.function("tf_sioq_hsq4_g16_decode_m4_rot"),
            .hsq4_m8_rot = try dec_mod.function("tf_sioq_hsq4_g16_decode_m8_rot"),
            .hsq4_prefill_blk128 = try pre_mod.function("tf_sioq_hsq4_g16_prefill_blk128"),
            .hsq4_prefill_rot = try pre_mod.function("tf_sioq_hsq4_g16_prefill_rot"),
            .hi6_unif_m1 = if (hi6_dec_mod) |m| try m.function("tf_sioq_hi6_unif_decode_m1") else null,
            .hi6_unif_m4 = if (hi6_dec_mod) |m| try m.function("tf_sioq_hi6_unif_decode_m4") else null,
            .hi6_unif_m8 = if (hi6_dec_mod) |m| try m.function("tf_sioq_hi6_unif_decode_m8") else null,
            .hi6_unif_prefill = if (hi6_pre_mod) |m| try m.function("tf_sioq_hi6_unif_prefill") else null,
        };
    }

    pub fn unload(self: *Kernels) void {
        if (self.hi6_pre_mod) |*m| m.unload();
        if (self.hi6_dec_mod) |*m| m.unload();
        self.quant_mod.unload();
        self.pre_mod.unload();
        self.dec_mod.unload();
        self.* = undefined;
    }

    pub fn quantize(
        self: Kernels,
        s: Stream,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales: u64,
        m: u32,
        k: u32,
        x_stride: u32,
        use_rot: bool,
        blk128: bool,
        is_fp16: bool,
    ) !void {
        if (m == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        const flags: u32 = (@as(u32, @intFromBool(use_rot)) << 0) |
            (@as(u32, @intFromBool(blk128)) << 1) |
            (@as(u32, @intFromBool(is_fp16)) << 2);
        var args: launch_.Args = .{};
        args.add(x_in);
        args.add(rot_signs);
        args.add(act_i8);
        args.add(act_scales);
        args.add(m);
        args.add(k);
        args.add(x_stride);
        args.add(flags);
        return launch_.launch(self.quant_i8, .{ .grid = .{ .x = m, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn castOut(self: Kernels, s: Stream, src_f32: u64, dst: u64, m: u32, n: u32, y_stride: u32, out_dtype: OutDtype) !void {
        if (m == 0 or n == 0 or m > 65535) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(src_f32);
        args.add(dst);
        args.add(m);
        args.add(n);
        args.add(y_stride);
        args.add(@backingInt(out_dtype));
        return launch_.launch(self.cast_out, .{
            .grid = .{ .x = (n + 255) / 256, .y = m, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hsq4G16Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales: u64,
        hsq_codes: u64,
        hsq_scales: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
        blk128: bool,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hsq_codes);
        args.add(hsq_scales);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (blk128)
                (if (m == 1) self.hsq4_m1_blk128 else if (m <= 4) self.hsq4_m4_blk128 else self.hsq4_m8_blk128)
            else
                (if (m == 1) self.hsq4_m1_rot else if (m <= 4) self.hsq4_m4_rot else self.hsq4_m8_rot);
            return launch_.launch(f, .{ .grid = .{ .x = (n + 7) / 8, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
        const f = if (blk128) self.hsq4_prefill_blk128 else self.hsq4_prefill_rot;
        return launch_.launch(f, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hi6UnifGemm(self: Kernels, s: Stream, act_i8: u64, act_scales_blk128: u64, hi6_codes: u64, hi_scales_f16: u64, out_c: u64, m: u32, n: u32, k: u32) !void {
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
            const f = (if (m == 1) self.hi6_unif_m1 else if (m <= 4) self.hi6_unif_m4 else self.hi6_unif_m8) orelse return error.BuiltWithoutKernels;
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{ .grid = .{ .x = gx, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
        const f = self.hi6_unif_prefill orelse return error.BuiltWithoutKernels;
        return launch_.launch(f, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }
};
