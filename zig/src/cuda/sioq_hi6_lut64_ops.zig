//! Portable sm_70+ CUDA launcher for legacy HSQ4_GAUSS_G16, cast, scale broadcast, and routed MoE.
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const OutDtype = enum(u32) {
    bf16 = 0,
    fp16 = 1,
    f32 = 2,
};

pub const Hsq4Kernels = struct {
    legacy_mod: Module,
    quant_mod: Module,
    moe_mod: Module,
    dec_m1: Function,
    dec_m4: Function,
    dec_m8: Function,
    prefill: Function,
    quant_bf16: Function,
    quant_f32: Function,
    cast_out: Function,
    bcast_row_scales: Function,
    moe_gate_up_swiglu: Function,
    moe_down: Function,

    pub fn load(d: *const Driver) !Hsq4Kernels {
        if (!kernels.available or kernels.sioq_hsq4_legacy.len == 0) return error.BuiltWithoutKernels;
        var legacy_mod = try Module.load(d, kernels.sioq_hsq4_legacy);
        errdefer legacy_mod.unload();
        var quant_mod = try Module.load(d, kernels.sioq_hsq4_quant);
        errdefer quant_mod.unload();
        var moe_mod = try Module.load(d, kernels.sioq_hsq4_moe);
        errdefer moe_mod.unload();
        return .{
            .legacy_mod = legacy_mod,
            .quant_mod = quant_mod,
            .moe_mod = moe_mod,
            .dec_m1 = try legacy_mod.function("tf_sioq_hsq4_g16_decode_m1"),
            .dec_m4 = try legacy_mod.function("tf_sioq_hsq4_g16_decode_m4"),
            .dec_m8 = try legacy_mod.function("tf_sioq_hsq4_g16_decode_m8"),
            .prefill = try legacy_mod.function("tf_sioq_hsq4_g16_prefill"),
            .quant_bf16 = try quant_mod.function("tf_sioq_bf16_fwht_quant_i8"),
            .quant_f32 = try quant_mod.function("tf_sioq_f32_fwht_quant_i8"),
            .cast_out = try quant_mod.function("tf_sioq_f32_to_out"),
            .bcast_row_scales = try quant_mod.function("tf_sioq_bcast_row_scales"),
            .moe_gate_up_swiglu = try moe_mod.function("tf_sioq_hsq4_moe_gate_up_swiglu"),
            .moe_down = try moe_mod.function("tf_sioq_hsq4_moe_down"),
        };
    }

    pub fn unload(self: *Hsq4Kernels) void {
        self.moe_mod.unload();
        self.quant_mod.unload();
        self.legacy_mod.unload();
        self.* = undefined;
    }

    pub fn quantize(
        self: Hsq4Kernels,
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
        is_f32: bool,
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
        const f = if (is_f32) self.quant_f32 else self.quant_bf16;
        return launch_.launch(f, .{ .grid = .{ .x = m, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn bcastRowScales(self: Hsq4Kernels, s: Stream, row_scales: u64, blk_scales: u64, m: u32, nb: u32) !void {
        if (m == 0 or nb == 0) return error.InvalidShape;
        const total: u32 = m * nb;
        var args: launch_.Args = .{};
        args.add(row_scales);
        args.add(blk_scales);
        args.add(m);
        args.add(nb);
        return launch_.launch(self.bcast_row_scales, .{
            .grid = .{ .x = (total + 255) / 256, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn castOut(self: Hsq4Kernels, s: Stream, src_f32: u64, dst: u64, m: u32, n: u32, y_stride: u32, out_dtype: OutDtype) !void {
        if (m == 0 or n == 0) return error.InvalidShape;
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

    pub fn gemm(self: Hsq4Kernels, s: Stream, act_i8: u64, act_scale: u64, hsq_codes: u64, hsq_scales: u64, out_c: u64, m: u32, n: u32, k: u32) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scale);
        args.add(hsq_codes);
        args.add(hsq_scales);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.dec_m1 else if (m <= 4) self.dec_m4 else self.dec_m8;
            return launch_.launch(f, .{ .grid = .{ .x = (n + 3) / 4, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
        }
        return launch_.launch(self.prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 63) / 64, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn moeGateUpSwiglu(self: Hsq4Kernels, s: Stream, act_i8: u64, act_scales: u64, hsq_codes: u64, super_f16: u64, sub_u4: u64, picks: u64, out_bf16: u64, m: u32, top_k: u32, inter: u32, k: u32) !void {
        if (m == 0 or top_k == 0 or inter == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hsq_codes);
        args.add(super_f16);
        args.add(sub_u4);
        args.add(picks);
        args.add(out_bf16);
        args.add(m);
        args.add(top_k);
        args.add(inter);
        args.add(k);
        return launch_.launch(self.moe_gate_up_swiglu, .{
            .grid = .{ .x = (inter + 3) / 4, .y = m * top_k, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn moeDown(self: Hsq4Kernels, s: Stream, act_i8: u64, act_scales: u64, hsq_codes: u64, super_f16: u64, sub_u4: u64, picks: u64, out_bf16: u64, pairs: u32, h: u32, k: u32) !void {
        if (pairs == 0 or h == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hsq_codes);
        args.add(super_f16);
        args.add(sub_u4);
        args.add(picks);
        args.add(out_bf16);
        args.add(pairs);
        args.add(h);
        args.add(k);
        return launch_.launch(self.moe_down, .{
            .grid = .{ .x = (h + 3) / 4, .y = pairs, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }
};
