//! HIP launcher for SiOQ v0.9.8 `HI6_LUT64` (commit `0735894066` double-buffered LDS 36.5 TOPS prefill, `ds_bpermute`
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Function = module.Function;
const Stream = stream_.Stream;

pub const Kernels = struct {
    hi6_lut64_m1: Function,
    hi6_lut64_m4: Function,
    hi6_lut64_m8: Function,
    hi6_lut64_prefill: Function,
    hi6_unif_m1: Function,
    hi6_unif_m4: Function,
    hi6_unif_m8: Function,
    hi6_unif_prefill: Function,
    hsq4_m1: Function,
    hsq4_m4: Function,
    hsq4_m8: Function,
    hsq4_prefill: Function,
    hsq4_blk128_m1: Function,
    hsq4_blk128_m4: Function,
    hsq4_blk128_m8: Function,
    hsq4_blk128_prefill: Function,
    hsq4_moe_gu_silu: Function,
    hsq4_moe_down: Function,
    hsq4_moe_gu_silu_wmma: Function,
    hsq4_moe_down_wmma: Function,
    fwht128_blk128: Function,
    fwht128_row: Function,
    f32_to_bf16: Function,
    concat_cols_bf16: Function,

    pub fn load(mod: module.Module) !Kernels {
        return .{
            .hi6_lut64_m1 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m1"),
            .hi6_lut64_m4 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m4"),
            .hi6_lut64_m8 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m8"),
            .hi6_lut64_prefill = try mod.function("tf_hip_sioq_hi6_lut64_prefill"),
            .hi6_unif_m1 = try mod.function("tf_hip_sioq_hi6_unif_decode_m1"),
            .hi6_unif_m4 = try mod.function("tf_hip_sioq_hi6_unif_decode_m4"),
            .hi6_unif_m8 = try mod.function("tf_hip_sioq_hi6_unif_decode_m8"),
            .hi6_unif_prefill = try mod.function("tf_hip_sioq_hi6_unif_prefill"),
            .hsq4_m1 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m1"),
            .hsq4_m4 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m4"),
            .hsq4_m8 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m8"),
            .hsq4_prefill = try mod.function("tf_hip_sioq_hsq4_g16_prefill"),
            .hsq4_blk128_m1 = try mod.function("tf_hip_sioq_hsq4_g16_decode_blk128_m1"),
            .hsq4_blk128_m4 = try mod.function("tf_hip_sioq_hsq4_g16_decode_blk128_m4"),
            .hsq4_blk128_m8 = try mod.function("tf_hip_sioq_hsq4_g16_decode_blk128_m8"),
            .hsq4_blk128_prefill = try mod.function("tf_hip_sioq_hsq4_g16_prefill_blk128"),
            .hsq4_moe_gu_silu = try mod.function("tf_hip_sioq_hsq4_g16_moe_gu_silu"),
            .hsq4_moe_down = try mod.function("tf_hip_sioq_hsq4_g16_moe_down"),
            .hsq4_moe_gu_silu_wmma = try mod.function("tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma"),
            .hsq4_moe_down_wmma = try mod.function("tf_hip_sioq_hsq4_g16_moe_down_wmma"),
            .fwht128_blk128 = try mod.function("tf_hip_sioq_fwht128_quant_i8_blk128"),
            .fwht128_row = try mod.function("tf_hip_sioq_fwht128_quant_i8_row"),
            .f32_to_bf16 = try mod.function("tf_hip_sioq_f32_to_bf16"),
            .concat_cols_bf16 = try mod.function("tf_hip_sioq_concat_cols_bf16"),
        };
    }

    pub fn groupIndex() usize {
        return @backingInt(kernels.Group.sioq_v098);
    }

    pub fn fwht128QuantBlk128(
        self: Kernels,
        s: Stream,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales_blk128: u64,
        m: u32,
        k: u32,
        in_kind: u32,
    ) !void {
        if (m == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(x_in);
        try args.add(rot_signs);
        try args.add(act_i8);
        try args.add(act_scales_blk128);
        try args.add(m);
        try args.add(k);
        try args.add(in_kind);
        return launch_.launch(self.fwht128_blk128, .{
            .grid = .{ .x = m, .y = 1, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn fwht128QuantRow(
        self: Kernels,
        s: Stream,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scale_row: u64,
        m: u32,
        k: u32,
        in_kind: u32,
    ) !void {
        if (m == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(x_in);
        try args.add(rot_signs);
        try args.add(act_i8);
        try args.add(act_scale_row);
        try args.add(m);
        try args.add(k);
        try args.add(in_kind);
        return launch_.launch(self.fwht128_row, .{
            .grid = .{ .x = m, .y = 1, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hi6Lut64Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        codes: u64,
        hi_scales_packed: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(act_i8);
        try args.add(act_scales_blk128);
        try args.add(codes);
        try args.add(hi_scales_packed);
        try args.add(out_c);
        try args.add(m);
        try args.add(n);
        try args.add(k);
        if (m == 1) {
            return launch_.launch(self.hi6_lut64_m1, .{
                .grid = .{ .x = (n + 3) / 4, .y = 1, .z = 1 },
                .block = .{ .x = 64, .y = 1, .z = 1 },
            }, s, &args);
        }
        if (m <= 8) {
            const f = if (m <= 4) self.hi6_lut64_m4 else self.hi6_lut64_m8;
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 63) / 64, .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &args);
        }
        const blocks: u32 = ((n + 127) / 128) * ((m + 127) / 128);
        return launch_.launch(self.hi6_lut64_prefill, .{
            .grid = .{ .x = blocks, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hi6UnifGemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        codes: u64,
        scales_f16: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(act_i8);
        try args.add(act_scales_blk128);
        try args.add(codes);
        try args.add(scales_f16);
        try args.add(out_c);
        try args.add(m);
        try args.add(n);
        try args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.hi6_unif_m1 else if (m <= 4) self.hi6_unif_m4 else self.hi6_unif_m8;
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 3) / 4, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        const blocks: u32 = ((n + 127) / 128) * ((m + 127) / 128);
        return launch_.launch(self.hi6_unif_prefill, .{
            .grid = .{ .x = blocks, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hsq4G16Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scale: u64,
        hsq_codes: u64,
        hsq_scales: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(act_i8);
        try args.add(act_scale);
        try args.add(hsq_codes);
        try args.add(hsq_scales);
        try args.add(out_c);
        try args.add(m);
        try args.add(n);
        try args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.hsq4_m1 else if (m <= 4) self.hsq4_m4 else self.hsq4_m8;
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 3) / 4, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        const blocks: u32 = ((n + 127) / 128) * ((m + 127) / 128);
        return launch_.launch(self.hsq4_prefill, .{
            .grid = .{ .x = blocks, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hsq4G16Blk128Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        hsq_codes: u64,
        hsq_scales: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(act_i8);
        try args.add(act_scales_blk128);
        try args.add(hsq_codes);
        try args.add(hsq_scales);
        try args.add(out_c);
        try args.add(m);
        try args.add(n);
        try args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.hsq4_blk128_m1 else if (m <= 4) self.hsq4_blk128_m4 else self.hsq4_blk128_m8;
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 3) / 4, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        const blocks: u32 = ((n + 127) / 128) * ((m + 127) / 128);
        return launch_.launch(self.hsq4_blk128_prefill, .{
            .grid = .{ .x = blocks, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }
    pub fn hsq4MoeGuSilu(
        self: Kernels,
        s: Stream,
        x_i8: u64,
        x_scale: u64,
        gu_codes: u64,
        gu_scales: u64,
        items: u64,
        members: u64,
        act_out: u64,
        count: u32,
        num_experts: u32,
        slots: u32,
        width: u32,
        dims: u32,
        use_wmma: bool,
    ) !void {
        if (count == 0) return;
        if (width == 0 or dims == 0 or (dims & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(x_i8);
        try args.add(x_scale);
        try args.add(gu_codes);
        try args.add(gu_scales);
        try args.add(items);
        try args.add(members);
        try args.add(act_out);
        try args.add(num_experts);
        try args.add(slots);
        try args.add(width);
        try args.add(dims);
        if (use_wmma) {
            return launch_.launch(self.hsq4_moe_gu_silu_wmma, .{
                .grid = .{ .x = (width + 63) / 64, .y = count, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.hsq4_moe_gu_silu, .{
            .grid = .{ .x = (width + 3) / 4, .y = count, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn hsq4MoeDown(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scale: u64,
        dn_codes: u64,
        dn_scales: u64,
        items: u64,
        members: u64,
        y_out: u64,
        count: u32,
        num_experts: u32,
        dims: u32,
        width: u32,
        use_wmma: bool,
    ) !void {
        if (count == 0) return;
        if (dims == 0 or width == 0 or (width & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        try args.add(act_i8);
        try args.add(act_scale);
        try args.add(dn_codes);
        try args.add(dn_scales);
        try args.add(items);
        try args.add(members);
        try args.add(y_out);
        try args.add(num_experts);
        try args.add(dims);
        try args.add(width);
        if (use_wmma) {
            return launch_.launch(self.hsq4_moe_down_wmma, .{
                .grid = .{ .x = (dims + 127) / 128, .y = count, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.hsq4_moe_down, .{
            .grid = .{ .x = (dims + 3) / 4, .y = count, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn f32ToBf16(self: Kernels, s: Stream, in_f32: u64, out_bf16: u64, count: u64) !void {
        if (count == 0) return;
        var args: launch_.Args = .{};
        try args.add(in_f32);
        try args.add(out_bf16);
        try args.add(count);
        const grid: u32 = @intCast((count + 255) / 256);
        return launch_.launch(self.f32_to_bf16, .{
            .grid = .{ .x = grid, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn concatColsBf16(
        self: Kernels,
        s: Stream,
        a: u64,
        b: u64,
        out: u64,
        rows: u32,
        cols_a: u32,
        cols_b: u32,
    ) !void {
        const total: u64 = @as(u64, rows) * @as(u64, cols_a + cols_b);
        if (total == 0) return;
        var args: launch_.Args = .{};
        try args.add(a);
        try args.add(b);
        try args.add(out);
        try args.add(rows);
        try args.add(cols_a);
        try args.add(cols_b);
        const grid: u32 = @intCast((total + 255) / 256);
        return launch_.launch(self.concat_cols_bf16, .{
            .grid = .{ .x = grid, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }
};
