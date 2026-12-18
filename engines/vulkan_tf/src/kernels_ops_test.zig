//! kernels_ops.zig's tests: every module validates, and the wave RMS norm's structure and numbers.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
const spv = @import("spv.zig");
const verifyKernelModule = @import("kernels_ops_verify.zig").verifyKernelModule;
const buildArgmaxF32 = kernels_ops.buildArgmaxF32;
const buildF32ToF16 = kernels_ops.buildF32ToF16;
const buildF32ToBf16 = kernels_ops.buildF32ToBf16;
const buildF16ToF32 = kernels_ops.buildF16ToF32;
const buildLogitSoftcap = kernels_ops.buildLogitSoftcap;
const buildEmbedLookup = kernels_ops.buildEmbedLookup;
const buildRopeKvWrite = kernels_ops.buildRopeKvWrite;
const buildRmsNorm = kernels_ops.buildRmsNorm;
const buildRmsNormWave = kernels_ops.buildRmsNormWave;
const buildAddRmsNorm = kernels_ops.buildAddRmsNorm;
const buildGdnConv1dSilu = kernels_ops.buildGdnConv1dSilu;
const buildGdnRecurrence = kernels_ops.buildGdnRecurrence;
const buildGdnNormGate = kernels_ops.buildGdnNormGate;
const buildGqaDecodeAttn = kernels_ops.buildGqaDecodeAttn;
const buildGqaPrefillAttn = kernels_ops.buildGqaPrefillAttn;
const WeightDType = kernels_ops.WeightDType;
const EmbedMode = kernels_ops.EmbedMode;
const RMS_FLAG_PLUS_ONE = kernels_ops.RMS_FLAG_PLUS_ONE;
const RMS_FLAG_OUT_F16 = kernels_ops.RMS_FLAG_OUT_F16;
const buildSwiGlu = kernels_ops.buildSwiGlu;
const buildGeGlu = kernels_ops.buildGeGlu;
const buildResidualAdd = kernels_ops.buildResidualAdd;
const buildBiasAdd = kernels_ops.buildBiasAdd;

test "kernels_ops all spirv modules validate" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 2), RMS_FLAG_OUT_F16);

    const dtypes = [_]WeightDType{ .f32, .f16, .bf16 };
    for (dtypes) |dt| {
        const w1 = try buildRmsNorm(a, dt);
        defer a.free(w1);
        try verifyKernelModule(w1);

        const w1w = try buildRmsNormWave(a, dt);
        defer a.free(w1w);
        try verifyKernelModule(w1w);

        const w2 = try buildAddRmsNorm(a, dt);
        defer a.free(w2);
        try verifyKernelModule(w2);
    }

    const embed_modes = [_]EmbedMode{ .bf16, .f16, .f32, .q4_g64_bf16, .q4_g64_f16, .q8_g64_bf16, .q8_g64_f16 };
    for (embed_modes) |em| {
        const w = try buildEmbedLookup(a, em);
        defer a.free(w);
        try verifyKernelModule(w);
    }

    const builders = .{
        buildRopeKvWrite,
        buildGqaDecodeAttn,
        buildGqaPrefillAttn,
        buildSwiGlu,
        buildGeGlu,
        buildResidualAdd,
        buildBiasAdd,
        buildGdnConv1dSilu,
        buildGdnRecurrence,
        buildGdnNormGate,
        buildArgmaxF32,
        buildF32ToF16,
        buildF16ToF32,
        buildLogitSoftcap,
    };
    inline for (builders) |func| {
        const w = try func(a);
        defer a.free(w);
        try verifyKernelModule(w);
    }
}

test "wave17 rms norm wave spirv structure and numeric parity" {
    const a = std.testing.allocator;
    const dtypes = [_]WeightDType{ .f32, .f16, .bf16 };
    for (dtypes) |dt| {
        const words = try buildRmsNormWave(a, dt);
        defer a.free(words);
        try verifyKernelModule(words);

        var lx: u32 = 0;
        var ly: u32 = 0;
        var lz: u32 = 0;
        var barrier_count: u32 = 0;
        var sg_fadd_count: u32 = 0;
        var pack_f16_count: u32 = 0;
        var has_sg_size = false;
        var pos: usize = 5;
        while (pos < words.len) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            if (op == spv.Op.execution_mode and wc >= 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
                lx = words[pos + 3];
                ly = words[pos + 4];
                lz = words[pos + 5];
            } else if (op == spv.Op.control_barrier) {
                barrier_count += 1;
            } else if (op == spv.Op.group_non_uniform_f_add) {
                sg_fadd_count += 1;
            } else if (op == spv.Op.ext_inst and wc >= 5 and words[pos + 4] == spv.Glsl.pack_half_2x16) {
                pack_f16_count += 1;
            } else if (op == spv.Op.decorate and wc >= 4 and words[pos + 2] == spv.Decoration.built_in and words[pos + 3] == spv.BuiltIn.subgroup_size) {
                has_sg_size = true;
            }
            pos += wc;
        }
        try std.testing.expectEqual(@as(u32, 64), lx);
        try std.testing.expectEqual(@as(u32, 1), ly);
        try std.testing.expectEqual(@as(u32, 1), lz);
        try std.testing.expectEqual(@as(u32, 1), barrier_count);
        try std.testing.expectEqual(@as(u32, 1), sg_fadd_count);
        try std.testing.expectEqual(@as(u32, 2), pack_f16_count);
        try std.testing.expect(has_sg_size);
    }

    var rng: u32 = 0x2468ACE1;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return ((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 2.0;
        }
    }.f;

    const eps: f32 = 1e-6;
    const dims = [_]usize{ 13, 128, 259, 2304 };
    const sg_sizes = [_]usize{ 64, 32, 16 };
    const flag_sets = [_]u32{ 0, RMS_FLAG_PLUS_ONE, RMS_FLAG_OUT_F16, RMS_FLAG_PLUS_ONE | RMS_FLAG_OUT_F16 };

    for (dims) |dim| {
        const rows: usize = 3;
        const x = try a.alloc(f32, rows * dim);
        defer a.free(x);
        const w_f32 = try a.alloc(f32, dim);
        defer a.free(w_f32);
        const w_f16 = try a.alloc(f16, dim);
        defer a.free(w_f16);
        const w_bf16 = try a.alloc(u16, dim);
        defer a.free(w_bf16);
        const ref_f32 = try a.alloc(f32, rows * dim);
        defer a.free(ref_f32);
        const wave_f32 = try a.alloc(f32, rows * dim);
        defer a.free(wave_f32);
        const wave_f16 = try a.alloc(u16, rows * dim);
        defer a.free(wave_f16);

        for (0..x.len) |i| x[i] = nextF32(&rng);
        for (0..dim) |d| {
            const v = nextF32(&rng);
            w_f32[d] = v;
            w_f16[d] = @floatCast(v);
            w_bf16[d] = @truncate(@as(u32, @bitCast(v)) >> 16);
        }

        for (dtypes) |dt| {
            for (flag_sets) |flags| {
                const plus_one = (flags & RMS_FLAG_PLUS_ONE) != 0;
                const out_f16 = (flags & RMS_FLAG_OUT_F16) != 0;

                for (0..rows) |r| {
                    var sum_sq: f64 = 0.0;
                    for (0..dim) |d| {
                        const xv: f64 = x[r * dim + d];
                        sum_sq += xv * xv;
                    }
                    const inv_ref: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(dim)) + @as(f64, eps)));
                    for (0..dim) |d| {
                        const wv: f32 = switch (dt) {
                            .f32 => w_f32[d],
                            .f16 => @floatCast(w_f16[d]),
                            .bf16 => @bitCast(@as(u32, w_bf16[d]) << 16),
                        };
                        const w_eff = if (plus_one) wv + 1.0 else wv;
                        ref_f32[r * dim + d] = (x[r * dim + d] * inv_ref) * w_eff;
                    }
                }

                for (sg_sizes) |sg_size| {
                    const num_sg = @max(64 / sg_size, 1);
                    for (0..rows) |r| {
                        var lane_sq: [64]f32 = @splat(0.0);
                        if ((dim & 3) == 0) {
                            for (0..64) |lid| {
                                var sq4: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
                                var idx = lid * 4;
                                while (idx < dim) : (idx += 256) {
                                    for (0..4) |ci| {
                                        const xv = x[r * dim + idx + ci];
                                        sq4[ci] = @mulAdd(f32, xv, xv, sq4[ci]);
                                    }
                                }
                                lane_sq[lid] = (sq4[0] + sq4[1]) + (sq4[2] + sq4[3]);
                            }
                        } else {
                            for (0..64) |lid| {
                                var sq: f32 = 0.0;
                                var idx = lid;
                                while (idx < dim) : (idx += 64) {
                                    const xv = x[r * dim + idx];
                                    sq = @mulAdd(f32, xv, xv, sq);
                                }
                                lane_sq[lid] = sq;
                            }
                        }

                        var shared_red: [16]f32 = @splat(0.0);
                        var sg_sums: [16]f32 = @splat(0.0);
                        for (0..num_sg) |sg| {
                            var acc: f32 = 0.0;
                            for (0..sg_size) |l| acc += lane_sq[sg * sg_size + l];
                            sg_sums[sg] = acc;
                            shared_red[sg] = acc;
                        }
                        var total_sq: f32 = sg_sums[0];
                        if (sg_size < 64) {
                            total_sq = 0.0;
                            for (0..num_sg) |k| total_sq += shared_red[k];
                        }
                        const inv: f32 = 1.0 / @sqrt(total_sq / @as(f32, @floatFromInt(dim)) + eps);

                        if ((dim & 3) == 0) {
                            for (0..64) |lid| {
                                var idx = lid * 4;
                                while (idx < dim) : (idx += 256) {
                                    for (0..4) |ci| {
                                        const d = idx + ci;
                                        const wv: f32 = switch (dt) {
                                            .f32 => w_f32[d],
                                            .f16 => @floatCast(w_f16[d]),
                                            .bf16 => @bitCast(@as(u32, w_bf16[d]) << 16),
                                        };
                                        const w_eff = if (plus_one) wv + 1.0 else wv;
                                        const y = (x[r * dim + d] * inv) * w_eff;
                                        if (out_f16) {
                                            wave_f16[r * dim + d] = @bitCast(@as(f16, @floatCast(y)));
                                        } else {
                                            wave_f32[r * dim + d] = y;
                                        }
                                    }
                                }
                            }
                        } else {
                            for (0..64) |lid| {
                                var idx = lid;
                                while (idx < dim) : (idx += 64) {
                                    const wv: f32 = switch (dt) {
                                        .f32 => w_f32[idx],
                                        .f16 => @floatCast(w_f16[idx]),
                                        .bf16 => @bitCast(@as(u32, w_bf16[idx]) << 16),
                                    };
                                    const w_eff = if (plus_one) wv + 1.0 else wv;
                                    const y = (x[r * dim + idx] * inv) * w_eff;
                                    if (out_f16) {
                                        wave_f16[r * dim + idx] = @bitCast(@as(f16, @floatCast(y)));
                                    } else {
                                        wave_f32[r * dim + idx] = y;
                                    }
                                }
                            }
                        }
                    }

                    for (0..ref_f32.len) |i| {
                        if (out_f16) {
                            const got: f32 = @floatCast(@as(f16, @bitCast(wave_f16[i])));
                            const exp: f32 = @floatCast(@as(f16, @floatCast(ref_f32[i])));
                            try std.testing.expect(@abs(got - exp) <= 1e-2);
                        } else {
                            try std.testing.expect(@abs(wave_f32[i] - ref_f32[i]) <= 1e-5);
                        }
                    }
                }
            }
        }
    }
}

test "buildArgmaxF32 emits subgroup barriers in scan loops and buildF32ToBf16 validates" {
    const a = std.testing.allocator;
    const arg_words = try buildArgmaxF32(a);
    defer a.free(arg_words);
    try spv.validateModule(arg_words);

    var subgroup_barriers: u32 = 0;
    var workgroup_barriers: u32 = 0;
    var const_u32 = std.AutoHashMap(u32, u32).init(a);
    defer const_u32.deinit();

    var pos: usize = 5;
    while (pos < arg_words.len) {
        const wc: usize = arg_words[pos] >> 16;
        const op: u16 = @truncate(arg_words[pos]);
        if (op == spv.Op.constant and wc == 4) {
            try const_u32.put(arg_words[pos + 2], arg_words[pos + 3]);
        } else if (op == spv.Op.control_barrier and wc == 4) {
            if (const_u32.get(arg_words[pos + 1])) |scope_v| {
                if (scope_v == spv.Scope.subgroup) subgroup_barriers += 1;
                if (scope_v == spv.Scope.workgroup) workgroup_barriers += 1;
            }
        }
        pos += wc;
    }
    try std.testing.expect(subgroup_barriers >= 2);
    try std.testing.expectEqual(@as(u32, 1), workgroup_barriers);

    const bf_words = try buildF32ToBf16(a);
    defer a.free(bf_words);
    try spv.validateModule(bf_words);
}

test "buildF32ToBf16 keeps every NaN a quiet NaN and rounds finite values to nearest even" {
    const bf = @import("kernels_head_builder.zig").f32ToBf16Bits;
    const naive = struct {
        fn f(bits: u32) u16 {
            return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
        }
    }.f;
    const nans = [_]u32{ 0x7F80_0001, 0x7F80_7FFF, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FFF_FFFF, 0xFF80_0001, 0xFFFF_FFFF };
    for (nans) |n| {
        const out = bf(n);
        try std.testing.expect(out & 0x7F80 == 0x7F80 and out & 0x007F != 0);
        try std.testing.expect(out & 0x0040 != 0);
        try std.testing.expectEqual(n >> 31, @as(u32, out >> 15));
    }
    // The bias alone turns these NaNs into +Inf, -0 and +0: the control the guard exists for.
    try std.testing.expectEqual(@as(u16, 0x7F80), naive(0x7F80_0001));
    try std.testing.expectEqual(@as(u16, 0x8000), naive(0x7FFF_FFFF));
    try std.testing.expectEqual(@as(u16, 0x0000), naive(0xFFFF_FFFF));
    const finite = [_][2]u32{
        .{ 0x3F80_0000, 0x3F80 }, .{ 0x3F80_8000, 0x3F80 }, .{ 0x3F81_8000, 0x3F82 }, .{ 0x3F80_8001, 0x3F81 },
        .{ 0x7F7F_FFFF, 0x7F80 }, .{ 0x7F80_0000, 0x7F80 }, .{ 0xFF80_0000, 0xFF80 }, .{ 0x8000_0000, 0x8000 },
        .{ 0x0000_0001, 0x0000 }, .{ 0xC2F6_E979, 0xC2F7 },
    };
    for (finite) |c| {
        try std.testing.expectEqual(@as(u16, @intCast(c[1])), bf(c[0]));
        try std.testing.expectEqual(naive(c[0]), bf(c[0]));
    }
}
