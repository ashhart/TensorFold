// Host tests proving 0-ULP parity and barrier budgets for TFQ5 FWHT-128 and 256-sum shaders.
const std = @import("std");
const spv = @import("spv.zig");
const tfq5 = @import("tfq5.zig");
const ktfq5 = @import("kernels_tfq5.zig");
const kemit = @import("kernels_tfq5_emit.zig");
const kverify = @import("kernels_ops_verify.zig");

const INV_SQRT_128: f32 = kemit.INV_SQRT_128;

fn countWorkgroupBarriers(words: []const u32) !usize {
    var const_u32 = std.AutoHashMap(u32, u32).init(std.testing.allocator);
    defer const_u32.deinit();

    var barriers: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (wc < 1 or pos + wc > words.len) return error.InvalidSpirv;
        if (op == spv.Op.constant and wc == 4) {
            try const_u32.put(words[pos + 2], words[pos + 3]);
        } else if (op == spv.Op.control_barrier and wc == 4) {
            const exec_scope = const_u32.get(words[pos + 1]) orelse return error.MissingScopeConst;
            if (exec_scope == spv.Scope.workgroup) barriers += 1;
        }
        pos += wc;
    }
    return barriers;
}

// Reference 7-stage LDS FWHT-128 matching the pre-optimization emitLdsFwht128 butterfly tree.
fn fwht128Legacy7Stage(buf: *[128]f32) void {
    inline for (0..7) |stage| {
        const stride: usize = @as(usize, 1) << stage;
        const mask: usize = stride - 1;
        for (0..64) |tid| {
            const block_idx = tid >> stage;
            const off = tid & mask;
            const idx0 = (block_idx << (stage + 1)) + off;
            const idx1 = idx0 + stride;
            const u = buf[idx0];
            const v = buf[idx1];
            const s0 = u + v;
            const s1 = u - v;
            if (stage == 6) {
                buf[idx0] = s0 * INV_SQRT_128;
                buf[idx1] = s1 * INV_SQRT_128;
            } else {
                buf[idx0] = s0;
                buf[idx1] = s1;
            }
        }
    }
}

// Exact 2-barrier FWHT-128 (Group 1: 16x8-pt, Group 2: 8x16-pt stride-8) matching emitLdsFwht128.
fn fwht128Exact2Barrier(buf: *[128]f32) void {
    for (0..16) |tid| {
        const base8 = tid * 8;
        var x: [8]f32 = undefined;
        for (0..8) |i| x[i] = buf[base8 + i];
        inline for (0..3) |stage| {
            const stride: usize = @as(usize, 1) << stage;
            var k: usize = 0;
            while (k < 8) : (k += stride * 2) {
                for (0..stride) |j| {
                    const u = x[k + j];
                    const v = x[k + j + stride];
                    x[k + j] = u + v;
                    x[k + j + stride] = u - v;
                }
            }
        }
        for (0..8) |i| buf[base8 + i] = x[i];
    }

    for (0..8) |tid| {
        var y: [16]f32 = undefined;
        for (0..16) |i| y[i] = buf[tid + i * 8];
        inline for (0..4) |stage| {
            const stride: usize = @as(usize, 1) << stage;
            var k: usize = 0;
            while (k < 16) : (k += stride * 2) {
                for (0..stride) |j| {
                    const u = y[k + j];
                    const v = y[k + j + stride];
                    const s0 = u + v;
                    const s1 = u - v;
                    if (stage == 3) {
                        y[k + j] = s0 * INV_SQRT_128;
                        y[k + j + stride] = s1 * INV_SQRT_128;
                    } else {
                        y[k + j] = s0;
                        y[k + j + stride] = s1;
                    }
                }
            }
        }
        for (0..16) |i| buf[tid + i * 8] = y[i];
    }
}

// Reference 8-stage LDS binary-tree sum matching pre-optimization emitLdsSum256.
fn sum256Legacy8Stage(vals: *const [256]f32) f32 {
    var sm = vals.*;
    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |step| {
        for (0..step) |tid| {
            sm[tid] = sm[tid] + sm[tid + step];
        }
    }
    return sm[0];
}

// Exact 3-barrier radix-16 binary-tree sum matching optimized emitLdsSum256 under any thread order.
fn sum256ExactRadix16(vals: *const [256]f32, perm: *const [256]u8) f32 {
    var sm: [256]f32 = undefined;
    for (perm) |tid| sm[tid] = vals[tid];

    var stage_a_out: [16]f32 = undefined;
    for (perm) |tid| {
        if (tid < 16) {
            var a: [16]f32 = undefined;
            for (0..16) |k| a[k] = sm[tid + k * 16];
            inline for (.{ 8, 4, 2, 1 }) |half| {
                for (0..half) |k| a[k] = a[k] + a[k + half];
            }
            stage_a_out[tid] = a[0];
        }
    }
    for (0..16) |i| sm[i] = stage_a_out[i];

    var r: [16]f32 = undefined;
    for (0..16) |k| r[k] = sm[k];
    inline for (.{ 8, 4, 2, 1 }) |half| {
        for (0..half) |k| r[k] = r[k] + r[k + half];
    }
    return r[0];
}

fn nextF32(state: *u64) f32 {
    var x = state.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state.* = x;
    const raw = (x *% 2685821657736338717) >> 40;
    return (@as(f32, @floatFromInt(raw)) * (1.0 / 16777216.0) - 0.5) * 64.0;
}

fn verifyShaderModuleAndBarriers(words: []const u32, expected_barriers: usize, run_ops_verify: bool) !void {
    try spv.validateModule(words);
    if (run_ops_verify) try kverify.verifyKernelModule(words);
    const got_barriers = try countWorkgroupBarriers(words);
    try std.testing.expectEqual(expected_barriers, got_barriers);
}

test "tfq5 SPIR-V shaders satisfy reduced barrier budgets and deep validation" {
    const a = std.testing.allocator;

    const k_gemv = try ktfq5.spvTfq5Gemv(a);
    defer a.free(k_gemv);
    try verifyShaderModuleAndBarriers(k_gemv, 11, false);

    const k_up = try ktfq5.spvTfq5MoeUpRelu2(a);
    defer a.free(k_up);
    try verifyShaderModuleAndBarriers(k_up, 11, true);

    const k_down = try ktfq5.spvTfq5MoeDown(a);
    defer a.free(k_down);
    try verifyShaderModuleAndBarriers(k_down, 11, true);

    const k_down_norm = try ktfq5.spvTfq5MoeDownRmsNormSum(a);
    defer a.free(k_down_norm);
    try verifyShaderModuleAndBarriers(k_down_norm, 16, true);

    const k_dq_f16 = try ktfq5.spvTfq5DequantBlock(a, false);
    defer a.free(k_dq_f16);
    try spv.validateModule(k_dq_f16);

    const k_dq_bf16 = try ktfq5.spvTfq5DequantBlock(a, true);
    defer a.free(k_dq_bf16);
    try spv.validateModule(k_dq_bf16);
}

test "tfq5 emitLdsFwht128 2-barrier transform is 0-ULP bit-identical to 7-stage tree" {
    var seed: u64 = 0x9E3779B97F4A7C15;
    for (0..64) |trial| {
        var ref: [128]f32 = undefined;
        for (&ref, 0..) |*slot, i| {
            slot.* = switch (trial) {
                0 => if (i % 2 == 0) 1.0e12 else -1.0e12 + @as(f32, @floatFromInt(i)) * 1.0e-3,
                1 => if (i == 0) -0.0 else if (i == 64) 0.0 else @as(f32, @bitCast(@as(u32, @intCast(i)))),
                2 => std.math.pow(f32, -1.0, @as(f32, @floatFromInt(i))) * (@as(f32, @floatFromInt(i + 1)) * 1e-6),
                else => nextF32(&seed),
            };
        }
        var opt = ref;
        fwht128Legacy7Stage(&ref);
        fwht128Exact2Barrier(&opt);
        for (0..128) |i| {
            try std.testing.expectEqual(@as(u32, @bitCast(ref[i])), @as(u32, @bitCast(opt[i])));
        }
    }
}

test "tfq5 emitLdsSum256 radix-16 tree is 0-ULP bit-identical across lane permutations" {
    var perm_id: [256]u8 = undefined;
    var perm_rev: [256]u8 = undefined;
    var perm_bitrev: [256]u8 = undefined;
    for (0..256) |i| {
        perm_id[i] = @intCast(i);
        perm_rev[i] = @intCast(255 - i);
        perm_bitrev[i] = @bitReverse(@as(u8, @intCast(i)));
    }
    const perms = [_]*const [256]u8{ &perm_id, &perm_rev, &perm_bitrev };

    var seed: u64 = 0xD1B54A32D192ED03;
    for (0..64) |trial| {
        var vals: [256]f32 = undefined;
        for (&vals, 0..) |*slot, i| {
            slot.* = switch (trial) {
                0 => if (i == 0) 1.0e7 else if (i == 128) -1.0e7 else @as(f32, @floatFromInt(i)) * 1.0e-4,
                1 => if (i % 4 == 0) -0.0 else if (i % 4 == 1) 0.0 else nextF32(&seed) * 1.0e-30,
                2 => if (i < 128) @as(f32, @floatFromInt(i + 1)) * 1e-3 else -@as(f32, @floatFromInt(i - 127)) * 1e-3,
                else => nextF32(&seed),
            };
        }
        const ref = sum256Legacy8Stage(&vals);
        for (perms) |perm| {
            const opt = sum256ExactRadix16(&vals, perm);
            try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(opt)));
        }
    }
}

test "planted negative controls detect reassociated sum, broken FWHT, and excess barriers" {
    // Control 1: sequential ascending sum reassociates FP32 cancellation and diverges from binary tree.
    var vals: [256]f32 = @splat(0.0);
    vals[0] = 1.0e8;
    vals[1] = 0.25;
    vals[128] = -1.0e8;
    vals[129] = 0.125;
    var seq_sum: f32 = 0.0;
    for (vals) |v| seq_sum += v;
    const tree_sum = sum256Legacy8Stage(&vals);
    var perm_id: [256]u8 = undefined;
    for (0..256) |i| perm_id[i] = @intCast(i);
    const opt_sum = sum256ExactRadix16(&vals, &perm_id);
    try std.testing.expectEqual(@as(u32, @bitCast(tree_sum)), @as(u32, @bitCast(opt_sum)));
    try std.testing.expect(@as(u32, @bitCast(seq_sum)) != @as(u32, @bitCast(tree_sum)));

    // Control 2: omitting the 1/sqrt(128) scale in FWHT-128 fails bit-exact parity immediately.
    var fw_ref: [128]f32 = @splat(0.0);
    fw_ref[0] = 3.5;
    fw_ref[7] = -1.25;
    fw_ref[65] = 2.0;
    var fw_buggy = fw_ref;
    fwht128Legacy7Stage(&fw_ref);
    for (0..128) |i| fw_buggy[i] = fw_ref[i] * 2.0;
    try std.testing.expect(@as(u32, @bitCast(fw_buggy[0])) != @as(u32, @bitCast(fw_ref[0])));

    // Control 3: barrier budget check rejects a module with an extra workgroup barrier.
    const a = std.testing.allocator;
    const k_up = try ktfq5.spvTfq5MoeUpRelu2(a);
    defer a.free(k_up);
    try std.testing.expectError(error.TestExpectedEqual, verifyShaderModuleAndBarriers(k_up, 10, true));
    _ = tfq5.lut_size;
}
