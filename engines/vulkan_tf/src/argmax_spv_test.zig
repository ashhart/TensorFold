//! SPIR-V structural and bit-exact equivalence tests for buildArgmaxF32 1-barrier subgroup reduction.
const std = @import("std");
const gpu = @import("gpu.zig");
const spv = @import("spv.zig");
const vk = @import("vk.zig");
const kernels_head = @import("kernels_head.zig");
const verifyKernelModule = @import("kernels_ops_verify.zig").verifyKernelModule;

const sentinel: u32 = 0xFFFF_FFFF;

fn countCapability(words: []const u32, target_cap: u32) usize {
    var count: usize = 0;
    var i: usize = 5;
    while (i < words.len) {
        const w = words[i];
        const wc: usize = w >> 16;
        const op: u16 = @truncate(w & 0xffff);
        if (wc == 0 or i + wc > words.len) break;
        if (op == spv.Op.capability and wc >= 2 and words[i + 1] == target_cap) count += 1;
        i += wc;
    }
    return count;
}

fn countOp(words: []const u32, target_op: u16) usize {
    var count: usize = 0;
    var i: usize = 5;
    while (i < words.len) {
        const w = words[i];
        const wc: usize = w >> 16;
        const op: u16 = @truncate(w & 0xffff);
        if (wc == 0 or i + wc > words.len) break;
        if (op == target_op) count += 1;
        i += wc;
    }
    return count;
}

fn countBarriers(a: std.mem.Allocator, words: []const u32) !struct { wg: usize, sg: usize } {
    var consts = std.AutoHashMap(u32, u32).init(a);
    defer consts.deinit();
    var wg: usize = 0;
    var sg: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos] & 0xffff);
        if (wc == 0 or pos + wc > words.len) break;
        if (op == spv.Op.constant and wc == 4) {
            try consts.put(words[pos + 2], words[pos + 3]);
        } else if (op == spv.Op.control_barrier and wc == 4) {
            if (consts.get(words[pos + 1])) |scope| {
                if (scope == spv.Scope.workgroup) wg += 1;
                if (scope == spv.Scope.subgroup) sg += 1;
            }
        }
        pos += wc;
    }
    return .{ .wg = wg, .sg = sg };
}

fn isFiniteF32(v: f32) bool {
    const bits: u32 = @bitCast(v);
    return (bits & 0x7F80_0000) != 0x7F80_0000;
}

/// Scalar reference argmax: largest finite f32 wins, ties (including +0/-0) pick lowest index, all-nonfinite -> 0.
fn refArgmax(row: []const f32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = sentinel;
    for (row, 0..) |v, idx| {
        if (!isFiniteF32(v)) continue;
        const i: u32 = @intCast(idx);
        if (best_i == sentinel or v > best_v or (v == best_v and i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    return if (best_i == sentinel) 0 else best_i;
}

fn scanLanes(row: []const f32) struct { v: [256]f32, i: [256]u32 } {
    var best_v: [256]f32 = @splat(-std.math.inf(f32));
    var best_i: [256]u32 = @splat(sentinel);
    const vec_limit = row.len & ~@as(usize, 1023);
    var base: usize = 0;
    while (base < vec_limit) : (base += 1024) {
        for (0..256) |lid| {
            const idx0 = base + lid * 4;
            for (0..4) |ci| {
                const idx: u32 = @intCast(idx0 + ci);
                const v = row[idx];
                if (!isFiniteF32(v)) continue;
                if (best_i[lid] == sentinel or v > best_v[lid] or (v == best_v[lid] and idx < best_i[lid])) {
                    best_v[lid] = v;
                    best_i[lid] = idx;
                }
            }
        }
    }
    while (base < row.len) : (base += 256) {
        for (0..256) |lid| {
            const idx_usize = base + lid;
            if (idx_usize >= row.len) continue;
            const idx: u32 = @intCast(idx_usize);
            const v = row[idx];
            if (!isFiniteF32(v)) continue;
            if (best_i[lid] == sentinel or v > best_v[lid] or (v == best_v[lid] and idx < best_i[lid])) {
                best_v[lid] = v;
                best_i[lid] = idx;
            }
        }
    }
    return .{ .v = best_v, .i = best_i };
}

const Fault = enum { none, drop_last_subgroup, wrong_tie_order };

/// Host model of the 1-barrier subgroupFMax + subgroupUMin reduction under arbitrary lane permutation `perm`.
fn subgroupArgmax(row: []const f32, sg_size: usize, perm: *const [256]u8, fault: Fault) u32 {
    const lanes = scanLanes(row);
    const num_sg = (256 + sg_size - 1) / sg_size;
    var sg_max_v: [256]f32 = @splat(-std.math.inf(f32));
    var sg_min_i: [256]u32 = @splat(sentinel);

    for (0..num_sg) |sg| {
        var max_v: f32 = -std.math.inf(f32);
        for (0..256) |lid| {
            const pos: usize = perm[lid];
            if (pos / sg_size != sg) continue;
            const in_v = if (lanes.i[lid] != sentinel) lanes.v[lid] else -std.math.inf(f32);
            if (in_v > max_v) max_v = in_v;
        }
        var win_i: u32 = sentinel;
        for (0..256) |lid| {
            const pos: usize = perm[lid];
            if (pos / sg_size != sg) continue;
            if (lanes.i[lid] != sentinel and lanes.v[lid] == max_v) {
                if (fault == .wrong_tie_order) {
                    if (win_i == sentinel or lanes.i[lid] > win_i) win_i = lanes.i[lid];
                } else {
                    if (lanes.i[lid] < win_i) win_i = lanes.i[lid];
                }
            }
        }
        sg_max_v[sg] = max_v;
        sg_min_i[sg] = win_i;
    }
    if (sg_size >= 256) return if (sg_min_i[0] == sentinel) 0 else sg_min_i[0];

    const limit = if (fault == .drop_last_subgroup and num_sg > 1) num_sg - 1 else num_sg;
    var l_v: [256]f32 = @splat(-std.math.inf(f32));
    var l_i: [256]u32 = @splat(sentinel);
    for (0..sg_size) |lane| {
        var s = lane;
        while (s < limit) : (s += sg_size) {
            const sv = sg_max_v[s];
            const si = sg_min_i[s];
            if (si == sentinel) continue;
            if (l_i[lane] == sentinel or sv > l_v[lane] or (sv == l_v[lane] and si < l_i[lane])) {
                l_v[lane] = sv;
                l_i[lane] = si;
            }
        }
    }
    var final_max: f32 = -std.math.inf(f32);
    for (0..sg_size) |lane| {
        const in_v = if (l_i[lane] != sentinel) l_v[lane] else -std.math.inf(f32);
        if (in_v > final_max) final_max = in_v;
    }
    var final_i: u32 = sentinel;
    for (0..sg_size) |lane| {
        if (l_i[lane] != sentinel and l_v[lane] == final_max) {
            if (fault == .wrong_tie_order) {
                if (final_i == sentinel or l_i[lane] > final_i) final_i = l_i[lane];
            } else {
                if (l_i[lane] < final_i) final_i = l_i[lane];
            }
        }
    }
    return if (final_i == sentinel) 0 else final_i;
}

test "buildArgmaxF32 reduces 9 workgroup barriers to 1 via subgroupFMax + subgroupUMin and validates" {
    const a = std.testing.allocator;
    const words = try kernels_head.buildArgmaxF32(a);
    defer a.free(words);
    try spv.validateModule(words);
    try verifyKernelModule(words);
    const counts = try countBarriers(a, words);
    // Keep both scan-loop subgroup barriers and collapse the 9-barrier workgroup tree to 1 barrier.
    try std.testing.expect(counts.sg >= 2);
    try std.testing.expectEqual(@as(usize, 1), counts.wg);
    try std.testing.expectEqual(@as(usize, 2), countOp(words, spv.Op.group_non_uniform_f_max));
    try std.testing.expectEqual(@as(usize, 2), countOp(words, spv.Op.group_non_uniform_u_min));
}

test "argmax subgroup reduction matches reference bit-for-bit across all widths, permutations and edges" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xa493a729);
    const rnd = prng.random();

    var perms: [3][256]u8 = undefined;
    for (0..256) |i| {
        perms[0][i] = @intCast(i);
        perms[1][i] = @intCast(255 - i);
        perms[2][i] = @intCast(i);
    }
    rnd.shuffle(u8, &perms[2]);

    const widths = [_]usize{ 1, 4, 8, 16, 32, 64, 128, 256 };
    const lengths = [_]usize{ 0, 1, 17, 255, 256, 257, 1023, 1024, 1025, 2305 };

    for (lengths) |n| {
        const row = try a.alloc(f32, n);
        defer a.free(row);

        // Random finite + non-finite mix with intentional ties.
        for (row, 0..) |*v, idx| {
            v.* = switch (idx % 17) {
                0 => std.math.nan(f32),
                1 => std.math.inf(f32),
                2 => -std.math.inf(f32),
                3 => -0.0,
                4 => 0.0,
                else => @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -8, 8))) * 0.5,
            };
        }
        const want_mix = refArgmax(row);
        for (widths) |sg| for (&perms) |*p| {
            try std.testing.expectEqual(want_mix, subgroupArgmax(row, sg, p, .none));
        };

        // All-negative including exact -FLT_MAX (0xFF7FFFFF) proves -inf sentinel never eclipses finite lows.
        @memset(row, @as(f32, @bitCast(@as(u32, 0xFF7F_FFFF))));
        if (n > 0) row[n - 1] = @bitCast(@as(u32, 0xFF7F_FFFE));
        const want_neg = refArgmax(row);
        for (widths) |sg| for (&perms) |*p| {
            try std.testing.expectEqual(want_neg, subgroupArgmax(row, sg, p, .none));
        };

        // Signed-zero tie: -0.0 at lower index must beat +0.0 at higher index.
        if (n >= 2) {
            @memset(row, -1.0);
            row[0] = -0.0;
            row[n - 1] = 0.0;
            try std.testing.expectEqual(@as(u32, 0), refArgmax(row));
            for (widths) |sg| for (&perms) |*p| {
                try std.testing.expectEqual(@as(u32, 0), subgroupArgmax(row, sg, p, .none));
            };
        }

        // All-nonfinite row returns 0 identically.
        @memset(row, std.math.nan(f32));
        if (n >= 2) row[1] = std.math.inf(f32);
        try std.testing.expectEqual(@as(u32, 0), refArgmax(row));
        for (widths) |sg| for (&perms) |*p| {
            try std.testing.expectEqual(@as(u32, 0), subgroupArgmax(row, sg, p, .none));
        };
    }

    // Planted negative controls: dropping the last subgroup or breaking lowest-index tie breaks parity.
    var peak: [256]f32 = @splat(-10.0);
    peak[255] = 42.0;
    try std.testing.expectEqual(@as(u32, 255), subgroupArgmax(&peak, 32, &perms[0], .none));
    try std.testing.expect(subgroupArgmax(&peak, 32, &perms[0], .drop_last_subgroup) != 255);

    var tied: [256]f32 = @splat(-1.0);
    tied[5] = 7.0;
    tied[200] = 7.0;
    try std.testing.expectEqual(@as(u32, 5), subgroupArgmax(&tied, 32, &perms[0], .none));
    try std.testing.expectEqual(@as(u32, 200), subgroupArgmax(&tied, 32, &perms[0], .wrong_tie_order));
}

test "argmax capability admission selects subgroup fold only when compute subgroup arithmetic is supported" {
    const a = std.testing.allocator;
    const compute = vk.VK_SHADER_STAGE_COMPUTE_BIT;
    const basic = vk.VK_SUBGROUP_FEATURE_BASIC_BIT;
    const arith = vk.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;

    try std.testing.expect(gpu.supportsComputeSubgroupArithmetic(compute, basic | arith));
    try std.testing.expect(!gpu.supportsComputeSubgroupArithmetic(compute, basic));
    try std.testing.expect(!gpu.supportsComputeSubgroupArithmetic(compute, arith));
    try std.testing.expect(!gpu.supportsComputeSubgroupArithmetic(0, basic | arith));
    try std.testing.expect(!gpu.supportsComputeSubgroupArithmetic(0x00000010, basic | arith));

    // Default DeviceCaps fails closed to the 9-barrier workgroup tree without GroupNonUniformArithmetic.
    const default_caps = gpu.DeviceCaps{};
    try std.testing.expect(!default_caps.has_compute_subgroup_arithmetic);
    const tree_words = try kernels_head.buildArgmaxF32ForCaps(a, default_caps);
    defer a.free(tree_words);
    try spv.validateModule(tree_words);
    try verifyKernelModule(tree_words);
    const tree_barriers = try countBarriers(a, tree_words);
    try std.testing.expectEqual(@as(usize, 9), tree_barriers.wg);
    try std.testing.expectEqual(@as(usize, 0), countOp(tree_words, spv.Op.group_non_uniform_f_max));
    try std.testing.expectEqual(@as(usize, 0), countOp(tree_words, spv.Op.group_non_uniform_u_min));
    try std.testing.expectEqual(@as(usize, 0), countCapability(tree_words, spv.Cap.group_non_uniform_arithmetic));

    // Capable devices select the 1-barrier subgroup-arithmetic fold.
    var capable_caps = gpu.DeviceCaps{};
    capable_caps.has_compute_subgroup_arithmetic = true;
    const sg_words = try kernels_head.buildArgmaxF32ForCaps(a, capable_caps);
    defer a.free(sg_words);
    try spv.validateModule(sg_words);
    try verifyKernelModule(sg_words);
    const sg_barriers = try countBarriers(a, sg_words);
    try std.testing.expectEqual(@as(usize, 1), sg_barriers.wg);
    try std.testing.expectEqual(@as(usize, 2), countOp(sg_words, spv.Op.group_non_uniform_f_max));
    try std.testing.expectEqual(@as(usize, 2), countOp(sg_words, spv.Op.group_non_uniform_u_min));
    try std.testing.expectEqual(@as(usize, 1), countCapability(sg_words, spv.Cap.group_non_uniform_arithmetic));
}
