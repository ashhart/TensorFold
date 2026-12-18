//! SPIR-V structural and exactness tests for drafter_spv.emitWgSum single-subgroup fast path and opt-in reduction.
const std = @import("std");
const spv = @import("spv.zig");
const drafter_spv = @import("drafter_spv.zig");
const drafter_kernels = @import("drafter_kernels.zig");
const verifyKernelModule = @import("kernels_ops_verify.zig").verifyKernelModule;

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

/// Counts OpULessThan-guarded selections with 2 barriers in then-path and 0 barriers in else-path.
fn countGuardedBarrierPairs(words: []const u32) usize {
    var pairs: usize = 0;
    var i: usize = 5;
    while (i < words.len) {
        const w = words[i];
        const wc: usize = w >> 16;
        const op: u16 = @truncate(w & 0xffff);
        if (wc == 0 or i + wc > words.len) break;
        if (op == spv.Op.u_less_than and wc >= 5) {
            const cond_id = words[i + 2];
            const j = i + wc;
            if (j < words.len) {
                const wj = words[j];
                const wcj: usize = wj >> 16;
                const opj: u16 = @truncate(wj & 0xffff);
                const k = j + wcj;
                if (opj == spv.Op.selection_merge and wcj >= 3 and k < words.len) {
                    const merge_lbl = words[j + 1];
                    const wk = words[k];
                    const wck: usize = wk >> 16;
                    const opk: u16 = @truncate(wk & 0xffff);
                    if (opk == spv.Op.branch_conditional and wck >= 4 and words[k + 1] == cond_id) {
                        const else_lbl = words[k + 3];
                        var then_barriers: usize = 0;
                        var else_barriers: usize = 0;
                        var in_else = false;
                        var saw_merge = false;
                        var m = k + wck;
                        while (m < words.len) {
                            const wm = words[m];
                            const wcm: usize = wm >> 16;
                            const opm: u16 = @truncate(wm & 0xffff);
                            if (wcm == 0 or m + wcm > words.len) break;
                            if (opm == spv.Op.label and wcm >= 2) {
                                if (words[m + 1] == merge_lbl) {
                                    saw_merge = true;
                                    break;
                                }
                                if (words[m + 1] == else_lbl) in_else = true;
                            } else if (opm == spv.Op.control_barrier) {
                                if (in_else) else_barriers += 1 else then_barriers += 1;
                            }
                            m += wcm;
                        }
                        if (saw_merge and then_barriers == 2 and else_barriers == 0) pairs += 1;
                    }
                }
            }
        }
        i += wc;
    }
    return pairs;
}

fn buildWgSumProbe(a: std.mem.Allocator, wg_size: u32, opts: drafter_spv.WgSumOptions) ![]u32 {
    var b = spv.Builder.init(a, wg_size, 1, 1);
    defer b.deinit();
    const shared_sq = b.declareWorkgroupArray(b.typeF32(), wg_size / 4);
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const lid = b.localIdX();
    const val = b.loadF32(b.addrF32(src, lid));
    const sum = drafter_spv.emitWgSumWithOptions(&b, val, wg_size, lid, shared_sq, opts);
    const is_l0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeF32(b.addrF32(dst, b.constU32(0)), sum);
    b.ifEnd(is_l0);
    return try b.finish();
}

/// Binary tree f32 sum modeling OpGroupNonUniformFAdd over a power-of-two slice.
fn treeSum(vals: []const f32) f32 {
    var buf: [256]f32 = @splat(0.0);
    @memcpy(buf[0..vals.len], vals);
    var n = vals.len;
    while (n > 1) {
        const half = n / 2;
        for (0..half) |i| buf[i] = buf[i] + buf[i + half];
        n = half;
    }
    return buf[0];
}

/// Host model of the legacy unconditional lid==0 ascending cross-subgroup loop.
fn legacyWgSum(vals: []const f32, sg_size: usize) f32 {
    const num_sg = @max(vals.len / sg_size, 1);
    const span = @min(vals.len, sg_size);
    var sg_totals: [64]f32 = undefined;
    for (0..num_sg) |sg| {
        sg_totals[sg] = treeSum(vals[sg * span ..][0..span]);
    }
    var acc: f32 = 0.0;
    for (0..num_sg) |s| acc += sg_totals[s];
    return acc;
}

/// Host model of emitWgSumWithOptions: single-subgroup fast path + exact default or opt-in parallel fold.
fn modelWgSum(vals: []const f32, sg_size: usize, opts: drafter_spv.WgSumOptions, drop_upper_fault: bool) f32 {
    if (sg_size >= vals.len) return @as(f32, 0.0) + treeSum(vals);
    const num_sg = @max(vals.len / sg_size, 1);
    var sg_totals: [64]f32 = undefined;
    for (0..num_sg) |sg| {
        sg_totals[sg] = treeSum(vals[sg * sg_size ..][0..sg_size]);
    }
    const limit = if (drop_upper_fault and num_sg > 1) num_sg - 1 else num_sg;
    if (!opts.opt_in_sg_reduce) {
        var acc: f32 = 0.0;
        for (0..limit) |s| acc += sg_totals[s];
        return acc;
    }
    var lane_acc: [256]f32 = @splat(0.0);
    for (0..sg_size) |lane| {
        var acc: f32 = 0.0;
        var s = lane;
        while (s < limit) : (s += sg_size) acc += sg_totals[s];
        lane_acc[lane] = acc;
    }
    return treeSum(lane_acc[0..sg_size]);
}

fn f64Ref(vals: []const f32) f32 {
    var acc: f64 = 0.0;
    for (vals) |v| acc += @as(f64, v);
    return @floatCast(acc);
}

fn ulpDiff(a: f32, b: f32) u32 {
    if (std.math.isNan(a) and std.math.isNan(b)) return 0;
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    return if (ua >= ub) ua - ub else ub - ua;
}

test "drafter_spv default emitWgSum guards barriers for single-subgroup workgroups and keeps ascending fold" {
    const a = std.testing.allocator;

    const dyn_spv = try drafter_kernels.buildDflashDynConvAddRms(a);
    defer a.free(dyn_spv);
    try spv.validateModule(dyn_spv);
    try verifyKernelModule(dyn_spv);
    try std.testing.expectEqual(@as(usize, 1), countGuardedBarrierPairs(dyn_spv));
    try std.testing.expectEqual(@as(usize, 1), countOp(dyn_spv, spv.Op.group_non_uniform_f_add));

    const qkr_spv = try drafter_kernels.buildDflashQkRopeStore(a);
    defer a.free(qkr_spv);
    try spv.validateModule(qkr_spv);
    try verifyKernelModule(qkr_spv);
    try std.testing.expectEqual(@as(usize, 2), countGuardedBarrierPairs(qkr_spv));
    try std.testing.expectEqual(@as(usize, 2), countOp(qkr_spv, spv.Op.group_non_uniform_f_add));
}

test "drafter_spv emitWgSumWithOptions validates default and opt-in SPIR-V variants" {
    const a = std.testing.allocator;
    for ([_]u32{ 64, 256 }) |wg| {
        const def_spv = try buildWgSumProbe(a, wg, .{});
        defer a.free(def_spv);
        try spv.validateModule(def_spv);
        try verifyKernelModule(def_spv);
        try std.testing.expectEqual(@as(usize, 1), countGuardedBarrierPairs(def_spv));
        try std.testing.expectEqual(@as(usize, 1), countOp(def_spv, spv.Op.group_non_uniform_f_add));

        const opt_spv = try buildWgSumProbe(a, wg, .{ .opt_in_sg_reduce = true });
        defer a.free(opt_spv);
        try spv.validateModule(opt_spv);
        try verifyKernelModule(opt_spv);
        try std.testing.expectEqual(@as(usize, 1), countGuardedBarrierPairs(opt_spv));
        try std.testing.expectEqual(@as(usize, 2), countOp(opt_spv, spv.Op.group_non_uniform_f_add));
    }
}

test "drafter_spv default emitWgSum is 0-ULP bit-identical on adversarial and all geometries" {
    // Adversarial wave32/wg256 vector: subgroup totals [2^24, 1, 1, 1, 1, 1, 1, 1].
    var adv: [256]f32 = @splat(0.0);
    adv[0] = 4096.0 * 4096.0;
    for (1..8) |sg| adv[sg * 32] = 1.0;

    const legacy_adv = legacyWgSum(&adv, 32);
    const default_adv = modelWgSum(&adv, 32, .{}, false);
    const optin_adv = modelWgSum(&adv, 32, .{ .opt_in_sg_reduce = true }, false);
    try std.testing.expectEqual(@as(u32, 0x4b800000), @as(u32, @bitCast(legacy_adv)));
    try std.testing.expectEqual(@as(u32, 0x4b800000), @as(u32, @bitCast(default_adv)));
    try std.testing.expectEqual(@as(u32, 0x4b800003), @as(u32, @bitCast(optin_adv)));

    // Exact 0-ULP bit-identity for default across wg_size=64 and wg_size=256 on all subgroup widths.
    var prng = std.Random.DefaultPrng.init(0xd4a17e28);
    const rnd = prng.random();
    var v64: [64]f32 = undefined;
    for (0..16) |trial| {
        for (&v64, 0..) |*x, i| {
            x.* = switch (trial) {
                0 => 0.0,
                1 => -0.0,
                2 => if (i == 33) @bitCast(@as(u32, 0x00000001)) else 0.0,
                3 => if (i == 17) std.math.inf(f32) else 1.0,
                4 => if (i == 9) std.math.nan(f32) else 1.0,
                else => (rnd.float(f32) * 8.0) - 4.0,
            };
        }
        for ([_]usize{ 4, 8, 16, 32, 64 }) |sg| {
            const want = legacyWgSum(&v64, sg);
            const got = modelWgSum(&v64, sg, .{}, false);
            if (std.math.isNan(want)) {
                try std.testing.expect(std.math.isNan(got));
            } else {
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }

    var v256: [256]f32 = undefined;
    for (0..32) |trial| {
        for (&v256, 0..) |*x, i| {
            const r = rnd.float(f32) * 8.0;
            x.* = switch (trial) {
                0 => 0.0,
                1 => -0.0,
                2 => if (i == 200) std.math.inf(f32) else r * r,
                3 => if (i == 131) std.math.nan(f32) else r * r,
                4 => (rnd.float(f32) * 16.0) - 8.0,
                else => r * r,
            };
        }
        for ([_]usize{ 4, 8, 16, 32, 64, 256 }) |sg| {
            const want = legacyWgSum(&v256, sg);
            const got = modelWgSum(&v256, sg, .{}, false);
            if (std.math.isNan(want)) {
                try std.testing.expect(std.math.isNan(got));
            } else {
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
        if (trial >= 5) {
            const ref = f64Ref(&v256);
            for ([_]usize{ 4, 8, 16, 32, 64, 256 }) |sg| {
                const got_opt = modelWgSum(&v256, sg, .{ .opt_in_sg_reduce = true }, false);
                try std.testing.expect(ulpDiff(ref, got_opt) <= 1);
            }
        }
    }

    // Planted negative control: dropping the last subgroup total breaks parity for both modes.
    for (&v256) |*x| x.* = 1.0;
    try std.testing.expectEqual(@as(f32, 256.0), modelWgSum(&v256, 32, .{}, false));
    try std.testing.expect(modelWgSum(&v256, 32, .{}, true) != 256.0);
    try std.testing.expectEqual(@as(f32, 256.0), modelWgSum(&v256, 32, .{ .opt_in_sg_reduce = true }, false));
    try std.testing.expect(modelWgSum(&v256, 32, .{ .opt_in_sg_reduce = true }, true) != 256.0);
}
