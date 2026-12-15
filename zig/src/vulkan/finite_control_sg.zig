//! Host contract tests for finite_logits.comp and contract_controls_greedy.comp subgroup folding.
const std = @import("std");

/// Capability predicate matching greedy.scanFolds(v11): compute-stage BASIC + ARITHMETIC.
pub const Caps = struct {
    compute: bool,
    basic: bool,
    arithmetic: bool,
};

pub fn admitted(c: Caps) bool {
    return c.compute and c.basic and c.arithmetic;
}

pub fn controlImage(c: Caps, tree: []align(4) const u8, sg: []align(4) const u8) []align(4) const u8 {
    return if (admitted(c)) sg else tree;
}

fn widenBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// SPIR-V OpFMax / OpGroupNonUniformFMax (NMax): NaN loses to any non-NaN (including -inf).
fn spvFMax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return b;
    if (std.math.isNan(b)) return a;
    return if (a >= b) a else b;
}

const ScanResult = struct { flag: u32, first_bad: u32 };

/// Host model of finite_logits.comp shared-memory tree (8 barriers per workgroup).
fn finiteScanTree(row: []const u16) ScanResult {
    var flag: u32 = 0;
    var first_bad: u32 = std.math.maxInt(u32);
    const groups = (row.len + 4095) / 4096;
    for (0..groups) |wg| {
        const begin = wg * 4096;
        const end = @min(begin + 4096, row.len);
        var b_bad: [256]u32 = @splat(std.math.maxInt(u32));
        var b_flag: [256]u32 = @splat(0);
        for (0..256) |tid| {
            var k: usize = 0;
            while (k < 16) : (k += 1) {
                const idx = begin + tid + k * 256;
                if (idx < end and (row[idx] & 0x7fff) >= 0x7f80) {
                    b_flag[tid] = 1;
                    b_bad[tid] = @min(b_bad[tid], @as(u32, @intCast(idx)));
                }
            }
        }
        var stride: usize = 128;
        while (stride > 0) : (stride >>= 1) {
            for (0..stride) |tid| {
                b_bad[tid] = @min(b_bad[tid], b_bad[tid + stride]);
                b_flag[tid] |= b_flag[tid + stride];
            }
        }
        flag |= b_flag[0];
        first_bad = @min(first_bad, b_bad[0]);
    }
    return .{ .flag = flag, .first_bad = first_bad };
}

/// Host model of finite_logits.comp -DSUBGROUP_FOLD (0 barriers per workgroup).
fn finiteScanSubgroup(row: []const u16, sg_size: usize, perm: *const [256]usize) ScanResult {
    var flag: u32 = 0;
    var first_bad: u32 = std.math.maxInt(u32);
    const groups = (row.len + 4095) / 4096;
    const num_sg = 256 / sg_size;
    for (0..groups) |wg| {
        const begin = wg * 4096;
        const end = @min(begin + 4096, row.len);
        var l_bad: [256]u32 = @splat(std.math.maxInt(u32));
        var l_flag: [256]u32 = @splat(0);
        for (0..256) |tid| {
            var k: usize = 0;
            while (k < 16) : (k += 1) {
                const idx = begin + tid + k * 256;
                if (idx < end and (row[idx] & 0x7fff) >= 0x7f80) {
                    l_flag[tid] = 1;
                    l_bad[tid] = @min(l_bad[tid], @as(u32, @intCast(idx)));
                }
            }
        }
        for (0..num_sg) |sg| {
            var sg_bad: u32 = std.math.maxInt(u32);
            var sg_flag: u32 = 0;
            for (0..sg_size) |inv| {
                const tid = perm[sg * sg_size + inv];
                sg_bad = @min(sg_bad, l_bad[tid]);
                sg_flag |= l_flag[tid];
            }
            if (sg_flag != 0) {
                flag |= sg_flag;
                first_bad = @min(first_bad, sg_bad);
            }
        }
    }
    return .{ .flag = flag, .first_bad = first_bad };
}

/// Host model of contract_controls_greedy.comp shared-memory 8-step tree.
fn controlMaxTree(row: []const u16) f32 {
    const neg_inf: f32 = @bitCast(@as(u32, 0xff800000));
    var lanes: [256]f32 = @splat(neg_inf);
    for (0..256) |tid| {
        var m = neg_inf;
        var i = tid;
        while (i < row.len) : (i += 256) m = spvFMax(m, widenBf16(row[i]));
        lanes[tid] = m;
    }
    var stride: usize = 128;
    while (stride > 0) : (stride >>= 1) {
        for (0..stride) |tid| lanes[tid] = spvFMax(lanes[tid], lanes[tid + stride]);
    }
    return lanes[0];
}

/// Host model of contract_controls_greedy.comp -DSUBGROUP_FOLD (1 barrier total).
fn controlMaxSubgroup(row: []const u16, sg_size: usize, perm: *const [256]usize, zero_inactive_fault: bool) f32 {
    const neg_inf: f32 = @bitCast(@as(u32, 0xff800000));
    var lanes: [256]f32 = @splat(neg_inf);
    for (0..256) |tid| {
        var m = neg_inf;
        var i = tid;
        while (i < row.len) : (i += 256) m = spvFMax(m, widenBf16(row[i]));
        lanes[tid] = m;
    }
    const num_sg = 256 / sg_size;
    var sg_max: [256]f32 = undefined;
    for (0..num_sg) |sg| {
        var acc = neg_inf;
        for (0..sg_size) |inv| {
            const v = lanes[perm[sg * sg_size + inv]];
            acc = if (inv == 0) v else spvFMax(acc, v);
        }
        sg_max[sg] = acc;
    }
    var final_max: f32 = neg_inf;
    for (0..sg_size) |inv| {
        var acc: f32 = if (zero_inactive_fault) 0.0 else neg_inf;
        var i = inv;
        while (i < num_sg) : (i += sg_size) acc = spvFMax(acc, sg_max[i]);
        final_max = if (inv == 0) acc else spvFMax(final_max, acc);
    }
    return final_max;
}

const testing = std.testing;

test "controlImage capability matrix selects subgroup control only with compute basic+arithmetic" {
    const tree align(4) = [_]u8{ 1, 0, 0, 0 };
    const sg align(4) = [_]u8{ 2, 0, 0, 0 };
    var bits: u4 = 0;
    while (bits < 8) : (bits += 1) {
        const c: Caps = .{ .compute = bits & 1 != 0, .basic = bits & 2 != 0, .arithmetic = bits & 4 != 0 };
        const want = if (bits == 7) &sg else &tree;
        try testing.expectEqual(want, controlImage(c, &tree, &sg).ptr);
    }
}

test "finite_logits and contract_controls_greedy subgroup folds match 8-barrier trees bit-for-bit" {
    var id_perm: [256]usize = undefined;
    var rev_perm: [256]usize = undefined;
    var shuf_perm: [256]usize = undefined;
    for (0..256) |i| {
        id_perm[i] = i;
        rev_perm[i] = 255 - i;
        shuf_perm[i] = (i * 41 + 19) % 256;
    }
    const perms = [_]*const [256]usize{ &id_perm, &rev_perm, &shuf_perm };
    const widths = [_]usize{ 1, 4, 8, 16, 32, 64, 128, 256 };

    const alloc = testing.allocator;
    const lengths = [_]usize{ 1, 2, 255, 256, 4094, 4096, 4098 };
    for (lengths) |n| {
        const clean = try alloc.alloc(u16, n);
        defer alloc.free(clean);
        @memset(clean, 0xc000);
        if (n > 1) clean[n - 1] = 0xbf80;

        const with_nan = try alloc.alloc(u16, n);
        defer alloc.free(with_nan);
        @memset(with_nan, 0xc080);
        with_nan[n / 2] = 0x7fc0;
        if (n > 3) with_nan[n - 1] = 0x7f80;

        const all_nan = try alloc.alloc(u16, n);
        defer alloc.free(all_nan);
        @memset(all_nan, 0x7fc0);

        for ([_][]const u16{ clean, with_nan, all_nan }) |row| {
            const want_scan = finiteScanTree(row);
            const want_ctl = controlMaxTree(row);
            for (widths) |w| {
                for (perms) |perm| {
                    const got_scan = finiteScanSubgroup(row, w, perm);
                    try testing.expectEqual(want_scan, got_scan);
                    const got_ctl = controlMaxSubgroup(row, w, perm, false);
                    try testing.expectEqual(@as(u32, @bitCast(want_ctl)), @as(u32, @bitCast(got_ctl)));
                }
            }
        }
    }

    // Planted negative control: initializing inactive stage-2 lanes to 0.0 corrupts all-negative rows.
    const neg_row = [_]u16{ 0xc000, 0xc080, 0xc100, 0xbf80 };
    const exact_neg = controlMaxTree(&neg_row);
    const bad_neg = controlMaxSubgroup(&neg_row, 32, &id_perm, true);
    try testing.expectEqual(@as(f32, -1.0), exact_neg);
    try testing.expectEqual(@as(f32, 0.0), bad_neg);
}

test "finite_logits.comp and contract_controls_greedy.comp gate subgroup folds cleanly behind SUBGROUP_FOLD" {
    const sources = @import("vulkan_comp_sources");

    // finite_logits.comp already carries 0-barrier subgroup fold behind SUBGROUP_FOLD.
    const fl = sources.finite_logits;
    const fl_split = std.mem.indexOf(u8, fl, "#ifdef SUBGROUP_FOLD\n  // min/or are order-free") orelse return error.TestUnexpectedResult;
    const fl_alt = std.mem.indexOfPos(u8, fl, fl_split, "#else\n") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, fl[fl_split..fl_alt], "barrier();"));
    try testing.expect(std.mem.indexOf(u8, fl[fl_split..fl_alt], "subgroupMin(") != null);
    try testing.expect(std.mem.indexOf(u8, fl[fl_split..fl_alt], "subgroupOr(") != null);

    // contract_controls_greedy.comp replaces its 8-step tree (9 barriers) with a 1-barrier SUBGROUP_FOLD path.
    const ctl = sources.contract_controls_greedy;
    _ = std.mem.indexOf(u8, ctl, "#ifdef SUBGROUP_FOLD\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n#endif") orelse return error.TestUnexpectedResult;
    const split = std.mem.indexOf(u8, ctl, "#ifdef SUBGROUP_FOLD\n  float sg_m = subgroupMax(m);") orelse return error.TestUnexpectedResult;
    const alt = std.mem.indexOfPos(u8, ctl, split, "#else\n") orelse return error.TestUnexpectedResult;
    const end_if = std.mem.indexOfPos(u8, ctl, alt, "#endif") orelse return error.TestUnexpectedResult;
    const sg_branch = ctl[split..alt];
    const tree_branch = ctl[alt..end_if];
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, sg_branch, "barrier();"));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, sg_branch, "subgroupMax("));
    try testing.expect(std.mem.indexOf(u8, sg_branch, "gl_NumSubgroups") != null);
    try testing.expect(std.mem.indexOf(u8, sg_branch, "uintBitsToFloat(0xff800000u)") != null);
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, tree_branch, "subgroup"));
    try testing.expect(std.mem.indexOf(u8, tree_branch, "for (uint stride = 128u; stride > 0u; stride >>= 1u)") != null);
}
