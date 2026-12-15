//! TF_VULKAN_TFQ6_PREPARE_SG: opt-in subgroup-folded max reduction for tfq6_a8_prepare.comp.
const std = @import("std");
const environment = @import("sys").environment;

/// Device subgroup capabilities required by tfq6_a8_prepare.comp -DSUBGROUP_FOLD.
pub const Caps = struct {
    compute: bool,
    basic: bool,
    arithmetic: bool,
};

pub const Path = enum { shared, subgroup };

/// Unset or 0 keeps the 7-barrier shared tree; 1 opts into the subgroup max fold; malformed text refuses.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_TFQ6_PREPARE_SG", raw, false);
}

/// Process setting read once when building TFP6 Vulkan prepare pipelines.
pub fn fromProcess() error{InvalidEnvironment}!bool {
    return enabled(environment.rawText("TF_VULKAN_TFQ6_PREPARE_SG"));
}

/// Compute-stage BASIC and ARITHMETIC subgroup ops admit subgroupMax at any subgroup width.
pub fn admitted(c: Caps) bool {
    return c.compute and c.basic and c.arithmetic;
}

/// Selects subgroup only when opted in, device-admitted, and both subgroup images are supplied.
pub fn choose(on: bool, c: Caps, has_sg_images: bool) Path {
    return if (on and admitted(c) and has_sg_images) .subgroup else .shared;
}

pub fn select(tree: []align(4) const u8, sg: ?[]align(4) const u8, path: Path) []align(4) const u8 {
    return switch (path) {
        .shared => tree,
        .subgroup => sg orelse tree,
    };
}

/// SPIR-V GLSL.std.450 FMax / OpGroupNonUniformFMax (NMax): non-NaN beats NaN, exact subnormals preserved.
fn spvFMax(a: f32, b: f32, flush_subnormals: bool) f32 {
    const x = if (flush_subnormals and @abs(a) < std.math.floatMin(f32)) @as(f32, 0.0) else a;
    const y = if (flush_subnormals and @abs(b) < std.math.floatMin(f32)) @as(f32, 0.0) else b;
    if (std.math.isNan(x)) return y;
    if (std.math.isNan(y)) return x;
    return if (x >= y) x else y;
}

/// Host model of tfq6_a8_common.glsl:tfq6_divide_rte for nonnegative IEEE binary32 operands.
fn divideRte(numerator: f32, denominator: f32) f32 {
    const a_bits: u32 = @bitCast(numerator);
    const b_bits: u32 = @bitCast(denominator);
    if (a_bits > 0x7f800000 or b_bits > 0x7f800000 or
        (a_bits == 0x7f800000 and b_bits == 0x7f800000) or (a_bits == 0 and b_bits == 0))
        return @bitCast(@as(u32, 0x7fc00000));
    if (a_bits == 0x7f800000 or b_bits == 0) return @bitCast(@as(u32, 0x7f800000));
    if (a_bits == 0 or b_bits == 0x7f800000) return 0.0;
    const exact: f64 = @as(f64, numerator) / @as(f64, denominator);
    return @floatCast(exact);
}

fn hadamard128(values: *[128]f32) void {
    for ([_]usize{ 4, 8, 16, 32, 64, 1, 2 }) |bit| {
        for (0..128) |i| {
            if (i & bit != 0) continue;
            const a = values[i];
            const b = values[i + bit];
            values[i] = a + b;
            values[i + bit] = a - b;
        }
    }
    for (values) |*v| v.* *= 0.08838834764831845;
}

/// Host model of the original 7-barrier 128-lane shared-memory max tree.
fn maxTree(mags: *const [128]f32) f32 {
    var m = mags.*;
    var step: usize = 64;
    while (step > 0) : (step >>= 1) {
        for (0..step) |lane| m[lane] = spvFMax(m[lane], m[lane + step], false);
    }
    return m[0];
}

/// Host model of the 1-barrier -DSUBGROUP_FOLD max reduction across any subgroup width and lane permutation.
fn maxSubgroup(
    mags: *const [128]f32,
    sg_size: usize,
    perm: *const [128]usize,
    zero_inactive_fault: bool,
    ftz_fault: bool,
) f32 {
    std.debug.assert(sg_size >= 1 and sg_size <= 128 and 128 % sg_size == 0);
    const num_sg = 128 / sg_size;
    var sg_mags: [128]f32 = undefined;
    for (0..num_sg) |sg| {
        var acc: f32 = std.math.nan(f32);
        for (0..sg_size) |inv| {
            const v = mags[perm[sg * sg_size + inv]];
            acc = if (inv == 0) v else spvFMax(acc, v, ftz_fault);
        }
        sg_mags[sg] = acc;
    }
    var final_max: f32 = std.math.nan(f32);
    for (0..sg_size) |inv| {
        var w_max: f32 = 0.0;
        var w_valid = false;
        var i = inv;
        while (i < num_sg) : (i += sg_size) {
            const v = sg_mags[i];
            w_max = if (w_valid) spvFMax(w_max, v, ftz_fault) else v;
            w_valid = true;
        }
        const inactive: f32 = if (zero_inactive_fault) 0.0 else @bitCast(@as(u32, 0x7fc00000));
        const lane_val = if (w_valid) w_max else inactive;
        final_max = if (inv == 0) lane_val else spvFMax(final_max, lane_val, ftz_fault);
    }
    return final_max;
}

const QuantOut = struct {
    scale_bits: u32,
    inv_bits: u32,
    q: [128]i8,
};

fn roundEven(x: f32) f32 {
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return if (@mod(f, 2.0) == 0.0) f else f + 1.0;
}

fn quantizeFromMax(had: *const [128]f32, max_mag: f32) QuantOut {
    const scale = divideRte(max_mag, 127.0);
    const inv: f32 = if (max_mag > 0.0) divideRte(1.0, scale) else 0.0;
    var q: [128]i8 = undefined;
    for (had, &q) |h, *out| {
        const scaled = h * inv;
        if (std.math.isNan(scaled)) {
            out.* = -127;
        } else {
            const clamped = std.math.clamp(roundEven(scaled), -127.0, 127.0);
            out.* = @intFromFloat(clamped);
        }
    }
    return .{ .scale_bits = @bitCast(scale), .inv_bits = @bitCast(inv), .q = q };
}

const testing = std.testing;

test "TF_VULKAN_TFQ6_PREPARE_SG: unset and 0 keep the tree, 1 opts in, malformed text refuses by name" {
    try testing.expect(!try enabled(null));
    try testing.expect(!try enabled("0"));
    try testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1\n", "-1" }) |raw|
        try testing.expectError(error.InvalidEnvironment, enabled(raw));
    const why = try environment.describe(testing.allocator, "TF_VULKAN_TFQ6_PREPARE_SG", "2");
    defer testing.allocator.free(why);
    try testing.expect(std.mem.indexOf(u8, why, "TF_VULKAN_TFQ6_PREPARE_SG=\"2\"") != null);
}

test "tfq6_prepare_sg capability matrix: selects subgroup only when opted in, admitted, and images exist" {
    const tree align(4) = [_]u8{ 1, 0, 0, 0 };
    const sg align(4) = [_]u8{ 2, 0, 0, 0 };
    var bits: u5 = 0;
    while (bits < 16) : (bits += 1) {
        const c: Caps = .{ .compute = bits & 1 != 0, .basic = bits & 2 != 0, .arithmetic = bits & 4 != 0 };
        const has_sg = bits & 8 != 0;
        for ([_]?[]const u8{ null, "0" }) |raw| {
            const path = choose(try enabled(raw), c, has_sg);
            try testing.expectEqual(Path.shared, path);
            try testing.expectEqual(&tree, select(&tree, if (has_sg) &sg else null, path).ptr);
        }
        const path1 = choose(try enabled("1"), c, has_sg);
        const want_sg = bits == 15;
        try testing.expectEqual(if (want_sg) Path.subgroup else Path.shared, path1);
        try testing.expectEqual(if (want_sg) &sg else &tree, select(&tree, if (has_sg) &sg else null, path1).ptr);
    }
}

test "tfq6_a8_prepare subgroup max matches 7-barrier tree bit-for-bit across widths, NaNs, subnormals, and zeros" {
    var id_perm: [128]usize = undefined;
    var rev_perm: [128]usize = undefined;
    var shuf_perm: [128]usize = undefined;
    for (0..128) |i| {
        id_perm[i] = i;
        rev_perm[i] = 127 - i;
        shuf_perm[i] = (i * 29 + 7) % 128;
    }
    const perms = [_]*const [128]usize{ &id_perm, &rev_perm, &shuf_perm };
    const widths = [_]usize{ 1, 4, 8, 16, 32, 64, 128 };

    var vectors: [8][128]f32 = undefined;
    // 0: all +0.0 and -0.0
    for (0..128) |i| vectors[0][i] = if (i % 2 == 0) 0.0 else -0.0;
    // 1: smallest positive and negative subnormals
    vectors[1] = @splat(0.0);
    vectors[1][17] = @bitCast(@as(u32, 0x00000001));
    vectors[1][93] = @bitCast(@as(u32, 0x80000003));
    // 2: largest subnormal mixed with zeros
    vectors[2] = @splat(-0.0);
    vectors[2][64] = @bitCast(@as(u32, 0x007fffff));
    // 3: single NaN input (spreads to all 128 lanes in Hadamard)
    vectors[3] = @splat(1.0);
    vectors[3][5] = std.math.nan(f32);
    // 4: all NaN directly
    vectors[4] = @splat(std.math.nan(f32));
    // 5: pair of +Inf inputs (Hadamard produces half +/-Inf and half NaN)
    vectors[5] = @splat(0.0);
    vectors[5][0] = std.math.inf(f32);
    vectors[5][4] = std.math.inf(f32);
    // 6: mixed finite normal values
    var prng = std.Random.DefaultPrng.init(0x7f6a8);
    const rnd = prng.random();
    for (0..128) |i| vectors[6][i] = (rnd.float(f32) * 2.0 - 1.0) * 19.5;
    // 7: extreme normal near FLT_MAX
    vectors[7] = @splat(0.0);
    vectors[7][127] = -3.4028234663852886e38;

    for (vectors) |orig| {
        var had = orig;
        hadamard128(&had);
        var mags: [128]f32 = undefined;
        for (had, &mags) |h, *m| m.* = @abs(h);

        const want_max = maxTree(&mags);
        const want_q = quantizeFromMax(&had, want_max);
        for (widths) |w| {
            for (perms) |perm| {
                const got_max = maxSubgroup(&mags, w, perm, false, false);
                const got_q = quantizeFromMax(&had, got_max);
                try testing.expectEqual(want_q.scale_bits, got_q.scale_bits);
                try testing.expectEqual(want_q.inv_bits, got_q.inv_bits);
                try testing.expectEqualSlices(i8, &want_q.q, &got_q.q);
            }
        }
    }

    // Planted negative control 1: initializing inactive stage-2 lanes with 0.0 corrupts all-NaN scale to 0.0.
    const all_nan: [128]f32 = @splat(std.math.nan(f32));
    const exact_nan = quantizeFromMax(&all_nan, maxTree(&all_nan));
    const bad_nan = quantizeFromMax(&all_nan, maxSubgroup(&all_nan, 64, &id_perm, true, false));
    try testing.expectEqual(@as(u32, 0x7fc00000), exact_nan.scale_bits);
    try testing.expectEqual(@as(u32, 0), bad_nan.scale_bits);
    try testing.expect(bad_nan.scale_bits != exact_nan.scale_bits);

    // Planted negative control 2: flushing subnormals to zero corrupts subnormal scale and quantized output.
    var sub_mags: [128]f32 = @splat(0.0);
    sub_mags[17] = @bitCast(@as(u32, 0x00400000));
    const exact_sub = quantizeFromMax(&sub_mags, maxTree(&sub_mags));
    const bad_sub = quantizeFromMax(&sub_mags, maxSubgroup(&sub_mags, 32, &id_perm, false, true));
    try testing.expect(exact_sub.scale_bits != 0);
    try testing.expectEqual(@as(u32, 0), bad_sub.scale_bits);
}

test "tfq6_a8_prepare.comp gates 2-barrier subgroup max fold behind SUBGROUP_FOLD and preserves default tree" {
    const src = @import("vulkan_comp_sources").tfq6_a8_prepare;
    _ = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n#endif") orelse return error.TestUnexpectedResult;
    const split = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n    float mag = abs(tfq6_hadamard[lane]);") orelse return error.TestUnexpectedResult;
    const alt = std.mem.indexOfPos(u8, src, split, "#else\n") orelse return error.TestUnexpectedResult;
    const end_if = std.mem.indexOfPos(u8, src, alt, "#endif") orelse return error.TestUnexpectedResult;
    const sg_branch = src[split..alt];
    const tree_branch = src[alt..end_if];
    // Subgroup fold replaces the 7-barrier tree (9 total barriers in the section) with 2 barriers total.
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, sg_branch, "barrier();"));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, sg_branch, "subgroupMax("));
    try testing.expect(std.mem.indexOf(u8, sg_branch, "uintBitsToFloat(0x7fc00000u)") != null);
    try testing.expect(std.mem.indexOf(u8, sg_branch, "gl_NumSubgroups") != null);
    // Default tree branch keeps zero subgroup calls and retains the exact 7-step shared-memory tree.
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, tree_branch, "subgroup"));
    try testing.expect(std.mem.indexOf(u8, tree_branch, "for (uint step = 64u; step > 0u; step >>= 1u)") != null);
}
