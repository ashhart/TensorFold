//! TF_VULKAN_QMM_VEC4_SG: opt-in barrier-free ordered subgroup reduction for qmm_q4_vec4.comp.
const std = @import("std");
const environment = @import("sys").environment;

/// Device subgroup capabilities required by qmm_q4_vec4.comp -DSUBGROUP_FOLD at local size 256.
pub const Caps = struct {
    compute: bool,
    basic: bool,
    shuffle: bool,
    lanes32: bool,
};

pub const Path = enum { shared, subgroup };

/// Unset or 0 keeps the shared-memory barrier path; 1 opts into ordered subgroup shuffle; malformed refuses.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_QMM_VEC4_SG", raw, false);
}

/// Process setting read once when building Vulkan Stage 1 ops shader bundles.
pub fn fromProcess() bool {
    return enabled(environment.rawText("TF_VULKAN_QMM_VEC4_SG")) catch @panic("TF_VULKAN_QMM_VEC4_SG must be 0 or 1");
}

/// Only the opt-in publishes the subgroup image; capability fallback remains in selectImage.
pub fn bundle(sg: ?[]align(4) const u8, opt_in: bool) ?[]align(4) const u8 {
    return if (opt_in) sg else null;
}

/// Compute-stage BASIC + SHUFFLE and >=32 lanes per subgroup admit the 32-lane team shuffle gather.
pub fn admitted(c: Caps) bool {
    return c.compute and c.basic and c.shuffle and c.lanes32;
}

pub fn choose(on: bool, c: Caps, has_sg: bool) Path {
    return if (on and admitted(c) and has_sg) .subgroup else .shared;
}

pub fn selectImage(c: Caps, shared: []align(4) const u8, sg: ?[]align(4) const u8) []align(4) const u8 {
    return if (admitted(c)) sg orelse shared else shared;
}

fn bf16Store(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    const high: u32 = bits >> 16;
    if ((bits & 0x7f800000) == 0x7f800000 and (bits & 0x007fffff) != 0) {
        return @truncate(high | 0x0040);
    }
    const low: u32 = bits & 0xffff;
    const up = low > 0x8000 or (low == 0x8000 and (high & 1) != 0);
    return @truncate(high + @as(u32, if (up) 1 else 0));
}

fn widenBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const SimInputs = struct {
    x: []const u16,
    w: []const u32,
    scales: []const u16,
    biases: []const u16,
    m: usize,
    n: usize,
    k: usize,
    lhs_offset: usize = 0,
    rhs_offset: usize = 0,
    aux_offset: usize = 0,
    aux_size: usize = 0,
    output_offset: usize = 0,
};

fn computeLanePart(inp: SimInputs, output_index: usize, lane: usize) f32 {
    const count = inp.m * inp.n;
    if (output_index >= count) return 0.0;
    const row = output_index / inp.n;
    const col = output_index % inp.n;
    const words = inp.k / 8;
    const groups = inp.k / 64;
    const x_base = inp.lhs_offset + row * inp.k;
    const w_base = inp.rhs_offset + col * words;
    const sb_base = inp.aux_offset + col * groups;
    const b_base = inp.aux_size + col * groups;
    var part: f32 = 0.0;
    var i = lane;
    while (i < words) : (i += 32) {
        const word = inp.w[w_base + i];
        const g = i / 8;
        const s = widenBf16(inp.scales[sb_base + g]);
        const b = widenBf16(inp.biases[b_base + g]);
        for (0..8) |j| {
            const xv = widenBf16(inp.x[x_base + i * 8 + j]);
            const q: f32 = @floatFromInt((word >> @intCast(4 * j)) & 0xf);
            part += xv * (q * s + b);
        }
    }
    return part;
}

/// Host model of the #else shared-memory workgroup reduction (local_size_x = 256).
fn simShared(inp: SimInputs, out: []u16) void {
    const count = inp.m * inp.n;
    const wgs = (count + 7) / 8;
    for (0..wgs) |wg| {
        var partials: [256]f32 = undefined;
        for (0..256) |lid| {
            const out_idx = wg * 8 + lid / 32;
            partials[lid] = computeLanePart(inp, out_idx, lid % 32);
        }
        for (0..8) |team| {
            const out_idx = wg * 8 + team;
            if (out_idx >= count) continue;
            var acc: f32 = 0.0;
            for (0..32) |i| acc += partials[team * 32 + i];
            out[inp.output_offset + out_idx] = bf16Store(acc);
        }
    }
}

const MapMode = enum { subgroup_derived, buggy_local_id };

/// Host model of -DSUBGROUP_FOLD under arbitrary local-to-subgroup permutation `perm`.
fn simSubgroup(inp: SimInputs, sg_size: usize, perm: *const [256]u8, mode: MapMode, out: []u16) void {
    std.debug.assert(sg_size == 32 or sg_size == 64 or sg_size == 128 or sg_size == 256);
    const count = inp.m * inp.n;
    const wgs = (count + 7) / 8;
    for (0..wgs) |wg| {
        var sg_part: [256]f32 = undefined;
        var out_for_pos: [256]usize = undefined;
        var lane_for_pos: [256]usize = undefined;
        for (0..256) |lid| {
            const pos: usize = perm[lid];
            const sg_id = pos / sg_size;
            const sg_lane = pos % sg_size;
            const out_idx = switch (mode) {
                .subgroup_derived => wg * 8 + (sg_id * sg_size + sg_lane) / 32,
                .buggy_local_id => wg * 8 + lid / 32,
            };
            const lane = switch (mode) {
                .subgroup_derived => sg_lane & 31,
                .buggy_local_id => lid % 32,
            };
            sg_part[pos] = computeLanePart(inp, out_idx, lane);
            out_for_pos[pos] = out_idx;
            lane_for_pos[pos] = lane;
        }
        for (0..256) |pos| {
            if (lane_for_pos[pos] != 0 or out_for_pos[pos] >= count) continue;
            const sg_id = pos / sg_size;
            const sg_lane = pos % sg_size;
            const team_base = sg_lane & ~@as(usize, 31);
            var acc: f32 = 0.0;
            for (0..32) |i| acc += sg_part[sg_id * sg_size + team_base + i];
            out[inp.output_offset + out_for_pos[pos]] = bf16Store(acc);
        }
    }
}

/// Negative control: unordered butterfly (subgroupShuffleXor) changes summation order vs left-fold.
fn butterflyReduce(parts: *const [32]f32) f32 {
    var lanes = parts.*;
    var mask: usize = 16;
    while (mask > 0) : (mask >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lanes[l] + lanes[l ^ mask];
        lanes = next;
    }
    return lanes[0];
}

fn sharedReduce(parts: *const [32]f32) f32 {
    var acc: f32 = 0.0;
    for (parts) |v| acc += v;
    return acc;
}

const testing = std.testing;

test "TF_VULKAN_QMM_VEC4_SG: unset and 0 keep shared path, 1 opts in, malformed text refuses by name" {
    try testing.expect(!try enabled(null));
    try testing.expect(!try enabled("0"));
    try testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1\n", "-1" }) |raw|
        try testing.expectError(error.InvalidEnvironment, enabled(raw));
    const why = try environment.describe(testing.allocator, "TF_VULKAN_QMM_VEC4_SG", "2");
    defer testing.allocator.free(why);
    try testing.expect(std.mem.indexOf(u8, why, "TF_VULKAN_QMM_VEC4_SG=\"2\"") != null);
}

test "qmm_vec4_sg capability matrix selects subgroup image only when opted in and all four caps hold" {
    const shared align(4) = [_]u8{ 1, 0, 0, 0 };
    const sg align(4) = [_]u8{ 2, 0, 0, 0 };
    var bits: u5 = 0;
    while (bits < 16) : (bits += 1) {
        const c: Caps = .{
            .compute = bits & 1 != 0,
            .basic = bits & 2 != 0,
            .shuffle = bits & 4 != 0,
            .lanes32 = bits & 8 != 0,
        };
        for ([_]?[]const u8{ null, "0" }) |raw| {
            const opt = try enabled(raw);
            try testing.expectEqual(Path.shared, choose(opt, c, true));
            try testing.expectEqual(&shared, selectImage(c, &shared, bundle(&sg, opt)).ptr);
        }
        const opt1 = try enabled("1");
        const want_sg = bits == 15;
        try testing.expectEqual(if (want_sg) Path.subgroup else Path.shared, choose(opt1, c, true));
        try testing.expectEqual(Path.shared, choose(opt1, c, false));
        try testing.expectEqual(if (want_sg) &sg else &shared, selectImage(c, &shared, bundle(&sg, opt1)).ptr);
        try testing.expectEqual(&shared, selectImage(c, &shared, null).ptr);
    }
}

test "qmm_q4_vec4 subgroup-derived mapping matches shared-memory bit-for-bit across widths, permutations and edges" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x947ec429);
    const rnd = prng.random();

    // Build four local-to-subgroup permutations: identity, reversed, cross-team strided, and random.
    var perms: [4][256]u8 = undefined;
    for (0..256) |i| {
        perms[0][i] = @intCast(i);
        perms[1][i] = @intCast(255 - i);
        perms[2][i] = @intCast((i * 37) % 256);
        perms[3][i] = @intCast(i);
    }
    rnd.shuffle(u8, &perms[3]);

    const shapes = [_]struct { m: usize, n: usize, k: usize, loff: usize, roff: usize, aoff: usize, ooff: usize }{
        .{ .m = 1, .n = 1, .k = 64, .loff = 0, .roff = 0, .aoff = 0, .ooff = 0 },
        .{ .m = 1, .n = 7, .k = 64, .loff = 16, .roff = 8, .aoff = 2, .ooff = 3 },
        .{ .m = 2, .n = 9, .k = 128, .loff = 8, .roff = 16, .aoff = 4, .ooff = 5 },
        .{ .m = 3, .n = 17, .k = 256, .loff = 0, .roff = 0, .aoff = 0, .ooff = 1 },
    };

    for (shapes) |sh| {
        const words = sh.k / 8;
        const groups = sh.k / 64;
        const x = try a.alloc(u16, sh.loff + sh.m * sh.k);
        defer a.free(x);
        const w = try a.alloc(u32, sh.roff + sh.n * words);
        defer a.free(w);
        const scales = try a.alloc(u16, sh.aoff + sh.n * groups);
        defer a.free(scales);
        const biases = try a.alloc(u16, sh.aoff + sh.n * groups);
        defer a.free(biases);
        const out_shared = try a.alloc(u16, sh.ooff + sh.m * sh.n + 4);
        defer a.free(out_shared);
        const out_sg = try a.alloc(u16, out_shared.len);
        defer a.free(out_sg);

        for (x, 0..) |*v, i| v.* = switch (i % 11) {
            0 => 0x8000,
            1 => 0x0000,
            2 => 0x3f80,
            3 => 0x60ad,
            4 => 0xe0ad,
            else => bf16Store((rnd.float(f32) - 0.5) * 12.0),
        };
        for (w) |*v| v.* = rnd.int(u32);
        for (scales) |*v| v.* = bf16Store(0.25 + rnd.float(f32));
        for (biases) |*v| v.* = bf16Store((rnd.float(f32) - 0.5) * 0.5);
        // Inject +inf, -inf and NaN into distinct output rows to verify exact propagation.
        if (sh.m >= 2) {
            x[sh.loff + sh.k] = 0x7f80;
            if (sh.k >= 128) x[sh.loff + sh.k + 64] = 0x7fc0;
        }

        const inp: SimInputs = .{
            .x = x,
            .w = w,
            .scales = scales,
            .biases = biases,
            .m = sh.m,
            .n = sh.n,
            .k = sh.k,
            .lhs_offset = sh.loff,
            .rhs_offset = sh.roff,
            .aux_offset = sh.aoff,
            .aux_size = sh.aoff,
            .output_offset = sh.ooff,
        };
        @memset(out_shared, 0x7fc5);
        simShared(inp, out_shared);

        for ([_]usize{ 32, 64, 128, 256 }) |sg_size| {
            for (&perms) |*perm| {
                @memset(out_sg, 0x7fc5);
                simSubgroup(inp, sg_size, perm, .subgroup_derived, out_sg);
                try testing.expectEqualSlices(u16, out_shared, out_sg);
            }
        }
    }

    // Negative control 1: v1 local-ID mapping corrupts outputs under reversed lane permutation.
    var cancel_x: [256]u16 = @splat(0x0000);
    cancel_x[0] = bf16Store(1.0);
    cancel_x[8] = bf16Store(1.0e20);
    cancel_x[16] = bf16Store(-1.0e20);
    const cancel_w: [32]u32 = @splat(0x00000001);
    const cancel_s: [4]u16 = @splat(bf16Store(1.0));
    const cancel_b: [4]u16 = @splat(0x0000);
    const cancel_inp: SimInputs = .{ .x = &cancel_x, .w = &cancel_w, .scales = &cancel_s, .biases = &cancel_b, .m = 1, .n = 1, .k = 256 };
    var want_c: [1]u16 = .{0};
    var got_v2: [1]u16 = .{0};
    var got_v1: [1]u16 = .{0};
    simShared(cancel_inp, &want_c);
    simSubgroup(cancel_inp, 32, &perms[1], .subgroup_derived, &got_v2);
    simSubgroup(cancel_inp, 32, &perms[1], .buggy_local_id, &got_v1);
    try testing.expectEqual(want_c[0], got_v2[0]);
    try testing.expect(want_c[0] != got_v1[0]);

    // Negative control 2: unordered butterfly drifts on cancellation inputs.
    var parts: [32]f32 = @splat(0.0);
    parts[0] = 1.0;
    parts[1] = 1.0e20;
    parts[17] = -1.0e20;
    try testing.expectEqual(@as(f32, 0.0), sharedReduce(&parts));
    try testing.expectEqual(@as(f32, 1.0), butterflyReduce(&parts));
}

test "qmm_q4_vec4.comp derives team and lane from subgroup coordinates under SUBGROUP_FOLD and preserves default" {
    const src = @import("vulkan_comp_sources").qmm_q4_vec4;
    _ = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n#endif") orelse return error.TestUnexpectedResult;
    _ = std.mem.indexOf(u8, src, "#ifndef SUBGROUP_FOLD\nshared float team_partials[256];\n#endif") orelse return error.TestUnexpectedResult;
    // Subgroup path must derive logical team ownership and lane index directly from subgroup coordinates.
    _ = std.mem.indexOf(u8, src, "uint local_idx = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;") orelse return error.TestUnexpectedResult;
    _ = std.mem.indexOf(u8, src, "uint output_index = gl_WorkGroupID.x * (256u / team_lanes) + (local_idx / team_lanes);") orelse return error.TestUnexpectedResult;
    _ = std.mem.indexOf(u8, src, "uint lane = gl_SubgroupInvocationID & 31u;") orelse return error.TestUnexpectedResult;
    const split = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n  uint team_base = gl_SubgroupInvocationID & ~31u;") orelse return error.TestUnexpectedResult;
    const alt = std.mem.indexOfPos(u8, src, split, "#else\n") orelse return error.TestUnexpectedResult;
    const end_if = std.mem.indexOfPos(u8, src, alt, "#endif") orelse return error.TestUnexpectedResult;
    const sg_branch = src[split..alt];
    const shared_branch = src[alt..end_if];
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, sg_branch, "barrier();"));
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, sg_branch, "team_partials"));
    try testing.expect(std.mem.indexOf(u8, sg_branch, "subgroupShuffle(part, team_base + i)") != null);
    try testing.expectEqual(@as(usize, 0), std.mem.count(u8, shared_branch, "subgroup"));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, shared_branch, "barrier();"));
    try testing.expect(std.mem.indexOf(u8, shared_branch, "acc += team_partials[first + i];") != null);
}
