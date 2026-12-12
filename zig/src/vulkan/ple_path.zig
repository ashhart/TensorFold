//! TF_VULKAN_PLE_SHUFFLE: which qwen4_ple gate image runs; pure, so host-tested without a driver.
const std = @import("std");
const environment = @import("sys").environment;

/// qwen4_ple.comp's gate images: main's shared tree (-DQ4_PLE_GATE) and the butterfly (also -DQ4_PLE_SHUFFLE).
pub const Images = struct {
    shared: []align(4) const u8,
    shuffle: []align(4) const u8,
};

/// What the device reports for the shuffle image's needs at local size 512.
pub const Caps = struct {
    /// subgroupSupportedStages has the compute stage.
    compute: bool,
    /// subgroupSupportedOperations has BASIC and SHUFFLE.
    basic: bool,
    shuffle: bool,
    /// subgroup.lanes32 at {512, 1, 1}: each 32-lane span runs in one subgroup.
    lanes32: bool,
};

pub const Path = enum { shared, shuffle };

/// Unset or 0 keeps main's shared tree, 1 asks for the butterfly; blank or any other text is refused by name.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_PLE_SHUFFLE", raw, false);
}

/// The process's setting, read once when the Qwen4 PLE kernels are built.
pub fn fromProcess() error{InvalidEnvironment}!bool {
    return enabled(environment.rawText("TF_VULKAN_PLE_SHUFFLE"));
}

/// Every capability the shuffle image needs at local size 512. Width only: lane order is the opt-in's contract.
pub fn admitted(c: Caps) bool {
    return c.compute and c.basic and c.shuffle and c.lanes32;
}

/// The butterfly only when asked for and admitted; otherwise main's shared tree, never a refusal.
pub fn choose(on: bool, c: Caps) Path {
    return if (on and admitted(c)) .shuffle else .shared;
}

pub fn image(images: Images, path: Path) []align(4) const u8 {
    return switch (path) {
        .shared => images.shared,
        .shuffle => images.shuffle,
    };
}

const testing = std.testing;

fn capsFrom(bits: u4) Caps {
    return .{ .compute = bits & 1 != 0, .basic = bits & 2 != 0, .shuffle = bits & 4 != 0, .lanes32 = bits & 8 != 0 };
}

test "TF_VULKAN_PLE_SHUFFLE: unset and 0 keep main's tree, 1 opts in, malformed text is refused by name" {
    try testing.expect(!try enabled(null));
    try testing.expect(!try enabled("0"));
    try testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "01", " 1", "1\n", "-1" }) |raw|
        try testing.expectError(error.InvalidEnvironment, enabled(raw));
    const why = try environment.describe(testing.allocator, "TF_VULKAN_PLE_SHUFFLE", "2");
    defer testing.allocator.free(why);
    try testing.expect(std.mem.indexOf(u8, why, "TF_VULKAN_PLE_SHUFFLE=\"2\"") != null);
}

test "the PLE gate takes main's image unless asked for and every capability is present, and never refuses" {
    const words = [2][1]u32{ .{1}, .{2} };
    const set: Images = .{ .shared = std.mem.sliceAsBytes(&words[0]), .shuffle = std.mem.sliceAsBytes(&words[1]) };
    var bits: u5 = 0;
    while (bits < 16) : (bits += 1) {
        const c = capsFrom(@intCast(bits));
        // Absent and 0 select main's image by identity on every device, admitted or not.
        for ([_]?[]const u8{ null, "0" }) |raw|
            try testing.expectEqual(set.shared.ptr, image(set, choose(try enabled(raw), c)).ptr);
        // 1 selects the butterfly only with all four; any one missing falls back to main's tree.
        const want = if (bits == 15) set.shuffle.ptr else set.shared.ptr;
        try testing.expectEqual(want, image(set, choose(try enabled("1"), c)).ptr);
    }
}

/// Host model of the GLSL: main's local-ID tree, and the butterfly with `lane_of` placing local IDs in lanes.
fn treeRoot(v: *const [32]f32) f32 {
    var p = v.*;
    var span: usize = 16;
    while (span > 0) : (span >>= 1) for (0..span) |t| {
        p[t] = p[t] + p[t + span];
    };
    return p[0];
}

fn butterflyRoot(v: *const [32]f32, lane_of: *const [32]u5) f32 {
    var lanes: [32]f32 = undefined;
    for (v, lane_of) |x, l| lanes[l] = x;
    var span: u5 = 16;
    while (span > 0) : (span >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lanes[l] + lanes[@as(u5, @intCast(l)) ^ span];
        lanes = next;
    }
    // Local ID 0 stores its block's root, as `(t & 31u) == 0u` does.
    return lanes[lane_of[0]];
}

test "model: in-order lanes give the tree's bits; a lane order the width checks allow changes them" {
    var id: [32]u5 = undefined;
    var rot: [32]u5 = undefined;
    for (&id, &rot, 0..) |*l, *r, i| {
        l.* = @intCast(i);
        r.* = @intCast(i);
    }
    // Local IDs 1 and 2 in each other's lanes: same width, other pairs. (A rotation keeps the tree's groups.)
    std.mem.swap(u5, &rot[1], &rot[2]);
    var prng = std.Random.DefaultPrng.init(7645);
    const random = prng.random();
    var changed: usize = 0;
    for (0..64) |case| {
        var v: [32]f32 = undefined;
        // Signed values over 2^-60..2^60 with zeros, subnormals and cancelling pairs mixed in.
        for (&v, 0..) |*x, i| x.* = switch ((case + i) % 11) {
            0 => -0.0,
            1 => 3.0e-39,
            2 => if (i > 0) -v[i - 1] else 1.0,
            else => (random.float(f32) - 0.5) * std.math.ldexp(@as(f32, 1.0), random.intRangeAtMost(i32, -60, 60)),
        };
        try testing.expectEqual(@as(u32, @bitCast(treeRoot(&v))), @as(u32, @bitCast(butterflyRoot(&v, &id))));
        if (@as(u32, @bitCast(treeRoot(&v))) != @as(u32, @bitCast(butterflyRoot(&v, &rot)))) changed += 1;
    }
    try testing.expect(changed > 0);
}

test "qwen4_ple.comp: the default gate is main's shared tree; only -DQ4_PLE_SHUFFLE uses subgroup ops" {
    const src = @import("vulkan_comp_sources").qwen4_ple;
    const main_tree =
        \\shared float partial[512];
        \\
        \\float orderedSum(float v) {
        \\    uint t = gl_LocalInvocationID.x;
        \\    partial[t] = v;
        \\    barrier();
        \\    for (uint span = 16u; span > 0u; span >>= 1u) {
        \\        if ((t & 31u) < span) {
        \\            precise float pair = partial[t] + partial[t + span];
        \\            partial[t] = pair;
        \\        }
        \\        barrier();
        \\    }
        \\    precise float total = 0.0;
        \\    for (uint warp = 0u; warp < 16u; ++warp) total += partial[warp * 32u];
        \\    barrier();
        \\    return total;
        \\}
        \\#endif
    ;
    const split = std.mem.indexOf(u8, src, "#if defined(Q4_PLE_SHUFFLE)\n") orelse return error.TestUnexpectedResult;
    const other = std.mem.indexOfPos(u8, src, split, "#else\n") orelse return error.TestUnexpectedResult;
    const shuffle = src[split..other];
    try testing.expect(std.mem.indexOfPos(u8, src, other, main_tree) != null);
    try testing.expect(std.mem.indexOf(u8, shuffle, "precise float pair = s + subgroupShuffleXor(s, span);") != null);
    try testing.expect(std.mem.indexOf(u8, shuffle, "if ((t & 31u) == 0u) partial[t >> 5u] = s;") != null);
    // The extension and every subgroup call sit behind the define, so the default image needs no subgroup support.
    try testing.expect(std.mem.indexOf(u8, src, "#if defined(Q4_PLE_GATE) && defined(Q4_PLE_SHUFFLE)\n#extension GL_KHR_shader_subgroup_shuffle : require\n#endif") != null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "subgroupShuffleXor"));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "GL_KHR_shader_subgroup"));
}
