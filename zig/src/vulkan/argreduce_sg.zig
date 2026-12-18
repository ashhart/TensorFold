//! TF_VULKAN_ARGREDUCE_SG: opt-in subgroup-folded argreduce images and exact tie/NaN host models.
const std = @import("std");
const environment = @import("sys").environment;

/// Device subgroup capabilities required by argreduce_chunk/combine -DSUBGROUP_FOLD.
pub const Caps = struct {
    compute: bool,
    basic: bool,
    arithmetic: bool,
};

pub const Path = enum { tree, subgroup };

/// Unset or 0 keeps the shared-memory tree; 1 publishes the subgroup-folded images; malformed text refuses.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_ARGREDUCE_SG", raw, false);
}

/// Process setting read once when building a Vulkan greedy shader bundle.
pub fn fromProcess() bool {
    return enabled(environment.rawText("TF_VULKAN_ARGREDUCE_SG")) catch @panic("TF_VULKAN_ARGREDUCE_SG must be 0 or 1");
}

/// Only the opt-in publishes a subgroup image; capability fallback remains in selectImage.
pub fn bundle(sg: ?[]align(4) const u8, opt_in: bool) ?[]align(4) const u8 {
    return if (opt_in) sg else null;
}

/// Compute-stage BASIC and ARITHMETIC subgroup ops admit subgroupMax/subgroupMin at any subgroup width.
pub fn admitted(c: Caps) bool {
    return c.compute and c.basic and c.arithmetic;
}

pub fn choose(on: bool, c: Caps) Path {
    return if (on and admitted(c)) .subgroup else .tree;
}

pub fn selectImage(c: Caps, tree: []align(4) const u8, sg: ?[]align(4) const u8) []align(4) const u8 {
    return if (admitted(c)) sg orelse tree else tree;
}

const Pair = struct { val: f32, idx: u32 };
const neg_flt_max: f32 = -3.4028234663852886e38;
const sentinel: Pair = .{ .val = neg_flt_max, .idx = std.math.maxInt(u32) };

fn beats(cand: Pair, cur: Pair) bool {
    return cand.val > cur.val or (cand.val == cur.val and cand.idx < cur.idx);
}

/// SPIR-V OpGroupNonUniformFMax (NMax) semantics: non-NaN beats NaN, +0/-0 compare equal.
fn spvFMax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return b;
    if (std.math.isNan(b)) return a;
    return if (a >= b) a else b;
}

/// Host model of the 8-barrier 256-lane shared-memory tree in argreduce_chunk / argreduce_combine.
fn reduceTree(lanes: *const [256]Pair) Pair {
    var s = lanes.*;
    var st: usize = 128;
    while (st > 0) : (st >>= 1) {
        for (0..st) |lid| {
            if (beats(s[lid + st], s[lid])) s[lid] = s[lid + st];
        }
    }
    return s[0];
}

/// Host model of the 1-barrier -DSUBGROUP_FOLD reduction for any subgroup width and lane permutation.
fn reduceSubgroup(lanes: *const [256]Pair, sg_size: usize, perm: *const [256]usize, drop_tie: bool, drop_mask: bool) Pair {
    std.debug.assert(sg_size >= 1 and sg_size <= 256 and 256 % sg_size == 0);
    const num_sg = 256 / sg_size;
    var sg_out: [256]Pair = undefined;
    for (0..num_sg) |sg| {
        var sg_val: f32 = std.math.nan(f32);
        for (0..sg_size) |inv| {
            const p = lanes[perm[sg * sg_size + inv]];
            sg_val = if (inv == 0) p.val else spvFMax(sg_val, p.val);
        }
        var sg_idx: u32 = std.math.maxInt(u32);
        for (0..sg_size) |inv| {
            const p = lanes[perm[sg * sg_size + inv]];
            const contrib = if (drop_mask)
                p.idx
            else if (drop_tie)
                (if (p.val > sg_val) p.idx else std.math.maxInt(u32))
            else
                (if (p.val == sg_val) p.idx else std.math.maxInt(u32));
            sg_idx = @min(sg_idx, contrib);
        }
        sg_out[sg] = .{ .val = sg_val, .idx = sg_idx };
    }
    // Subgroup 0 folds all num_sg winners with strided loop and final subgroupMax/subgroupMin.
    var w: [256]Pair = @splat(sentinel);
    for (0..sg_size) |inv| {
        var acc = sentinel;
        var i = inv;
        while (i < num_sg) : (i += sg_size) {
            if (beats(sg_out[i], acc)) acc = sg_out[i];
        }
        w[inv] = acc;
    }
    var final_val: f32 = std.math.nan(f32);
    for (0..sg_size) |inv| {
        final_val = if (inv == 0) w[inv].val else spvFMax(final_val, w[inv].val);
    }
    var final_idx: u32 = std.math.maxInt(u32);
    for (0..sg_size) |inv| {
        const contrib = if (drop_mask)
            w[inv].idx
        else if (drop_tie)
            (if (w[inv].val > final_val) w[inv].idx else std.math.maxInt(u32))
        else
            (if (w[inv].val == final_val) w[inv].idx else std.math.maxInt(u32));
        final_idx = @min(final_idx, contrib);
    }
    return .{ .val = final_val, .idx = final_idx };
}

/// Scans a slice of BF16-widened logits into 256 per-lane winners exactly as argreduce_chunk does.
fn scanChunkLanes(logits: []const f32, start: u32, end: u32) [256]Pair {
    var lanes: [256]Pair = @splat(sentinel);
    for (0..256) |lid| {
        var best = sentinel;
        var i: u32 = start + @as(u32, @intCast(lid));
        while (i < end) : (i += 256) {
            const cand: Pair = .{ .val = logits[i], .idx = i };
            if (beats(cand, best)) best = cand;
        }
        lanes[lid] = best;
    }
    return lanes;
}

const testing = std.testing;

test "TF_VULKAN_ARGREDUCE_SG: unset and 0 keep the tree, 1 opts in, malformed text refuses by name" {
    try testing.expect(!try enabled(null));
    try testing.expect(!try enabled("0"));
    try testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1\n", "-1" }) |raw|
        try testing.expectError(error.InvalidEnvironment, enabled(raw));
    const why = try environment.describe(testing.allocator, "TF_VULKAN_ARGREDUCE_SG", "2");
    defer testing.allocator.free(why);
    try testing.expect(std.mem.indexOf(u8, why, "TF_VULKAN_ARGREDUCE_SG=\"2\"") != null);
}

test "argreduce_sg capability matrix: selects subgroup only when opt-in and compute basic+arithmetic hold" {
    const tree align(4) = [_]u8{ 1, 0, 0, 0 };
    const sg align(4) = [_]u8{ 2, 0, 0, 0 };
    var bits: u4 = 0;
    while (bits < 8) : (bits += 1) {
        const c: Caps = .{ .compute = bits & 1 != 0, .basic = bits & 2 != 0, .arithmetic = bits & 4 != 0 };
        for ([_]?[]const u8{ null, "0" }) |raw| {
            const opt = try enabled(raw);
            try testing.expectEqual(Path.tree, choose(opt, c));
            try testing.expectEqual(&tree, selectImage(c, &tree, bundle(&sg, opt)).ptr);
        }
        const opt1 = try enabled("1");
        const want_sg = bits == 7;
        try testing.expectEqual(if (want_sg) Path.subgroup else Path.tree, choose(opt1, c));
        try testing.expectEqual(if (want_sg) &sg else &tree, selectImage(c, &tree, bundle(&sg, opt1)).ptr);
        try testing.expectEqual(&tree, selectImage(c, &tree, null).ptr);
    }
}

test "argreduce subgroup fold matches 8-barrier tree across all widths, permutations, ties, signed zeros, and NaNs" {
    var id_perm: [256]usize = undefined;
    var rev_perm: [256]usize = undefined;
    var shuf_perm: [256]usize = undefined;
    for (0..256) |i| {
        id_perm[i] = i;
        rev_perm[i] = 255 - i;
        shuf_perm[i] = (i * 37 + 13) % 256;
    }
    const perms = [_]*const [256]usize{ &id_perm, &rev_perm, &shuf_perm };
    const widths = [_]usize{ 1, 4, 8, 16, 32, 64, 128, 256 };

    const alloc = testing.allocator;
    const lengths = [_]u32{ 1, 2, 7, 255, 256, 257, 4094, 4096, 4098 };
    for (lengths) |n| {
        const row = try alloc.alloc(f32, n);
        defer alloc.free(row);
        // Case 1: signed-zero tie (+0.0 and -0.0) across boundaries must pick lowest global index.
        @memset(row, -1.0);
        row[0] = -0.0;
        if (n > 1) row[n - 1] = 0.0;
        if (n > 257) row[257] = 0.0;

        // Case 2: mixed NaNs with real values; NaNs never win in chunk scan.
        const nan_row = try alloc.alloc(f32, n);
        defer alloc.free(nan_row);
        @memset(nan_row, std.math.nan(f32));
        nan_row[n / 2] = -3.4028234663852886e38;
        if (n > 3) nan_row[n - 2] = -12.5;

        // Case 3: all-NaN row must return exact sentinel index 0xffffffff.
        const all_nan = try alloc.alloc(f32, n);
        defer alloc.free(all_nan);
        @memset(all_nan, std.math.nan(f32));

        // Case 4: multi-way ties at +Inf, subnormal, and -FLT_MAX.
        const tie_row = try alloc.alloc(f32, n);
        defer alloc.free(tie_row);
        @memset(tie_row, -3.4028234663852886e38);
        if (n > 5) {
            tie_row[5] = 1.40129846e-45;
            tie_row[n - 1] = 1.40129846e-45;
        }

        const rows = [_][]const f32{ row, nan_row, all_nan, tie_row };
        for (rows) |logits| {
            const chunks = (n + 4095) / 4096;
            var tree_partials: [256]Pair = @splat(sentinel);
            for (0..chunks) |ch| {
                const start: u32 = @intCast(ch * 4096);
                const end: u32 = @min(start + 4096, n);
                const lanes = scanChunkLanes(logits, start, end);
                const want = reduceTree(&lanes);
                tree_partials[ch] = want;
                for (widths) |w| {
                    for (perms) |perm| {
                        const got = reduceSubgroup(&lanes, w, perm, false, false);
                        try testing.expectEqual(want.idx, got.idx);
                        try testing.expectEqual(want.val == got.val, true);
                    }
                }
            }
            const want_final = reduceTree(&tree_partials);
            for (widths) |w| {
                for (perms) |perm| {
                    const got_final = reduceSubgroup(&tree_partials, w, perm, false, false);
                    try testing.expectEqual(want_final.idx, got_final.idx);
                }
            }
        }
    }

    // Planted negative controls: omitting tie-check or sentinel mask breaks exactness.
    var tied: [256]Pair = @splat(sentinel);
    tied[10] = .{ .val = 1.0, .idx = 10 };
    tied[20] = .{ .val = 3.5, .idx = 200 };
    tied[70] = .{ .val = 3.5, .idx = 42 };
    const exact = reduceTree(&tied);
    try testing.expectEqual(@as(u32, 42), exact.idx);
    try testing.expectEqual(@as(u32, 42), reduceSubgroup(&tied, 32, &id_perm, false, false).idx);
    try testing.expect(reduceSubgroup(&tied, 32, &id_perm, true, false).idx != exact.idx);
    try testing.expect(reduceSubgroup(&tied, 32, &id_perm, false, true).idx != exact.idx);
}

test "argreduce_chunk.comp and argreduce_combine.comp gate 1-barrier subgroup fold behind SUBGROUP_FOLD" {
    const sources = @import("vulkan_comp_sources");
    for ([_][]const u8{ sources.argreduce_chunk, sources.argreduce_combine }) |src| {
        const ext_pos = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n#endif") orelse return error.TestUnexpectedResult;
        _ = ext_pos;
        const split = std.mem.indexOf(u8, src, "#ifdef SUBGROUP_FOLD\n    float sg_val = subgroupMax(") orelse return error.TestUnexpectedResult;
        const alt = std.mem.indexOfPos(u8, src, split, "#else\n") orelse return error.TestUnexpectedResult;
        const end_if = std.mem.indexOfPos(u8, src, alt, "#endif") orelse return error.TestUnexpectedResult;
        const sg_branch = src[split..alt];
        const tree_branch = src[alt..end_if];
        // Subgroup fold uses exactly one barrier, subgroupMax/subgroupMin tie-break, and strided cross-subgroup fold.
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, sg_branch, "barrier();"));
        try testing.expectEqual(@as(usize, 2), std.mem.count(u8, sg_branch, "subgroupMax("));
        try testing.expectEqual(@as(usize, 2), std.mem.count(u8, sg_branch, "subgroupMin("));
        try testing.expect(std.mem.indexOf(u8, sg_branch, "gl_NumSubgroups") != null);
        try testing.expect(std.mem.indexOf(u8, sg_branch, "gl_SubgroupSize") != null);
        // Default tree branch keeps zero subgroup calls and retains the 8-step shared-memory tree intact.
        try testing.expectEqual(@as(usize, 0), std.mem.count(u8, tree_branch, "subgroup"));
        try testing.expect(std.mem.indexOf(u8, tree_branch, "for (uint st = 128u; st > 0u; st >>= 1u)") != null);
    }
}

fn scanCombineLanes(partials: []const Pair) [256]Pair {
    var lanes: [256]Pair = @splat(sentinel);
    for (&lanes, 0..) |*best, lid| {
        var i = lid;
        while (i < partials.len) : (i += 256) {
            if (beats(partials[i], best.*)) best.* = partials[i];
        }
    }
    return lanes;
}

test "argreduce combine striding covers more than 256 partials with exact tree and subgroup ties" {
    var identity: [256]usize = undefined;
    var shuffled: [256]usize = undefined;
    for (0..256) |i| {
        identity[i] = i;
        shuffled[i] = (i * 37 + 13) % 256;
    }
    const widths = [_]usize{ 1, 4, 8, 16, 32, 64, 128, 256 };
    const perms = [_]*const [256]usize{ &identity, &shuffled };
    var storage: [1025]Pair = undefined;
    for ([_]usize{ 0, 1, 255, 256, 257, 511, 512, 513, 769, 1025 }) |n| {
        const partials = storage[0..n];
        for (0..5) |scenario| {
            @memset(partials, sentinel);
            if (n != 0) switch (scenario) {
                0 => {
                    for (partials, 0..) |*p, i| p.* = .{ .val = @floatFromInt(i % 19), .idx = @intCast(n - i) };
                    partials[n - 1] = .{ .val = 100.0, .idx = 900 };
                },
                1, 2 => {
                    const value: f32 = if (scenario == 1) 0.0 else std.math.inf(f32);
                    partials[0] = .{ .val = value, .idx = 800 };
                    partials[n - 1] = .{ .val = value, .idx = 7 };
                    if (scenario == 1) partials[n - 1].val = -0.0;
                },
                3 => {
                    @memset(partials, .{ .val = std.math.nan(f32), .idx = 0 });
                    partials[n - 1] = .{ .val = neg_flt_max, .idx = 3 };
                },
                else => {},
            };
            var want = sentinel;
            for (partials) |p| {
                if (beats(p, want)) want = p;
            }
            const lanes = scanCombineLanes(partials);
            const tree = reduceTree(&lanes);
            try testing.expectEqual(want.idx, tree.idx);
            try testing.expectEqual(want.val, tree.val);
            for (widths) |width| for (perms) |perm| {
                const got = reduceSubgroup(&lanes, width, perm, false, false);
                try testing.expectEqual(want.idx, got.idx);
                try testing.expectEqual(want.val, got.val);
            };
            if (n > 256 and scenario < 3) {
                const truncated = scanCombineLanes(partials[0..256]);
                try testing.expect(reduceTree(&truncated).idx != want.idx);
                for (widths) |width| {
                    try testing.expect(reduceSubgroup(&truncated, width, &identity, false, false).idx != want.idx);
                }
            }
        }
    }
}

test "argreduce_combine.comp scans strided partials before either reduction branch" {
    const src = @import("vulkan_comp_sources").argreduce_combine;
    const loop = std.mem.indexOf(u8, src, "for (uint i = lid; i < params.matrix_n; i += 256u)") orelse
        return error.MissingCombineStride;
    const split = std.mem.indexOfPos(u8, src, loop, "#ifdef SUBGROUP_FOLD") orelse return error.MissingFold;
    const scan = src[loop..split];
    for ([_][]const u8{
        "pbuf.v[i].val",                                 "pbuf.v[i].idx",
        "val > best || (val == best && idx < best_idx)", "best = val;",
        "best_idx = idx;",
    }) |needle| try testing.expect(std.mem.indexOf(u8, scan, needle) != null);
    try testing.expect(std.mem.indexOf(u8, src, "pbuf.v[lid]") == null);
}
