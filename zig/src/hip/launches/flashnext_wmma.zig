//! Which Flash Next indexer score kernel a call takes under TF_HIP_IDX_WMMA; every other case keeps the fp32 kernels.
const std = @import("std");

/// The score kernels a call can take.
pub const Path = enum { fp32, small, tiles };

/// Number of pooled blocks per workgroup for the plain and tree FP32 scorers.
pub fn fp32Tile(arch: []const u8, kind: c_int, heads: c_int, dims: c_int, blocks: c_int) usize {
    if (heads != 4 or dims != 128 or (kind != 1 and kind != 2)) return 8;
    return if (std.mem.eql(u8, arch, "gfx1151") and blocks > 4096) 64 else 8;
}

test "Flash Next FP32 scores: only the gfx1151 four-head layout groups long key tiles" {
    for ([_]c_int{ 1, 2 }) |kind| {
        try std.testing.expectEqual(8, fp32Tile("gfx1151", kind, 4, 128, 4096));
        try std.testing.expectEqual(64, fp32Tile("gfx1151", kind, 4, 128, 4097));
        try std.testing.expectEqual(64, fp32Tile("gfx1151", kind, 4, 128, 66576));
        try std.testing.expectEqual(8, fp32Tile("gfx1151", kind, 3, 128, 8192));
        try std.testing.expectEqual(8, fp32Tile("gfx1151", kind, 4, 64, 8192));
        for ([_][]const u8{ "gfx1030", "gfx1100", "gfx1150", "gfx1201", "gfx942" }) |arch| {
            try std.testing.expectEqual(8, fp32Tile(arch, kind, 4, 128, 8192));
        }
    }
    try std.testing.expectEqual(8, fp32Tile("gfx1151", 0, 4, 128, 8192));
}

/// A score call's facts the choice reads; addresses are the device pointers' values, 0 for none.
pub const Call = struct {
    fuse: bool,
    has_wmma: bool,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    dims: c_int,
    q: u64,
    pooled: u64,
    row_pooled: u64 = 0,
    ratio: c_int = 0,
};

/// A loaded launcher has WMMA scores only with the opt-in, matrix units, and matrix products not forced off.
pub fn enabled(idx_wmma: bool, chip: @import("../caps.zig").Matrix, products: @import("affine.zig").Matrix) bool {
    return idx_wmma and chip != .none and products != .off;
}

/// BF16 pooled keys, 4 index heads of 128 dims, at least one row and 16-byte aligned operands, on the fused kernels.
fn eligible(c: Call) bool {
    return c.fuse and c.has_wmma and c.kind == 2 and c.dims == 128 and c.heads == 4 and c.rows > 0 and ((c.q | c.pooled) & 15) == 0;
}

/// Prompt and plain decode scores: the small-row kernel up to 16 rows, the tiled one above.
pub fn plain(c: Call) Path {
    if (!eligible(c)) return .fp32;
    return if (c.rows <= 16) .small else .tiles;
}

/// Tree decode scores: the small-row kernel only, for 1-16 rows, a positive ratio and aligned per-row blocks.
pub fn tree(c: Call) Path {
    if (!eligible(c) or c.rows > 16 or c.ratio <= 0 or (c.row_pooled & 15) != 0) return .fp32;
    return .small;
}

const base: Call = .{ .fuse = true, .has_wmma = true, .kind = 2, .rows = 9, .heads = 4, .dims = 128, .q = 0x1000, .pooled = 0x2000, .row_pooled = 0x3000, .ratio = 4 };

fn with(comptime field: []const u8, value: anytype) Call {
    var c = base;
    @field(c, field) = value;
    return c;
}

test "Flash Next WMMA scores: eligible calls take the small or tiled kernel, plain and tree alike" {
    try std.testing.expectEqual(Path.small, plain(base));
    try std.testing.expectEqual(Path.small, tree(base));
    try std.testing.expectEqual(Path.small, plain(with("rows", 16)));
    try std.testing.expectEqual(Path.small, tree(with("rows", 16)));
    try std.testing.expectEqual(Path.small, plain(with("rows", 1)));
    try std.testing.expectEqual(Path.tiles, plain(with("rows", 17)));
    try std.testing.expectEqual(Path.small, tree(with("row_pooled", 0)));
}

test "Flash Next WMMA scores: every ineligible call keeps the fp32 kernel" {
    const off = [_]Call{
        with("has_wmma", false),
        with("fuse", false),
        with("kind", 0),
        with("kind", 1),
        with("heads", 8),
        with("dims", 64),
        with("rows", 0),
        with("q", 0x1008),
        with("pooled", 0x2004),
    };
    for (off) |c| {
        try std.testing.expectEqual(Path.fp32, plain(c));
        try std.testing.expectEqual(Path.fp32, tree(c));
    }
    try std.testing.expectEqual(Path.fp32, tree(with("rows", 17)));
    try std.testing.expectEqual(Path.fp32, tree(with("ratio", 0)));
    try std.testing.expectEqual(Path.fp32, tree(with("row_pooled", 0x3002)));
    try std.testing.expectEqual(Path.small, plain(with("row_pooled", 0x3002)));
}

test "Flash Next WMMA scores: the opt-in reaches dispatch only on matrix chips with matrix products allowed" {
    const caps = @import("../caps.zig");
    const Policy = @import("../policy.zig").Policy;
    const Case = struct { text: ?[]const u8, on: bool };
    const cases = [_]Case{
        .{ .text = null, .on = false },
        .{ .text = "", .on = false },
        .{ .text = "0", .on = false },
        .{ .text = "1", .on = true },
    };
    for (cases) |case| {
        var notes: Policy.Notes = .{};
        const p = if (case.text) |text| try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_IDX_WMMA", text }} }, &notes) else try Policy.resolve("", .none, &notes);
        const choices = p.choices();
        for ([_][]const u8{ "gfx1100", "gfx1151", "gfx1201" }) |arch| {
            const has = enabled(choices.idx_wmma, caps.Caps.of(arch).?.matrix, choices.products.matrix);
            try std.testing.expectEqual(case.on, has);
            try std.testing.expectEqual(if (case.on) Path.small else Path.fp32, tree(with("has_wmma", has)));
        }
        // gfx10 has no matrix units: the opt-in leaves its scores on fp32.
        try std.testing.expect(!enabled(choices.idx_wmma, caps.Caps.of("gfx1030").?.matrix, choices.products.matrix));
        // matrix=off forces the fp32 scores; fuse=reference leaves no fused launcher to take WMMA.
        var notes_off: Policy.Notes = .{};
        const vars = if (case.text) |text| &[_][2][]const u8{.{ "TF_HIP_IDX_WMMA", text }} else &[_][2][]const u8{};
        const forced = try Policy.resolve("matrix=off", .{ .vars = vars }, &notes_off);
        try std.testing.expect(!enabled(forced.choices().idx_wmma, .wmma11, forced.choices().products.matrix));
        var notes_ref: Policy.Notes = .{};
        const reference = try Policy.resolve("fuse=reference", .{ .vars = vars }, &notes_ref);
        try std.testing.expect(!reference.choices().fuse);
        try std.testing.expectEqual(Path.fp32, plain(with("fuse", reference.choices().fuse)));
    }
    for ([_][]const u8{ " ", " 1", "1 ", "\t1", "on", "true", "01", "2" }) |text| {
        var notes: Policy.Notes = .{};
        try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_IDX_WMMA", text }} }, &notes));
    }
}
