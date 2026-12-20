//! An EXL3 target whose drafter stays in the release's formats, on the host: storage admission and placement.
const std = @import("std");
const host = @import("dsv41");
const admission = @import("load_admission.zig");
const dspark_head = @import("dspark_head.zig");
const weights = @import("weights.zig");
const x3w = @import("weights_exl3.zig");
const fx = @import("exl3_fixture.zig");

const testing = std.testing;
const Config = host.config.Config;
const Ids = host.config.Ids;
const Format = host.config.Format;

/// One trellis layer and `blocks` DSpark blocks of 8 experts, every linear a multiple of 128.
fn tiny(blocks: u32) Config {
    return .{
        .format = .exl3,
        .vocab = 128,
        .hidden = 128,
        .layers = 1,
        .heads = 1,
        .head_dim = 128,
        .q_lora = 128,
        .o_lora = 128,
        .o_groups = 1,
        .experts = 8,
        .topk = 2,
        .expert_width = 128,
        .mtp_layers = blocks,
        .dspark_targets = Ids.of(&.{0}),
        .dspark_experts = 8,
        .dspark_topk = 2,
        .dspark_block = 5,
        .compress_ratios = Ids.of(&.{0}),
        .engram_layers = Ids.of(&.{}),
    };
}

/// A synthetic pack's tensors, their names and shapes in `a`.
const Build = struct {
    a: std.mem.Allocator,
    c: Config,
    ts: std.ArrayList(fx.Tensor) = .empty,
    turn: usize = 0,

    fn add(b: *Build, comptime fmt: []const u8, args: anytype, dtype: []const u8, shape: []const usize) !void {
        const name = try std.fmt.allocPrint(b.a, fmt, args);
        try b.ts.append(b.a, .{ .spec = .{ .name = name, .dtype = dtype, .shape = try b.a.dupe(usize, shape) }, .fill = .words, .k = 1 });
    }

    /// The release's dense FP8 `prefix`: E4M3 [n][k] and one E8M0 scale a 32x32 block.
    fn fp8(b: *Build, prefix: []const u8, k: usize, n: usize) !void {
        try b.add("{s}.weight", .{prefix}, "F8_E4M3", &.{ n, k });
        try b.add("{s}.scale", .{prefix}, "F8_E8M0", &.{ n / 32, k / 32 });
    }

    /// The release's MXFP4 `prefix`: two E2M1 codes a byte [n][k / 2] and one E8M0 scale per 32 of K.
    fn mxfp4(b: *Build, prefix: []const u8, k: usize, n: usize) !void {
        try b.add("{s}.weight", .{prefix}, "I8", &.{ n, k / 2 });
        try b.add("{s}.scale", .{prefix}, "F8_E8M0", &.{ n, k / 32 });
    }

    fn group(b: *Build, name: []const u8, k: usize, n: usize) !void {
        try fx.tensors(b.a, .{ .name = try b.a.dupe(u8, name), .k = k, .n = n, .halves = 8, .book = .mul1 }, &b.ts);
    }

    /// Layer `layer`'s linears under its block prefix as trellis groups.
    fn trellisBlock(b: *Build, layer: u32) !void {
        var nb: [32]u8 = undefined;
        var gs: std.ArrayList(fx.Group) = .empty;
        try fx.groups(b.a, &b.c, try host.names.blockPrefix(&b.c, layer, &nb), layer, &gs, &b.turn);
        for (gs.items) |g| try fx.tensors(b.a, g, &b.ts);
    }

    /// DSpark block `i`'s linears in the release's formats; `routed` false leaves its experts as trellis groups.
    fn releaseBlock(b: *Build, i: u32, routed: bool) !void {
        const c = &b.c;
        const W = c.expert_width;
        var pb: [96]u8 = undefined;
        const dense = [_]struct { []const u8, usize, usize }{
            .{ "attn.wq_a", c.hidden, c.q_lora },              .{ "attn.wkv", c.hidden, c.head_dim },
            .{ "attn.wq_b", c.q_lora, c.heads * c.head_dim },  .{ "attn.wo_a", c.heads / c.o_groups * c.head_dim, c.o_groups * c.o_lora },
            .{ "attn.wo_b", c.o_groups * c.o_lora, c.hidden }, .{ "ffn.shared_experts.w1", c.hidden, W },
            .{ "ffn.shared_experts.w2", W, c.hidden },         .{ "ffn.shared_experts.w3", c.hidden, W },
        };
        for (dense) |d| try b.fp8(try std.fmt.bufPrint(&pb, "mtp.{d}.{s}", .{ i, d[0] }), d[1], d[2]);
        for (0..c.dspark_experts) |e| for ([_][]const u8{ "w1", "w2", "w3" }) |w| {
            const two = std.mem.eql(u8, w, "w2");
            const name = try std.fmt.bufPrint(&pb, "mtp.{d}.ffn.experts.{d}.{s}", .{ i, e, w });
            const k = if (two) W else c.hidden;
            const n = if (two) c.hidden else W;
            if (routed) try b.mxfp4(name, k, n) else try b.group(name, k, n);
        };
    }

    /// `main_proj` at the taps' K by the hidden size, as `stored`.
    fn mainProj(b: *Build, stored: Format) !void {
        const k = b.c.dspark_targets.len * b.c.hidden;
        if (stored == .exl3) try b.group("mtp.0.main_proj", k, b.c.hidden) else try b.fp8("mtp.0.main_proj", k, b.c.hidden);
    }

    /// The target as an EXL3 pack holds it: its layers and head as trellis groups.
    fn target(b: *Build) !void {
        for (0..b.c.layers) |l| try b.trellisBlock(@intCast(l));
        try b.group("head", b.c.hidden, b.c.vocab);
    }
};

/// The tensors as a one-image pack folder, opened.
const Folder = struct {
    tmp: testing.TmpDir,
    pack: host.pack.Pack,

    fn open(b: *const Build) !Folder {
        const img = try fx.image(b.a, b.ts.items, 7);
        var f: Folder = .{ .tmp = testing.tmpDir(.{}), .pack = undefined };
        errdefer f.tmp.cleanup();
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = img });
        const dir = try f.tmp.dir.realPathFileAlloc(testing.io, ".", b.a);
        f.pack = try host.pack.Pack.open(b.a, testing.io, dir);
        return f;
    }

    fn close(f: *Folder) void {
        f.pack.deinit();
        f.tmp.cleanup();
    }
};

test "DSpark mixed pack: an EXL3 target admits a release-format drafter, placed as FP8 and MXFP4" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var b: Build = .{ .a = a, .c = tiny(2) };
    const c = &b.c;
    try b.target();
    for (0..c.mtp_layers) |i| try b.releaseBlock(@intCast(i), true);
    try b.mainProj(.release_fp8);
    var f = try Folder.open(&b);
    defer f.close();
    try admission.checkDrafts(c, true);
    try testing.expectEqual(Format.release_fp8, try admission.drafterFormat(&f.pack, c));
    for (0..c.mtp_layers) |i| {
        var nb: [32]u8 = undefined;
        const layer = c.layers + @as(u32, @intCast(i));
        const block = try host.names.blockPrefix(c, layer, &nb);
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        const p = try weights.placeFp8(&l, a, block, c, layer, false);
        // the drafter's own expert count, each expert's three projections as codes and scales
        try testing.expectEqual(@as(usize, c.dspark_experts), p.experts.len);
        try testing.expectEqual(c.q_lora, p.wq_a.n);
        try testing.expectEqual(c.hidden, p.shared[1].n);
        try testing.expect(p.comp_wkv == null and p.ix_wq_b == null and p.engram_wkv == null);
        // 8 dense projections and 24 expert projections, a weight and a scale each
        try testing.expectEqual(@as(usize, 2 * (8 + 3 * c.dspark_experts)), l.items.items.len);
        // the trellis reader the pack's format names refuses the same block
        var lx: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.UnsupportedProjection, x3w.place(&lx, a, block, c, layer));
    }
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const k: u32 = @intCast(c.dspark_targets.len * c.hidden);
    const proj = try l.fp8("mtp.0", host.names.dspark_main_proj, k, c.hidden);
    try testing.expectEqual(k, proj.k);
    try testing.expectError(error.UnsupportedProjection, x3w.group(&l, "mtp.0.main_proj", k, c.hidden));
    // the target keeps its trellises, and with no bf16 head.weight the drafter shares the target's head group
    const t = try x3w.place(&l, a, "layers.0", c, 0);
    try testing.expectEqual(@as(usize, c.experts), t.experts.len);
    try testing.expect(try dspark_head.load(a, testing.io, undefined, &f.pack, c) == null);
}

test "DSpark mixed pack: an all-EXL3 pack keeps its trellis drafter, a release config is never probed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var b: Build = .{ .a = a, .c = tiny(2) };
    const c = &b.c;
    try b.target();
    for (0..c.mtp_layers) |i| try b.trellisBlock(c.layers + @as(u32, @intCast(i)));
    try b.mainProj(.exl3);
    var f = try Folder.open(&b);
    defer f.close();
    try testing.expectEqual(Format.exl3, try admission.drafterFormat(&f.pack, c));
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const p = try x3w.place(&l, a, "mtp.1", c, c.layers + 1);
    try testing.expectEqual(@as(usize, c.dspark_experts), p.experts.len);
    // the release's config reads its own format whatever the pack holds, so its loader's refusal is unchanged
    var release = b.c;
    release.format = .release_fp8;
    try testing.expectEqual(Format.release_fp8, try admission.drafterFormat(&f.pack, &release));
    var lr: weights.Loader = .{ .a = a, .pack = &f.pack };
    try testing.expectError(error.UnsupportedProjection, weights.placeFp8(&lr, a, "mtp.0", &release, release.layers, false));
}

test "DSpark mixed pack: a drafter stored both ways is refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    {
        // one block converted, the other not
        var b: Build = .{ .a = a, .c = tiny(2) };
        try b.target();
        try b.releaseBlock(0, true);
        try b.trellisBlock(b.c.layers + 1);
        try b.mainProj(.release_fp8);
        var f = try Folder.open(&b);
        defer f.close();
        try testing.expectError(error.MixedDsparkStorage, admission.drafterFormat(&f.pack, &b.c));
    }
    {
        // trellis blocks beside an unconverted main_proj
        var b: Build = .{ .a = a, .c = tiny(1) };
        try b.target();
        try b.trellisBlock(b.c.layers);
        try b.mainProj(.release_fp8);
        var f = try Folder.open(&b);
        defer f.close();
        try testing.expectError(error.MixedDsparkStorage, admission.drafterFormat(&f.pack, &b.c));
    }
    {
        // a block whose dense linears are the release's and whose experts are trellis groups
        var b: Build = .{ .a = a, .c = tiny(1) };
        try b.target();
        try b.releaseBlock(0, false);
        try b.mainProj(.release_fp8);
        var f = try Folder.open(&b);
        defer f.close();
        try testing.expectEqual(Format.release_fp8, try admission.drafterFormat(&f.pack, &b.c));
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.UnsupportedProjection, weights.placeFp8(&l, a, "mtp.0", &b.c, b.c.layers, false));
    }
    {
        // a drafter with no main_proj at all
        var b: Build = .{ .a = a, .c = tiny(1) };
        try b.target();
        try b.releaseBlock(0, true);
        var f = try Folder.open(&b);
        defer f.close();
        try testing.expectError(error.MissingTensor, admission.drafterFormat(&f.pack, &b.c));
    }
}
