//! EXL3 DSpark on the host: admission, the main_proj trellis, the shared head and the drafter's bytes.
const std = @import("std");
const host = @import("dsv41");
const facts = @import("dsv41_published");
const admission = @import("load_admission.zig");
const dspark_weights = @import("dspark_weights.zig");
const dspark_head = @import("dspark_head.zig");
const weights = @import("weights.zig");
const x3w = @import("weights_exl3.zig");
const lane = @import("exl3_lane.zig");
const boot = @import("boot.zig");
const fx = @import("exl3_fixture.zig");
const x3 = @import("exl3_proj").exl3_projection;

const testing = std.testing;
const Config = host.config.Config;
const Ids = host.config.Ids;

/// The tiny geometry (every linear a multiple of 128) with one MTP block and its drafter's shapes.
fn tiny() Config {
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
        .mtp_layers = 1,
        .dspark_targets = Ids.of(&.{0}),
        .dspark_experts = 8,
        .dspark_topk = 2,
        .dspark_block = 5,
        .compress_ratios = Ids.of(&.{0}),
    };
}

/// The release's shapes, for the byte and scratch arithmetic.
fn published() !Config {
    return Config.parse(testing.allocator, facts.exl3_config);
}

/// A one-image pack folder, opened.
const Folder = struct {
    tmp: testing.TmpDir,
    pack: host.pack.Pack,

    fn open(a: std.mem.Allocator, ts: []const fx.Tensor) !Folder {
        const img = try fx.image(a, ts, 5);
        defer a.free(img);
        var f: Folder = .{ .tmp = testing.tmpDir(.{}), .pack = undefined };
        errdefer f.tmp.cleanup();
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = img });
        const dir = try f.tmp.dir.realPathFileAlloc(testing.io, ".", a);
        defer a.free(dir);
        f.pack = try host.pack.Pack.open(a, testing.io, dir);
        return f;
    }

    fn close(f: *Folder) void {
        f.pack.deinit();
        f.tmp.cleanup();
    }
};

/// A 4-bit trellis group's bytes: the words, both scales and the codebook marker.
fn groupBytes(k: usize, n: usize, halves: u16) usize {
    return k * n * halves / 16 + 2 * k + 2 * n + 4;
}

test "EXL3 DSpark admission: mtp shapes admit, a missing target, expert, block or pick refuses" {
    const c = try published();
    try testing.expectEqual(host.config.Format.exl3, c.format);
    try testing.expectEqual(@as(u32, 3), c.mtp_layers);
    try testing.expectEqual(@as(u32, 128), c.dspark_experts);
    try testing.expectEqual(@as(u32, 5), c.dspark_block);
    // the EXL3 pack runs the same block drafter as the release: storage is not the predicate
    try admission.checkDrafts(&c, true);
    try admission.checkDrafts(&c, false);
    var no_targets = c;
    no_targets.dspark_targets = Ids.of(&.{});
    try testing.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_targets, true));
    var no_experts = c;
    no_experts.dspark_experts = 0;
    try testing.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_experts, true));
    var no_block = c;
    no_block.dspark_block = 0;
    try testing.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_block, true));
    var past_rows = c;
    past_rows.dspark_block = 17;
    try testing.expectError(error.DsparkOnExl3, admission.checkDrafts(&past_rows, true));
    var no_picks = c;
    no_picks.dspark_topk = 0;
    try testing.expectError(error.DsparkOnExl3, admission.checkDrafts(&no_picks, true));
    var over_picks = c;
    over_picks.dspark_topk = c.dspark_experts + 1;
    try testing.expectError(error.DsparkOnExl3, admission.checkDrafts(&over_picks, true));
    var no_blocks = c;
    no_blocks.mtp_layers = 0;
    try admission.checkDrafts(&no_blocks, true);
}

test "EXL3 DSpark main_proj: the trellis group places at K x N with its mul1 marker" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = tiny();
    const k = c.dspark_targets.len * c.hidden;
    var gs: std.ArrayList(fx.Group) = .empty;
    var turn: usize = 0;
    try fx.groups(a, &c, "mtp.0", 0, &gs, &turn);
    // main_proj is not a layer linear: the drafter queues it itself, at the taps' K by the hidden size
    try gs.append(a, .{ .name = "mtp.0.main_proj", .k = k, .n = c.hidden, .halves = 8, .book = .mul1 });
    var ts: std.ArrayList(fx.Tensor) = .empty;
    for (gs.items) |g| try fx.tensors(a, g, &ts);
    var f = try Folder.open(a, ts.items);
    defer f.close();
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const placed = try x3w.group(&l, "mtp.0.main_proj", @intCast(k), c.hidden);
    try testing.expectEqual(@as(u32, @intCast(k)), placed.k);
    try testing.expectEqual(c.hidden, placed.n);
    try testing.expectEqual(@as(u16, 8), placed.halves);
    try testing.expectEqual(x3w.Book.mul1, placed.book);
    try testing.expect(!placed.signs);
    // the fill lands the words and scales in the arena and the marker reads back as mul1
    const bytes = try a.alloc(u8, l.size);
    try l.fill(testing.io, bytes);
    try x3w.checkMarker(placed, bytes);
}

test "EXL3 DSpark main_proj: a wrong K is refused before any fill" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = tiny();
    const k = c.dspark_targets.len * c.hidden;
    var ts: std.ArrayList(fx.Tensor) = .empty;
    try fx.tensors(a, .{ .name = "mtp.0.main_proj", .k = k, .n = c.hidden, .halves = 8, .book = .mul1 }, &ts);
    var f = try Folder.open(a, ts.items);
    defer f.close();
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    try testing.expectError(error.BadProjectionShape, x3w.group(&l, "mtp.0.main_proj", @intCast(k * 2), c.hidden));
    try testing.expectError(error.BadProjectionShape, x3w.group(&l, "mtp.0.main_proj", @intCast(k), c.hidden * 2));
}

test "EXL3 DSpark mainProjK: the trellis K wins over the zeroed FP8 field" {
    var w: dspark_weights.Weights = undefined;
    const zero: weights.Fp8 = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 0, .n = 0 };
    w.main_proj = zero;
    w.main_proj_x3 = .{
        .trellis = .{ .buffer = undefined, .offset = 0 },
        .suh = .{ .buffer = undefined, .offset = 0 },
        .svh = .{ .buffer = undefined, .offset = 0 },
        .k = 15360,
        .n = 5120,
        .width = .{ .halves = 8 },
    };
    try testing.expectEqual(@as(u32, 15360), w.mainProjK());
    w.main_proj_x3 = null;
    try testing.expectEqual(@as(u32, 0), w.mainProjK());
    var fp8: dspark_weights.Weights = undefined;
    fp8.main_proj = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 15360, .n = 5120 };
    fp8.main_proj_x3 = null;
    try testing.expectEqual(@as(u32, 15360), fp8.mainProjK());
}

test "EXL3 DSpark head: an EXL3 pack without head.weight leaves the target's shared head" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = tiny();
    var ts: std.ArrayList(fx.Tensor) = .empty;
    try fx.tensors(a, .{ .name = "head", .k = c.hidden, .n = c.vocab, .halves = 12, .book = .mul1 }, &ts);
    var f = try Folder.open(a, ts.items);
    defer f.close();
    // no head.weight in an EXL3 pack: the drafter must not quantize a copy, it binds Top.head_x3
    try testing.expect(f.pack.get("head.weight") == null);
    try testing.expect(try dspark_head.load(a, testing.io, undefined, &f.pack, &c) == null);
}

test "EXL3 DSpark head: a bf16 head of the wrong shape is refused, not quantized" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = tiny();
    var ts: std.ArrayList(fx.Tensor) = .empty;
    try ts.append(a, .{ .spec = .{ .name = "head.weight", .dtype = "BF16", .shape = &.{ c.vocab, c.hidden / 2 } }, .fill = .words, .k = c.hidden });
    var f = try Folder.open(a, ts.items);
    defer f.close();
    try testing.expectError(error.BadNativeTensor, dspark_head.load(a, testing.io, undefined, &f.pack, &c));
}

test "EXL3 DSpark bytes: 128 four-bit experts are 2,270,627,328 a block, 6,811,881,984 for three" {
    const c = try published();
    const per_proj = groupBytes(c.hidden, c.expert_width, 8);
    try testing.expectEqual(@as(usize, 5_913_092), per_proj);
    const per_expert = 3 * per_proj;
    try testing.expectEqual(@as(usize, 17_739_276), per_expert);
    const per_block = c.dspark_experts * per_expert;
    try testing.expectEqual(@as(usize, 2_270_627_328), per_block);
    const all = c.mtp_layers * per_block;
    try testing.expectEqual(@as(usize, 6_811_881_984), all);
    // the whole drafter adds the blocks' dense groups: 7,243,204,928 B = 6.746 GiB on the 1017 pack
    try testing.expectEqual(@as(usize, 431_322_944), 7_243_204_928 - all);
}

test "EXL3 DSpark rows: a block of 5 or 7 verifies 6 or 8, inside the fast-decode 8-row invariant" {
    const c = try published();
    try testing.expectEqual(@as(u32, 16), @import("pipelines.zig").max_rows);
    try testing.expectEqual(@as(u32, 5), c.dspark_block);
    try testing.expect(c.dspark_block + 1 <= 8);
    try testing.expectEqual(@as(u32, 7), boot.default_block);
    // the widest default block verifies 8 rows: the fast decode's ceiling, so it is never raised silently
    try testing.expect(boot.default_block + 1 <= 8);
    try testing.expect(boot.default_block + 2 > 8);
}

test "EXL3 DSpark scratch: the main_proj ingest fits the lane's one scratch at every block" {
    const c = try published();
    const scratch = try lane.scratchBytes(&c);
    const k = c.dspark_targets.len * c.hidden;
    // an ingest carries up to the window (128 rows); a draft block carries at most 8
    try testing.expect(try x3.scratchBytes(k, c.hidden, c.window) <= scratch);
    try testing.expect(try x3.scratchBytes(k, c.hidden, 8) <= scratch);
    try testing.expectEqual(@as(usize, 6_553_600), try x3.scratchBytes(k, c.hidden, c.window));
    const w8 = x3.format.Width{ .halves = 8 };
    try testing.expectEqual(@as(usize, 64), w8.tileWords());
}

test "EXL3 DSpark verify cap: eight rows for EXL3, sixteen for the release" {
    const c = try published();
    const serve = @import("serve.zig");
    try testing.expectEqual(@as(u32, 16), @import("pipelines.zig").max_rows);
    try testing.expectEqual(@as(u32, 8), serve.exl3_forward_rows);
    try testing.expectEqual(@as(u32, 8), serve.forwardRows(&c));
    // a block of seven drafts verifies eight rows: inside the cap
    try testing.expect(c.dspark_block + 1 <= serve.forwardRows(&c));
    // the cap is the format's, not the checkpoint's: the release keeps its sixteen rows
    var fp8 = c;
    fp8.format = .release_fp8;
    try testing.expectEqual(@as(u32, 16), serve.forwardRows(&fp8));
    // an eight-draft block would verify nine rows, so the cap keeps the window at eight
    var wide = c;
    wide.dspark_block = 8;
    try testing.expect(wide.dspark_block + 1 > serve.forwardRows(&wide));
}
