//! Tree verify host gates: the real tree QSA encoder on a recording session, its source width, readiness and commits.
const std = @import("std");
const t = std.testing;
const qsa = @import("cuda_attention.zig");
const tree_meta = @import("tree_meta.zig");
const tree_window = @import("tree_window.zig");
const gpu_tree = @import("metal_gpu_tree.zig");
const encodeTree = @import("metal_attention_tree.zig").encodeTree;

const Log = struct {
    encoders: usize = 0,
    dispatches: usize = 0,
    copies: usize = 0,
    parts_ids: ?[2]i32 = null,
    parts_keys: [16]i32 = @splat(-1),
    pipe: u32 = 0,
};
const Fake = struct {
    pub const Pipeline = u32;
    pub const Size = struct {
        x: usize,
        y: usize,
        z: usize,
        pub fn of(x: usize, y: usize, z: usize) Size {
            return .{ .x = x, .y = y, .z = z };
        }
    };
};
const View = struct { buffer: u32, offset: usize = 0, len: usize };
const Enc = struct {
    log: *Log,
    pub fn setPipeline(e: Enc, p: u32) void {
        e.log.pipe = p;
    }
    pub fn setBuffer(_: Enc, _: u32, _: usize, _: usize) void {}
    pub fn setBytes(e: Enc, bytes: []const u8, index: usize) void {
        // Parts tree is pipeline 99: buffer 5 holds {rows, ids stride}, buffer 6 the per-row key counts.
        if (e.log.pipe != 99) return;
        if (index == 5) e.log.parts_ids = std.mem.bytesToValue([2]i32, bytes[0..8]);
        if (index == 6) @memcpy(std.mem.sliceAsBytes(e.log.parts_keys[0 .. bytes.len / 4]), bytes);
    }
    pub fn dispatchGroups(e: Enc, _: Fake.Size, _: Fake.Size) void {
        e.log.dispatches += 1;
    }
    pub fn barrier(_: Enc) void {}
};
const Session = struct {
    log: *Log,
    pub fn encoder(s: *Session) !Enc {
        s.log.encoders += 1;
        return .{ .log = s.log };
    }
    pub fn copy(s: *Session, _: u32, _: usize, _: u32, _: usize, _: usize) !void {
        s.log.copies += 1;
    }
};
const K = struct {
    geometry: qsa.Geometry,
    pipes: [6]u32 = .{ 0, 1, 2, 3, 4, 5 },
    tree: struct { select_tree: ?u32 = 98, parts_tree: ?u32 = 99 } = .{},
};
const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 2 };

fn run(log: *Log, start: usize, parents: []const i32) !void {
    const tree = try tree_meta.TreeInfo.fromParents(parents);
    const p: qsa.Call = .{ .rows = parents.len, .start = start, .capacity = 64, .eps = 1e-6 };
    const z = try @import("metal_attention.zig").sizes(g, p);
    var v: [18]View = undefined;
    for (&v, 0..) |*x, i| x.* = .{ .buffer = @intCast(i), .len = z.bytes[i] };
    var s: Session = .{ .log = log };
    try encodeTree(Fake, &K{ .geometry = g }, &s, p, v, null, null, @as(?View, null), 0, tree);
}

test "tree verify: the real encoder submits the production IDS width and each row's keys fit its reserved row" {
    const parents = [_]i32{ -1, 0, 0, 1, 2 };
    // start 12: three complete blocks > top 2, so every row is sparse; depth 2 stays in block 3.
    var log: Log = .{};
    try run(&log, 12, &parents);
    const ids = try g.ids();
    try t.expectEqual(@as(i32, @intCast(ids)), log.parts_ids.?[1]);
    const p: qsa.Call = .{ .rows = parents.len, .start = 12, .capacity = 64, .eps = 1e-6 };
    const ids_bytes = (try @import("metal_attention.zig").sizes(g, p)).bytes[14];
    try t.expect(parents.len * ids * 4 <= ids_bytes);
    const info = try tree_meta.TreeInfo.fromParents(&parents);
    for (0..parents.len) |r| {
        const keys: usize = @intCast(log.parts_keys[r]);
        try t.expect(keys <= ids);
        try t.expectEqual(tree_window.row(4, 2, 12, @intCast(info.depths[r])).keys, keys);
    }
}

test "tree verify: a tree crossing its index block is refused before any encoder or copy" {
    var log: Log = .{};
    try t.expectError(error.Qwen4TreeUnsupported, run(&log, 13, &.{ -1, 0, 0, 1, 2 }));
    try t.expectEqual(@as(usize, 0), log.encoders);
    try t.expectEqual(@as(usize, 0), log.copies);
    try t.expectEqual(@as(usize, 0), log.dispatches);
}

test "tree verify: generated selection source uses the production IDS width, not a widened one" {
    const src = try @import("metal_attention_tree_source.zig").treeSource(t.allocator, g);
    defer t.allocator.free(src);
    const want = try std.fmt.allocPrint(t.allocator, "constexpr int KW = {d};", .{try g.ids()});
    defer t.allocator.free(want);
    const wide = try std.fmt.allocPrint(t.allocator, "constexpr int KW = {d};", .{(try g.ids()) + 16});
    defer t.allocator.free(wide);
    try t.expect(std.mem.indexOf(u8, src, want) != null);
    try t.expect(std.mem.indexOf(u8, src, wide) == null);
}

const P = ?u8;
const Gdn = struct { pipe_tree: P = 1, fast_r1: P = null, fast_step: P = null };
const Ple = struct { conv_tree: P = 1 };
const Attn = struct { tree: struct { select_tree: P = 1, parts_tree: P = 1 } = .{}, flash_nax: P = null, sparse_nax: P = null, idx_scores_nax: P = null };
const FakeGpu = struct { gdn: ?Gdn = .{}, lexical: ?Ple = .{}, attention: ?Attn = .{}, trace: P = null, tree_window: ?tree_meta.TreeInfo = null };

test "tree verify: readiness needs every tree pipeline and refuses fast GDN rows, NAX attention and trace" {
    var ready: FakeGpu = .{};
    try t.expect(gpu_tree.treeReady(&ready));
    const cases = [_]FakeGpu{
        .{ .gdn = .{ .pipe_tree = null } },
        .{ .lexical = .{ .conv_tree = null } },
        .{ .attention = .{ .tree = .{ .parts_tree = null } } },
        .{ .gdn = .{ .fast_r1 = 1 } },
        .{ .gdn = .{ .fast_step = 1 } },
        .{ .attention = .{ .flash_nax = 1 } },
        .{ .attention = .{ .sparse_nax = 1 } },
        .{ .attention = .{ .idx_scores_nax = 1 } },
        .{ .trace = 1 },
        .{ .gdn = null },
    };
    for (cases) |c| {
        var x = c;
        try t.expect(!gpu_tree.treeReady(&x));
    }
}

test "tree verify: engine admission is off without a tree GPU, and refuses vision and block crossings" {
    const NoTree = struct { gpu: struct { x: u8 = 0 } = .{} };
    var plain: NoTree = .{};
    try t.expect(!tree_window.ready(&plain));
    const E = struct { gpu: FakeGpu = .{}, c: struct { index_ratio: usize = 4 } = .{} };
    const S = struct { pos: usize, vision: ?u8 = null };
    var e: E = .{};
    try tree_window.admit(&e, &S{ .pos = 8 }, 2);
    try t.expectError(error.Qwen4TreeUnsupported, tree_window.admit(&e, &S{ .pos = 9 }, 3));
    try t.expectError(error.Qwen4TreeVision, tree_window.admit(&e, &S{ .pos = 8, .vision = 1 }, 1));
    var off: E = .{ .gpu = .{ .gdn = .{ .pipe_tree = null } } };
    try t.expectError(error.Qwen4TreeUnsupported, tree_window.admit(&off, &S{ .pos = 8 }, 1));
    try t.expectError(error.Qwen4TreeUnsupported, tree_window.admit(&plain, &S{ .pos = 8 }, 1));
}

const Rec = struct {
    active: ?u8 = null,
    begun: usize = 0,
    submitted: usize = 0,
    moves: [64][2]usize = undefined,
    n: usize = 0,
    pub fn copy(r: *Rec, _: u32, dst: usize, _: u32, src: usize, _: usize) !void {
        r.moves[r.n] = .{ dst, src };
        r.n += 1;
    }
};
const CompactGpu = struct {
    c: struct { index_ratio: usize = 8, kv_heads: usize = 1, head_dim: usize = 1, index_dim: usize = 1 } = .{},
    backend: struct { commands: ?*Rec },
    pub fn begin(x: *CompactGpu) !void {
        if (x.backend.commands.?.active != null) return error.MetalCommandActive;
        x.backend.commands.?.active = 1;
        x.backend.commands.?.begun += 1;
    }
    pub fn submit(x: *CompactGpu) !void {
        x.backend.commands.?.submitted += 1;
        x.backend.commands.?.active = null;
    }
    pub fn discard(_: *CompactGpu) void {}
};
const Slot = struct { bytes: usize };
const Layer = struct { key: Slot, value: Slot = .{ .bytes = 1 }, index: Slot = .{ .bytes = 1 } };
const CompactState = struct {
    base_pos: usize,
    layout: struct { count: usize = 1, layers: [1]Layer = .{.{ .key = .{ .bytes = 1 } }} } = .{},
    pub fn kv(_: *const CompactState, _: Slot) !View {
        return .{ .buffer = 0, .len = 64 };
    }
};

test "tree verify: compaction moves only non-prefix rows down, skips prefixes and refuses a completed block" {
    var rec: Rec = .{};
    var gpu: CompactGpu = .{ .backend = .{ .commands = &rec } };
    try gpu_tree.compactTreeKeep(&gpu, &CompactState{ .base_pos = 16 }, &.{ 0, 1, 2 });
    try t.expectEqual(@as(usize, 0), rec.begun);
    try gpu_tree.compactTreeKeep(&gpu, &CompactState{ .base_pos = 16 }, &.{ 0, 2, 4 });
    try t.expectEqual(@as(usize, 1), rec.submitted);
    // Rows 2 and 4 move to 1 and 2, K, V and index key each (row bytes are 2 here).
    try t.expectEqual(@as(usize, 6), rec.n);
    try t.expectEqual([2]usize{ 34, 36 }, rec.moves[0]);
    try t.expectEqual([2]usize{ 36, 40 }, rec.moves[3]);
    try t.expectError(error.Qwen4TreeUnsupported, gpu_tree.compactTreeKeep(&gpu, &CompactState{ .base_pos = 22 }, &.{ 0, 2 }));
    try t.expectEqual(@as(usize, 1), rec.begun);
}

test "tree verify: keepPath on a prefix equals keep, and a branch path keeps its own tokens and last frame" {
    const st = @import("state_test.zig");
    const cfg = @import("config.zig");
    const State = @import("state.zig").State(st.Backend);
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var b: st.Backend = .{};
    var s = try State.open(t.allocator, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    for ([_][]const u32{ &.{}, &.{0}, &.{ 0, 1, 2 }, &.{ 0, 2 }, &.{ 0, 1, 3 } }) |path| {
        try s.reset();
        try s.begin(4);
        try st.complete(&s, &.{ 5, 6, 7, 8 });
        try s.keepPath(path);
        try t.expectEqual(path.len, s.pos);
        for (path, s.history()) |row, token| try t.expectEqual(@as(u32, 5) + row, token);
        const frame = try s.current(.{ .bytes = s.layout.state_bytes });
        const want: u8 = if (path.len == 0) 0 else @intCast(17 + path[path.len - 1]);
        for (frame.buffer[frame.offset..][0..frame.len]) |byte| try t.expectEqual(want, byte);
    }
    try s.reset();
    try s.begin(4);
    try st.complete(&s, &.{ 5, 6, 7, 8 });
    try t.expectError(error.Qwen4KeepPath, s.keepPath(&.{ 0, 2, 2 }));
}

test "tree verify: branch compaction joins an already owned multi-window submission" {
    var rec: Rec = .{};
    var gpu: CompactGpu = .{ .backend = .{ .commands = &rec } };
    try gpu.begin();
    try gpu_tree.compactTreeKeep(&gpu, &CompactState{ .base_pos = 16 }, &.{ 0, 2, 4 });
    try gpu_tree.compactTreeKeep(&gpu, &CompactState{ .base_pos = 24 }, &.{ 0, 1, 3 });
    try t.expectEqual(@as(usize, 1), rec.begun);
    try t.expectEqual(@as(usize, 0), rec.submitted);
    try t.expectEqual(@as(usize, 9), rec.n);
    try t.expect(rec.active != null);
    try gpu.submit();
    try t.expectEqual(@as(usize, 1), rec.submitted);
}
