//! --drafter on the dense engine: published DFlash2 over a recipe's taps, using the shared graph and drafter.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("core").safetensors;
const df = @import("dflash");
const backend = @import("backend.zig");
const draft_ops = @import("dflash2_ops.zig");
const tap_rows = @import("tap_rows.zig");

const op = df.operators;
const dw = df.weights;
const dcfg = df.config;

/// The drafter's own cost a draft, for the lane rule's pricing before the first measured rounds.
const step_ms: f64 = 1.0;

/// Recipe `R`'s drafter: `R.layer` copies each tapped step's post-block residual (Pass.tapLayer).
pub fn Drafter(comptime R: type) type {
    const Dense = backend.Dense(R);
    const Inner = df.drafter.Drafter(lanes);
    return struct {
        const Self = @This();
        gpa: std.mem.Allocator,
        io: std.Io,
        b: *Dense,
        file: st.File,
        graph: dw.Graph,
        ops: *draft_ops.Ops,
        inner: Inner,

        /// The draft at `dir`, bound to the open target `b` and refused by name before any stream runs.
        pub fn init(gpa: std.mem.Allocator, io: std.Io, b: *Dense, dir: []const u8) !*Self {
            const g = b.m.g;
            const c = try readConfig(gpa, io, dir, g.hidden, g.vocab, g.layers, b.m.context);
            const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
            defer gpa.free(path);
            var file = st.File.open(gpa, io, path) catch return error.DFlash2Weights;
            errdefer file.close(io);
            const expected = try dw.names(gpa, c);
            defer dw.freeNames(gpa, expected);
            if (file.names.count() != expected.len) return error.DFlash2Tensors;
            for (expected) |n| if (!file.names.contains(n)) return error.DFlash2Tensors;
            const x = try gpa.create(Self);
            errdefer gpa.destroy(x);
            x.* = .{ .gpa = gpa, .io = io, .b = b, .file = file, .graph = undefined, .ops = undefined, .inner = undefined };
            x.graph = try dw.loadOwn(gpa, .{ .source = .{ .ptr = &x.file, .getFn = tensor }, .names = x.file.names.keys() }, c);
            errdefer x.graph.deinit();
            const e = b.e;
            x.ops = try draft_ops.Ops.init(gpa, .{ .d = b.d, .s = e.s, .k = e.k, .embed = e.w.embed, .head = R.head(e.w), .hidden = g.hidden, .vocab = g.vocab }, &x.graph, backend.round_rows);
            errdefer x.ops.deinit();
            const inner = try Inner.init(gpa, x.ops.ops(), &x.graph, .{ .ptr = x, .taps = taps, .cache = cache }, c.depth(), step_ms, backend.round_rows);
            x.inner = priced(inner, c);
            return x;
        }

        pub fn deinit(x: *Self) void {
            x.inner.deinit();
            x.ops.deinit();
            x.graph.deinit();
            x.file.close(x.io);
            x.gpa.destroy(x);
        }

        pub fn drafter(x: *Self) lanes.drafter.Drafter {
            return x.inner.drafter();
        }

        fn tensor(p: *anyopaque, name: []const u8) anyerror!@import("core").dflash_checkpoint.Tensor {
            const f: *const st.File = @ptrCast(@alignCast(p));
            return f.get(name) orelse error.MissingTensor;
        }

        fn of(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }

        /// The target's tapped rows [start, start + count), as the engine keeps them (no copy).
        fn taps(p: *anyopaque, s: *lanes.Stream, start: u64, count: u32) anyerror!op.View {
            const x = of(p);
            const f = try x.b.backend().features(s, x.graph.config.tapIds(), start, count);
            if (f.space != .device or f.dtype != .bf16 or f.rows != count or f.row_bytes != x.graph.config.tapWidth() * 2) return error.DFlash2TapWidth;
            return x.ops.tapView(f.buffer + f.offset, count);
        }

        /// The stream's draft caches: the drafter's entry for it (or the first free one) names them.
        fn cache(p: *anyopaque, s: *lanes.Stream) anyerror!u64 {
            const x = of(p);
            for (x.inner.entries, 0..) |e, i| if (e.stream == s) return x.ops.reset(i);
            for (x.inner.entries, 0..) |e, i| if (e.stream == null) return x.ops.reset(i);
            return error.DFlash2TooManyStreams;
        }

        pub fn explain(err: anyerror) ?[]const u8 {
            return words(err);
        }
    };
}

/// The draft's config at `dir`, bound to a target of `hidden`, `vocab` and `layers` steps served at `context`.
pub fn readConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, vocab: usize, layers: usize, context: usize) !dcfg.Config {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return error.DFlash2Config;
    defer a.free(text);
    var c = try dcfg.parseWith(a, text, .{ .layers = std.math.cast(u32, layers) orelse return error.DraftForAnotherTarget });
    try c.bind(hidden, vocab, layers);
    if (c.variant != .dflash2) return error.NotStockDFlash2;
    // a full-attention draft keeps the served context and a block past it; a sliding one its own window
    if (c.allFull()) c.history = std.math.cast(u32, context + c.block) orelse return error.DFlash2Config;
    try c.requireStock();
    return c;
}

/// `d` with a slot's draft caches and tapped rows declared, for lanes admission, and those rows owed by plain rounds.
pub fn priced(d: df.drafter.Drafter(lanes), c: dcfg.Config) df.drafter.Drafter(lanes) {
    var p = d;
    p.stream_bytes = draft_ops.Ops.slotBytes(c) + tap_rows.cap * @as(usize, c.tapWidth()) * 2;
    p.lazy_rows = lanes.drafter.owed_max;
    return p;
}

/// The refusals a --drafter on the dense engine words; null: not one of these.
pub fn words(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.DraftForAnotherTarget, error.DraftTargetLayersMissing => "--drafter: this DFlash2 checkpoint was made for another target (its width, vocabulary or tapped step count differ)",
        error.NotStockDFlash2, error.UnsupportedDraftTaps => "--drafter: this DFlash2 checkpoint is not a published shape the CUDA dense engine admits (its taps, layers, norms or rope differ)",
        error.BadDraftConfig, error.DFlash2Config => "--drafter: the drafter's config.json is not a DFlash2 config this server reads",
        error.DraftLayerTypes => "--drafter: the drafter's layer_types does not name one attention type for each of its layers",
        error.DFlash2Weights, error.DFlash2Tensors, error.DraftTensorCoverage, error.DraftNativeDType, error.ProjectionShape => "--drafter: the drafter's model.safetensors does not hold the DFlash2 tensors its config names (BF16, by name and shape)",
        else => null,
    };
}

test "a dense --drafter binds only a DFlash2 for its own target, refused by name from config.json before any weight" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const nanbeige = dcfg.nanbeige_fixture;
    const Case = struct { text: []const u8, hidden: usize = 3072, vocab: usize = 166144, layers: usize = 44, err: ?anyerror };
    const cases = [_]Case{
        .{ .text = nanbeige, .err = null },
        // one pass's 22 steps is not the unrolled 44, and the 27B's draft binds its own target only
        .{ .text = nanbeige, .layers = 22, .err = error.DraftForAnotherTarget },
        .{ .text = nanbeige, .hidden = 4096, .err = error.DraftForAnotherTarget },
        .{ .text = nanbeige, .vocab = 151936, .err = error.DraftForAnotherTarget },
        .{ .text = dcfg.fixture, .layers = 64, .hidden = 5120, .vocab = 248320, .err = null },
        .{ .text = dcfg.fixture, .err = error.DraftForAnotherTarget },
    };
    for (cases) |k| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = k.text });
        const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir);
        // the directory holds config.json alone: a refusal here comes before any tensor or device buffer
        if (k.err) |e| {
            try std.testing.expectError(e, readConfig(a, io, dir, k.hidden, k.vocab, k.layers, 8192));
            try std.testing.expect(words(e) != null);
        } else _ = try readConfig(a, io, dir, k.hidden, k.vocab, k.layers, 8192);
    }
}

test "the published Nanbeige draft spans the served context and a block" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dcfg.nanbeige_fixture });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const c = try readConfig(a, io, dir, 3072, 166144, 44, 8192);
    try std.testing.expectEqual(@as(u32, 8200), c.span());
    try std.testing.expectEqualSlices(u32, &.{ 1, 10, 22, 32, 40 }, c.tapIds());
}

test "lanes admission counts a slot's draft caches: keys and values, 5 layers, 8327 rows of 1024 at context 8192" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = dcfg.nanbeige_fixture });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const c = try readConfig(a, io, dir, 3072, 166144, 44, 8192);
    const slot: usize = 2 * 5 * (8200 - 1 + 128) * 1024 * 2;
    try std.testing.expectEqual(slot, draft_ops.Ops.slotBytes(c));
    var g: dw.Graph = undefined;
    g.config = c;
    var bare: df.drafter.Drafter(lanes) = .{ .gpa = a, .ops = undefined, .graph = &g, .source = undefined, .depth = 7, .step_ms = step_ms, .entries = &.{} };
    var inner = priced(bare, c);
    const plain: lanes.drafted.Drafted = .{ .gpa = a, .target = undefined, .drafter = bare.drafter() };
    const wrapped: lanes.drafted.Drafted = .{ .gpa = a, .target = undefined, .drafter = inner.drafter() };
    try std.testing.expectEqual(@as(usize, 4096), try plain.streamBytes(4096));
    const kept: usize = 160 * 5 * 3072 * 2; // and its newest 160 tapped rows
    try std.testing.expectEqual(@as(usize, 4096) + slot + kept, try wrapped.streamBytes(4096));
    // plain rounds owe their rows here alone: the shared drafter's other targets keep absorbing every round
    try std.testing.expectEqual([2]u32{ 0, 64 }, .{ bare.drafter().facts().lazy_rows, inner.drafter().facts().lazy_rows });
    try std.testing.expect(!bare.drafter().lazy and inner.drafter().lazy);
}

test "a dense recipe with a --drafter starts: only a lone stream drafts, since no shared round is timed" {
    const a = std.testing.allocator;
    const D = backend.Dense(@import("tiny_test.zig").Tiny);
    var target: D = undefined;
    const m = try lanes.shared_head_cost_check.attached(target.facts(), .{ .fixed_block = true, .depth = 7, .step_ms = step_ms, .plain_guard = false });
    var cfg = try lanes.Config.init(a, m, m.exact_width, m.exact_width - 1); // the host's, the same at every --parallel
    defer cfg.deinit(a);
    try std.testing.expect(cfg.family_mtp and cfg.family_streams and cfg.most_drafts == 7 and cfg.shared_costs.empty());
    try cfg.checkSharedPrices();
    try std.testing.expect(!cfg.shared_heads);
    cfg.shared_heads = true; // and the start check still refuses a recipe that would draft shared rounds unpriced
    try std.testing.expectError(error.UnpricedSharedDrafts, cfg.checkSharedPrices());
}
