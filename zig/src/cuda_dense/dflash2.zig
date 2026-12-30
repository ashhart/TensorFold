//! --drafter on the dense engine: published DFlash2 over a recipe's taps, using the shared graph and drafter.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("core").safetensors;
const df = @import("dflash");
const backend = @import("backend.zig");
const Chain = @import("pass.zig").Chain;
const draft_ops = @import("dflash2_ops.zig");
const nvfp4 = @import("nvfp4_draft.zig");
const pages = @import("pages.zig");
const tap_rows = @import("tap_rows.zig");

const op = df.operators;
const dw = df.weights;
const dcfg = df.config;

/// The drafter's own cost a draft, for the lane rule's pricing before the first measured rounds.
const step_ms: f64 = 1.0;

/// The context a block and a window are timed behind again, for what its rows cost.
const long_rows = 2048;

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
        prices: Prices = .{},
        lent: ?*lanes.Stream = null, // timing: the prefilled stream whose first tapped rows every absorb reads

        /// The draft at `dir` as `bits` prepares it, bound to the target `b`; refused by name before any stream runs.
        pub fn init(gpa: std.mem.Allocator, io: std.Io, b: *Dense, dir: []const u8, bits: u8) !*Self {
            const form = try prepared(bits);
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
            x.ops = try draft_ops.Ops.init(gpa, .{ .d = b.d, .s = e.s, .k = .{ .lane = &e.k.lane, .norms = &e.k.norms, .embed = &e.k.embed, .silu_mul = e.k.silu_mul }, .embed = e.w.embed, .head = R.head(e.w), .hidden = g.hidden, .vocab = g.vocab }, &x.graph, backend.round_rows, form.mode);
            errdefer x.ops.deinit();
            const inner = try Inner.init(gpa, x.ops.ops(), &x.graph, .{ .ptr = x, .taps = taps, .cache = cache }, c.depth(), step_ms, backend.round_rows);
            x.inner = priced(inner, c);
            x.inner.preparation = form;
            std.log.info("dense CUDA DFlash2: the drafter's fusion and layer projections are in {s}", .{if (form.mode == .bf16_reference) "BF16" else "NVFP4"});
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

        /// Times shared rounds, which draft from here on: the pool is attached and no request owns its pages yet.
        pub fn reserve(x: *Self, streams: u32) !void {
            x.inner.lone_only = true;
            if (streams < 2) return;
            const pool = if (x.b.pool) |*p| p else return error.NoPages;
            const m = x.b.m;
            if (streams > m.slots or streams > m.pages or !pool.idle() or pool.census().kept != 0)
                return error.DFlash2TimingSlots;
            var ids: [backend.round_rows]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % m.g.vocab);
            const block = try x.holdMs(&ids);
            // Each chain fits one fresh page. The next lease rewrites its table before a forward can use it.
            defer for (0..streams) |slot| m.unmapPages(slot);
            for (0..streams) |slot| try m.mapPages(x.b.e.s, slot, &.{@intCast(slot)}, 0);
            try x.b.e.s.synchronize();
            const timer: Timer = .{ .x = x, .streams = streams, .ids = &ids };
            try x.prices.measure(&x.inner, timer, streams, block.ms);
            x.inner.hold_row_ms = block.row_ms;
            x.inner.verify_row_ms = try x.verifyRowMs(ids[0..backend.max_window]);
            for (x.inner.shared_costs) |c| std.log.info("dense CUDA DFlash2: a round of {d} rows takes {d:.2} ms", .{ c.width, c.ms });
            std.log.info("dense CUDA DFlash2: a block takes {d:.2} ms, so rounds of up to {d} streams draft; a context row adds {d:.2} us a block and {d:.2} us a verified row", .{ block.ms, if (x.inner.lone_only) 1 else x.inner.shared_most, x.inner.hold_row_ms * 1e3, x.inner.verify_row_ms * 1e3 });
        }

        const Timer = struct {
            x: *Self,
            streams: usize,
            ids: []const u32,

            pub fn time(t: Timer, rows: u32) !f64 {
                var chains: [backend.round_rows]Chain = undefined;
                const batch = spread(&chains, t.streams, t.ids[0..rows]);
                const start = std.Io.Clock.awake.now(t.x.io);
                try t.x.b.runForward(batch, false, 0, rows);
                try t.x.b.e.s.synchronize();
                return elapsed(t.x.io, start);
            }
        };

        /// What a context row adds behind each row of one window: timed far into a slot whose table repeats page 0.
        fn verifyRowMs(x: *Self, ids: []const u32) !f64 {
            const m = x.b.m;
            const end = @min(long_rows, m.context);
            if (end <= 2 * ids.len) return 0;
            const far = end - ids.len;
            const pages0: [pages.pagesOf(long_rows)]u32 = @splat(0);
            try m.mapPages(x.b.e.s, 0, pages0[0..pages.pagesOf(end)], 0);
            try x.b.e.s.synchronize();
            var best = std.math.inf(f64);
            for (0..4) |run| {
                const start = std.Io.Clock.awake.now(x.io);
                try x.b.runForward(&.{.{ .slot = 0, .p0 = far, .tokens = ids }}, false, 0, ids.len);
                try x.b.e.s.synchronize();
                if (run > 1) best = @min(best, elapsed(x.io, start));
            }
            return @max(0, best - msAt(x.inner.shared_costs, ids.len)) / @as(f64, @floatFromInt(ids.len * far));
        }

        /// Holds run serially. Time the real block, lattice readback and selection, behind a short prefix and a long.
        fn holdMs(x: *Self, ids: []const u32) !struct { ms: f64, row_ms: f64 } {
            const n = @min(ids.len - 1, x.b.m.context -| 1);
            if (n == 0) return error.PastContext;
            var stream = try lanes.Stream.init(x.gpa, .{ .id = "hold", .prompt = ids[0..n], .max_new = 1 });
            defer stream.deinit(x.gpa);
            const target = x.b.backend();
            defer x.b.tap_chunk_stream = null;
            try target.prefill(&stream);
            defer target.release(&stream);
            x.lent = &stream;
            defer x.lent = null;
            const dr = x.drafter();
            try dr.open(&stream);
            defer dr.release(&stream);
            const features = try target.features(&stream, dr.taps(), 0, @intCast(n));
            var item: lanes.drafter.Hold = .{ .stream = &stream, .pending = ids[n], .position = 1, .depth = x.inner.depth };
            var ms: [2]f64 = @splat(0);
            const spans = @max(1, @min(long_rows, x.b.m.context - 1) / n); // the prefix repeated
            for ([_]usize{ 1, spans }, &ms) |to, *best| {
                while (item.position <= to * n) : (item.position += n)
                    try dr.absorb(&.{.{ .stream = &stream, .features = features, .start = item.position - 1, .follow = ids[1..][0..n] }});
                try x.b.e.s.synchronize();
                best.* = std.math.inf(f64);
                for (0..4) |run| {
                    const start = std.Io.Clock.awake.now(x.io);
                    try dr.hold(&.{item});
                    if (run != 0) best.* = @min(best.*, elapsed(x.io, start));
                }
            }
            return .{ .ms = ms[0], .row_ms = if (spans > 1) @max(0, ms[1] - ms[0]) / @as(f64, @floatFromInt((spans - 1) * n)) else 0 };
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
            const f = try x.b.backend().features(x.lent orelse s, x.graph.config.tapIds(), if (x.lent == null) start else 0, count);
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

/// --drafter-bits: 4 (the default) rounds the draft's fusion and layer projections to NVFP4 at load, 0 keeps them.
pub fn prepared(bits: u8) !op.Preparation {
    return switch (bits) {
        0 => .{ .mode = .bf16_reference },
        4 => .{ .mode = .prepared_q4_reference, .quantization_verified = true, .source_sha256 = nvfp4.signature() },
        else => error.DrafterBitsUnsupported,
    };
}

fn elapsed(io: std.Io, start: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
}

/// Rows timed for `streams`: one, a plain round's, a round of blocks', a round of whole copy windows.
fn grid(out: *[4]u32, streams: usize, depth: u32) []const u32 {
    var n: usize = 0;
    for ([_]usize{ 1, streams, streams * (depth + 1), streams * backend.max_window }) |w| {
        const rows: u32 = @intCast(@min(w, backend.round_rows));
        if (n > 0 and rows <= out[n - 1]) continue;
        out[n] = rows;
        n += 1;
    }
    return out[0..n];
}

fn spread(chains: []Chain, streams: usize, ids: []const u32) []const Chain {
    const n = @min(streams, ids.len);
    var at: usize = 0;
    for (chains[0..n], 0..) |*ch, i| {
        const rows = ids.len / n + @intFromBool(i < ids.len % n);
        ch.* = .{ .slot = i, .p0 = 0, .tokens = ids[at..][0..rows] };
        at += rows;
    }
    return chains[0..n];
}

/// A round's ms at `rows`: on the line between the timed widths around it.
fn msAt(costs: []const lanes.config.Cost, rows: usize) f64 {
    var lo = costs[0];
    for (costs[1..]) |hi| {
        if (rows <= hi.width) {
            const t = @as(f64, @floatFromInt(rows - lo.width)) / @as(f64, @floatFromInt(hi.width - lo.width));
            return lo.ms + t * (hi.ms - lo.ms);
        }
        lo = hi;
    }
    return lo.ms;
}

/// The most streams a round drafts for: serial blocks hold up all of them, so one more token from each must pay.
fn mostDrafting(costs: []const lanes.config.Cost, streams: usize, depth: u32, block_ms: f64) u32 {
    var n: u32 = 1;
    while (n < streams) : (n += 1) {
        const k: usize = n + 1;
        const blocks = block_ms * @as(f64, @floatFromInt(k));
        if (msAt(costs, k * (depth + 1)) + blocks > 2 * msAt(costs, k)) break;
    }
    return n;
}

/// The drafter owns the tables for the lifetime of the lane rule.
const Prices = struct {
    shared: [4]lanes.config.Cost = undefined,
    hold: [1]lanes.hold_price.HoldCost = undefined,

    /// `timer.time(rows)` runs one round: twice untimed (eager, then its graph's capture), then the faster of two.
    fn measure(p: *Prices, inner: *df.drafter.Drafter(lanes), timer: anytype, streams: usize, block_ms: f64) !void {
        if (!(block_ms > 0) or !std.math.isFinite(block_ms)) return error.InvalidHoldCost;
        var rows: [4]u32 = undefined;
        const timed = grid(&rows, streams, inner.depth);
        for (p.shared[0..timed.len], timed) |*c, w| {
            for (0..2) |_| _ = try timer.time(w);
            c.* = .{ .width = w, .ms = @min(try timer.time(w), try timer.time(w)) };
            if (!(c.ms > 0) or !std.math.isFinite(c.ms)) return error.InvalidWindowCost;
        }
        const most = mostDrafting(p.shared[0..timed.len], streams, inner.depth, block_ms);
        inner.shared_costs = p.shared[0..timed.len];
        p.hold = .{.{ .streams = 1, .depth = inner.depth, .ms = block_ms }};
        inner.hold_costs = &p.hold;
        inner.shared_most = most;
        inner.lone_only = most < 2;
    }
};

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
    p.copy_first = true;
    p.absorb_rows = draft_ops.absorb_rows;
    p.lone_only = true; // until `reserve` times its shared rounds
    return p;
}

/// The refusals a --drafter on the dense engine words; null: not one of these.
pub fn words(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.DraftForAnotherTarget, error.DraftTargetLayersMissing => "--drafter: this DFlash2 checkpoint was made for another target (its width, vocabulary or tapped step count differ)",
        error.NotStockDFlash2, error.UnsupportedDraftTaps => "--drafter: this DFlash2 checkpoint is not a published shape the CUDA dense engine admits (its taps, layers, norms or rope differ)",
        error.DrafterBitsUnsupported => "--drafter-bits: the CUDA dense engine takes 4 (NVFP4, rounded at load) or 0 (BF16, as published)",
        error.BadDraftConfig, error.DFlash2Config => "--drafter: the drafter's config.json is not a DFlash2 config this server reads",
        error.DraftLayerTypes => "--drafter: the drafter's layer_types does not name one attention type for each of its layers",
        error.DFlash2Weights, error.DFlash2Tensors, error.DraftTensorCoverage, error.DraftNativeDType, error.ProjectionShape => "--drafter: the drafter's model.safetensors does not hold the DFlash2 tensors its config names (BF16, by name and shape)",
        else => null,
    };
}

test "--drafter-bits: 4 is the NVFP4 rounding, 0 the published BF16, and another width is refused by name" {
    const t = std.testing;
    for ([_]u8{ 4, 0 }, [_]op.Mode{ .prepared_q4_reference, .bf16_reference }) |bits, mode| {
        const form = try prepared(bits);
        try form.check();
        try t.expectEqual(mode, form.mode);
    }
    try t.expectError(error.DrafterBitsUnsupported, prepared(8));
    try t.expect(std.mem.startsWith(u8, words(error.DrafterBitsUnsupported).?, "--drafter-bits: "));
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

/// The drafter's lane facts for Nanbeige's draft, as `priced` leaves them; its ops are never called.
const Timed = struct {
    graph: dw.Graph = undefined,
    inner: df.drafter.Drafter(lanes) = undefined,
    prices: Prices = .{},

    /// A round's ms on a machine that takes `base` and `row` ms a row.
    const Line = struct {
        base: f64,
        row: f64,
        pub fn time(l: Line, rows: u32) !f64 {
            return l.base + l.row * @as(f64, @floatFromInt(rows));
        }
    };

    fn open(x: *Timed) !void {
        const c = try dcfg.parse(std.testing.allocator, dcfg.nanbeige_fixture);
        x.graph.config = c;
        x.inner = priced(.{ .gpa = std.testing.allocator, .ops = undefined, .graph = &x.graph, .source = undefined, .depth = c.depth(), .step_ms = step_ms, .entries = &.{} }, c);
    }
};

/// The Tiny target's lane facts with `x`'s drafter on it.
fn attached(x: *Timed) !lanes.Model {
    const D = backend.Dense(@import("tiny_test.zig").Tiny);
    var target: D = undefined;
    return lanes.shared_head_cost_check.attached(target.facts(), x.inner.drafter().facts());
}

test "a dense recipe with a --drafter starts: a lone stream drafts untimed, shared rounds once timed" {
    const a = std.testing.allocator;
    var x: Timed = .{};
    try x.open();
    for ([_]bool{ false, true }) |timed| {
        if (timed) try x.prices.measure(&x.inner, Timed.Line{ .base = 57.6, .row = 0.15 }, 8, 11.7);
        x.inner.hold_row_ms, x.inner.verify_row_ms = .{ 0.0005, 0.0004 };
        const m = try attached(&x);
        var cfg = try lanes.Config.init(a, m, m.exact_width, m.exact_width - 1);
        defer cfg.deinit(a);
        try std.testing.expect(cfg.family_mtp and cfg.family_streams and cfg.most_drafts == 7);
        try cfg.checkSharedPrices();
        try std.testing.expectEqual([3]bool{ timed, timed, false }, .{ cfg.headsAt(2), cfg.headsAt(4), cfg.headsAt(5) });
        try std.testing.expectEqual([2]f64{ 0.0005, 0.0004 }, .{ cfg.k.hold_row_ms, cfg.k.verify_row_ms });
        cfg.shared_heads = true; // and the start check still refuses a recipe that would draft shared rounds unpriced
        if (!timed) try std.testing.expectError(error.UnpricedSharedDrafts, cfg.checkSharedPrices());
    }
}

test "shared rounds draft for as many streams as one more token each pays their serial blocks" {
    const cases = [_]struct { block: f64, streams: usize, most: u32 }{
        .{ .block = 11.7, .streams = 8, .most = 4 },
        .{ .block = 11.7, .streams = 3, .most = 3 },
        .{ .block = 0.7, .streams = 8, .most = 8 },
        .{ .block = 16, .streams = 8, .most = 3 },
        .{ .block = 60, .streams = 8, .most = 1 },
    };
    for (cases) |c| {
        var x: Timed = .{};
        try x.open();
        try x.prices.measure(&x.inner, Timed.Line{ .base = 57.6, .row = 0.15 }, c.streams, c.block);
        const f = x.inner.drafter().facts();
        try std.testing.expectEqual(c.most, f.shared_most);
        try std.testing.expectEqual(c.most > 1, f.shared_heads);
        // the widest timed round holds whole copy windows, so no wider round is priced past the table
        try std.testing.expectEqual(c.streams * backend.max_window, f.shared_costs[f.shared_costs.len - 1].width);
    }
}

test "streams draft together up to the timed count, and again as others end, over the rows they owed" {
    const t = std.testing;
    const a = t.allocator;
    var x: Timed = .{};
    try x.open();
    try x.prices.measure(&x.inner, Timed.Line{ .base = 57.6, .row = 0.15 }, 8, 11.7);
    const news = [8]u32{ 160, 24, 90, 24, 90, 24, 90, 24 }; // eight live, then four, then one
    var plain: [8][160]u32 = undefined;
    for ([_]bool{ false, true }) |drafts| {
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var head: lanes.drafted_fixture.FakeDrafter = .{ .facts_ = x.inner.drafter().facts() };
        defer head.deinit();
        var both = try lanes.drafted.Drafted.init(a, target.backend(), head.drafter());
        defer both.deinit();
        const m = try attached(&x);
        var cfg = try lanes.Config.init(a, m, m.exact_width, m.exact_width - 1);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, both.backend(), clock.clock());
        defer e.deinit();
        var streams: [8]lanes.Stream = undefined;
        var opened: usize = 0;
        defer for (streams[0..opened]) |*s| s.deinit(a);
        for (&streams, news, 0..) |*s, n, j| {
            s.* = try lanes.Stream.init(a, .{ .id = "abcdefgh"[j..][0..1], .prompt = &.{ 1, @intCast(j + 2) }, .max_new = n, .drafts = drafts });
            opened += 1;
            try e.addStream(s);
        }
        var held = [3]usize{ 0, 0, 0 }; // drafts held by rounds of over four streams, of two to four, and alone
        var owed: usize = 0;
        while (e.activeCount() > 0) {
            const live = e.activeCount();
            const before = head.live_rows;
            try e.step();
            if (e.activeCount() != live) continue; // a stream ended in it: the next round is another count's
            for (&streams) |*s| if (!s.finished) if (s.next) |n| {
                held[if (live > 4) 0 else if (live > 1) 1 else 2] += n.count;
            };
            if (live > 4 and head.live_rows == before) owed += 1;
        }
        for (&streams, news, &plain) |*s, n, *p| {
            try t.expectEqual(n, s.emitted().len);
            if (drafts) try t.expectEqualSlices(u32, p[0..n], s.emitted()) else @memcpy(p[0..n], s.emitted());
        }
        try t.expect(held[0] == 0 and (held[1] > 0) == drafts and (held[2] > 0) == drafts);
        if (drafts) try t.expect(owed > 0); // rounds of eight absorbed nothing; the drafter then held from every row
    }
}

test "timed rows spread over the admitted slots, whole windows at most" {
    const t = std.testing;
    var ids: [backend.round_rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    var chains: [backend.round_rows]Chain = undefined;
    var rows: [4]u32 = undefined;
    try t.expectEqualSlices(u32, &.{ 1, 4, 32, 64 }, grid(&rows, 4, 7));
    try t.expectEqualSlices(u32, &.{ 1, 32, 128 }, grid(&rows, 32, 7)); // the round's most rows
    for ([_]usize{ 2, 3, 4, 8, 16, 128 }) |streams| for (grid(&rows, streams, 7)) |w| {
        const batch = spread(&chains, streams, ids[0..w]);
        try t.expectEqual(@min(w, streams), batch.len);
        var at: usize = 0;
        for (batch, 0..) |ch, slot| {
            try t.expect(ch.slot == slot and ch.p0 == 0 and ch.tokens.len > 0 and ch.tokens.len <= backend.max_window);
            try t.expectEqualSlices(u32, ids[at..][0..ch.tokens.len], ch.tokens);
            at += ch.tokens.len;
        }
        try t.expectEqual(w, at);
    };
}

test "a missing block or round price fails, and the drafter keeps to lone rounds" {
    const t = std.testing;
    const Broken = struct {
        pub fn time(_: @This(), rows: u32) !f64 {
            return if (rows == 32) 0 else 10;
        }
    };
    var x: Timed = .{};
    try x.open();
    try t.expectError(error.InvalidHoldCost, x.prices.measure(&x.inner, Broken{}, 4, std.math.nan(f64)));
    try t.expectError(error.InvalidWindowCost, x.prices.measure(&x.inner, Broken{}, 4, 1));
    const f = x.inner.drafter().facts();
    try t.expect(f.shared_costs.len == 0 and !f.shared_heads);
}
