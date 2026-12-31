//! CUDA DSpark adapter: committed target taps into per-stream speculative heads.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const dspark = @import("dspark.zig");
const dsp = @import("dspark_ops.zig");
const ops = @import("ops.zig");
const dm = @import("core").draft_metadata;
const drafter_meta = @import("drafter_metadata.zig");
const engine = @import("loop_engine.zig");

const sys = @import("sys");
const round_costs = @import("cuda_round_costs.zig");
const pack = @import("cuda_pack.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const prior = [_]f64{ 0.55, 0.45, 0.35 };
/// Verify rows one slot covers a round: its drafts plus the newest row.
const block_rows = dspark.rows;

fn nowMs() f64 {
    var ts: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

fn stepMs(shallow: f64, deep: f64) f64 {
    return @max(deep - shallow, 0.0) / @as(f64, dspark.depth - 1);
}

fn priceCounts(streams: u32, buf: *[4]usize) []const usize {
    buf.* = .{ 1, 4, 8, 16 };
    if (streams > 1 and streams < 4) buf[1] = streams;
    for (buf, 0..) |count, i| if (count > streams) return buf[0..i];
    return buf;
}

const Entry = struct {
    context: dspark.Context,
    held: [dspark.depth]u32 = undefined,
    count: usize = 0,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *engine.Model,
    kernels: *engine.Kernels,
    context: u32,
    lane: cuda.qmmf.Lane,
    weights: dspark.Weights,
    head: dspark.Head,
    entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,
    io: std.Io = undefined,
    step_ms: f64 = 0, // a deeper hold's marginal price per step
    lone: [block_rows]lanes.config.Cost = undefined, // a lone round's verify forward by rows (one slot)
    n_lone: usize = 0,
    shared: [round_costs.widths.len]lanes.config.Cost = undefined, // the target's verify forwards by total rows
    n_shared: usize = 0, // none timed: shared rounds verify copies
    hold: [8]lanes.hold_price.HoldCost = undefined, // batched block passes by streams and depth
    n_hold: usize = 0,

    pub fn validateBeforeLoad(
        gpa: std.mem.Allocator,
        io: std.Io,
        target: *const @import("config.zig").Config,
        target_dir: ?[]const u8,
        dir: []const u8,
        diag: ?*dm.Diagnostic,
    ) !dm.ResolvedMetadata {
        const resolved = try drafter_meta.validateDSpark(gpa, io, target, target_dir, dir, diag);
        const mtp = target.mtp orelse return error.DSparkNotConfigured;
        if (mtp.layers != 3 or mtp.q_heads != 24 or mtp.kv_heads != 8 or mtp.head_dim != 128 or
            mtp.inter != dspark.inter or mtp.window != 1024 or mtp.block != dspark.rows or
            mtp.rank != dspark.rank or mtp.rope_theta != 1e6 or mtp.taps_n != dspark.taps.len or
            !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &dspark.taps) or
            !mtp.local[0] or mtp.local[1] or !mtp.local[2])
            return error.UnsupportedDSparkConfig;
        return resolved;
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *engine.Model, kernels: *engine.Kernels, s: cuda.Stream, target_dir: []const u8, dir: []const u8) !*Drafter {
        var diag: dm.Diagnostic = .{};
        _ = validateBeforeLoad(gpa, io, &target.w.c, target_dir, dir, &diag) catch |err| {
            if (diag.len > 0) std.log.err("inkling2 CUDA DSpark metadata refused ({s}): {s}", .{ @errorName(err), diag.text() });
            return err;
        };
        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        const d = target.d;
        var weights = try dspark.load(gpa, io, d, target_dir, dir, target.w.c.text.vocab, target.w.c.text.unpadded_vocab);
        errdefer weights.deinit(gpa);
        var lane = try cuda.qmmf.Lane.load(d, (try d.currentCapability()) / 10);
        errdefer lane.unload();
        const head = try dspark.Head.init(gpa, d, &weights, &kernels.draft.?, &kernels.glue, .{ .w = target.w, .lane = &lane, .unembed = weights.unembed }, target.context);
        out.* = .{
            .gpa = gpa,
            .target = target,
            .kernels = kernels,
            .d = d,
            .s = s,
            .context = @intCast(target.context),
            .lane = lane,
            .weights = weights,
            .head = head,
        };
        // A Head points at the owners, not the temporary values from load.
        out.head.w = &out.weights;
        out.head.t.lane = &out.lane;
        out.io = io;
        errdefer out.unwindInit();
        try pack.callPaused(Drafter.warm, .{out});
        try pack.callPaused(Drafter.priceLone, .{out});
        std.log.info("inkling2 CUDA DSpark: loaded {s} (a draft step {d:.3} ms, {d} lone verify widths)", .{ dir, out.step_ms, out.n_lone });
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        cuda.completion.drain(out.d, out.s, "the inkling2 CUDA DSpark drafter did not drain before its buffers were freed");
        var it = out.entries.valueIterator();
        while (it.next()) |entry| {
            entry.*.context.deinit();
            out.gpa.destroy(entry.*);
        }
        out.entries.deinit(out.gpa);
        out.head.deinit(out.gpa);
        out.lane.unload();
        out.weights.deinit(out.gpa);
        out.gpa.destroy(out);
    }

    pub fn reserve(out: *Drafter, streams: u32) !void {
        if (streams > engine.max_slots) return error.Inkling2TooManyStreams;
        if (streams > out.head.po_streams and out.head.po_streams > 0) try out.s.synchronize();
        try out.head.reservePartials(streams);
        if (streams >= 2 and out.n_shared == 0) try pack.callPaused(Drafter.price, .{ out, streams });
    }

    /// A failed warm or pricing pass leaves the head's buffers live: drain the stream, then free them.
    pub fn unwindInit(out: *Drafter) void {
        cuda.completion.drain(out.d, out.s, "the inkling2 CUDA DSpark drafter's late initialization did not drain before its buffers were freed");
        out.head.deinit(out.gpa);
    }

    pub fn scratch(out: *Drafter, limit: u32) !dspark.Context {
        var ctx = try dspark.Context.init(out.d, out.context);
        errdefer {
            cuda.completion.drain(out.d, out.s, "an inkling2 CUDA DSpark scratch context's clears did not drain before it was freed");
            ctx.deinit();
        }
        // The head and global ring already reserve the transient block beyond the committed context.
        ctx.end = @min(limit, out.context);
        // draftMany attends the committed span plus its transient block: a skipped clear hands it stale bytes.
        for (ctx.k, ctx.v) |k, v| {
            try out.d.check(out.d.api.cuMemsetD8Async(k.ptr, 0, k.len, out.s.handle), "cuMemsetD8Async");
            try out.d.check(out.d.api.cuMemsetD8Async(v.ptr, 0, v.len, out.s.handle), "cuMemsetD8Async");
        }
        try out.d.check(out.d.api.cuMemsetD8Async(ctx.newest.ptr, 0, ctx.newest.len, out.s.handle), "cuMemsetD8Async");
        return ctx;
    }

    /// Block passes at depth 1 and `dspark.depth` on one scratch context, last of three: a step's marginal price.
    pub fn warm(out: *Drafter) !void {
        var ctx = try out.scratch(dspark.absorb_rows);
        defer ctx.deinit();
        errdefer cuda.completion.drain(out.d, out.s, "an inkling2 CUDA DSpark warm pass did not drain before its scratch context was freed");
        const contexts = [_]*dspark.Context{&ctx};
        const pending = [_]u32{1};
        var picks: [dspark.rows]u32 = undefined;
        var ms1: f64 = 0;
        var ms7: f64 = 0;
        for ([_]usize{ 1, dspark.depth }) |dep| {
            for (0..3) |run| {
                const started = nowMs();
                try out.head.draftMany(out.s, &contexts, &pending, dep, &picks);
                try out.s.synchronize();
                if (run == 2) {
                    if (dep == 1) ms1 = nowMs() - started else ms7 = nowMs() - started;
                }
            }
        }
        out.step_ms = stepMs(ms1, ms7);
    }

    /// A lone round's verify forward by rows 1 .. block_rows on one slot: the depth rule prices lone depths from it.
    fn priceLone(out: *Drafter) !void {
        var timed: [round_costs.widths.len]lanes.config.Cost = undefined;
        const n = try round_costs.time(@constCast(out.target), out.kernels, out.s, out.io, 1, block_rows, &timed);
        out.n_lone = round_costs.chainCosts(timed[0..n], round_costs.slotRows(block_rows, out.context), &out.lone);
    }

    /// Shared rounds' prices once the target holds `streams` slots: forwards and held blocks by count and depth.
    fn price(out: *Drafter, streams: u32) !void {
        const n = try round_costs.time(@constCast(out.target), out.kernels, out.s, out.io, streams, block_rows, &out.shared);
        var buf: [4]usize = undefined;
        const counts = priceCounts(streams, &buf);
        out.n_hold = 0;
        for (counts) |sc| {
            for ([_]usize{ 1, dspark.depth }) |dep| {
                out.hold[out.n_hold] = .{ .streams = @intCast(sc), .depth = @intCast(dep), .ms = try out.holdMs(sc, dep) };
                out.n_hold += 1;
            }
        }
        out.n_shared = n;
        std.log.info("inkling2 CUDA DSpark: {d} verify widths, {d} held-block prices across {d} stream counts", .{ n, out.n_hold, counts.len });
    }

    /// One batched draftMany at `depth` over `k` scratch contexts, fastest of four.
    pub fn holdMs(out: *Drafter, k: usize, depth: usize) !f64 {
        var storage: [engine.max_slots]dspark.Context = undefined;
        var contexts: [engine.max_slots]*dspark.Context = undefined;
        var made: usize = 0;
        defer for (storage[0..made]) |*c| c.deinit();
        errdefer cuda.completion.drain(out.d, out.s, "an inkling2 CUDA DSpark held-block pass did not drain before its scratch contexts were freed");
        for (storage[0..k], 0..) |*c, i| {
            c.* = try out.scratch(dspark.local_ring);
            contexts[i] = c;
            made += 1;
        }
        const pending: [engine.max_slots]u32 = @splat(1);
        var picks: [engine.max_slots * dspark.rows]u32 = undefined;
        var best = std.math.inf(f64);
        for (0..4) |run| {
            const started = nowMs();
            try out.head.draftMany(out.s, contexts[0..k], pending[0..k], depth, picks[0 .. k * dspark.rows]);
            try out.s.synchronize();
            if (run > 0) best = @min(best, nowMs() - started);
        }
        return best;
    }

    pub fn drafter(out: *Drafter) dr.Drafter {
        return .{ .kind = "DSpark", .ptr = out, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .release = releaseFn,
        } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &dspark.taps;
    }

    /// Device bytes one additional stream allocates across its KV rings, newest row, and attention partials.
    pub fn streamBytes(context: u32) usize {
        return 2 * (@as(usize, 2 * dspark.local_ring) + dspark.globalRing(context)) * dspark.kv * 2 + dspark.hidden * 2 + dspark.Head.partialsPerStream(context);
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const out = cast(ptr);
        return .{
            .shared_heads = out.n_shared > 0,
            .depth = dspark.depth,
            .step_ms = out.step_ms,
            .prior = &prior,
            .plain_guard = false,
            .fixed_block = true,
            .batched = true,
            .copy_first = true,
            .copy_match = 12,
            .limit_shared_drafts = true,
            .window_costs = out.lone[0..out.n_lone],
            .shared_costs = out.shared[0..out.n_shared],
            .hold_costs = out.hold[0..out.n_hold],
            .stream_bytes = streamBytes(out.context),
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const out = cast(ptr);
        if (out.entries.contains(stream)) return error.DSparkStreamAlreadyOpen;
        if (out.entries.count() >= engine.max_slots) return error.Inkling2TooManyStreams;
        const entry = try out.gpa.create(Entry);
        errdefer out.gpa.destroy(entry);
        entry.* = .{ .context = try dspark.Context.init(out.d, out.context) };
        errdefer entry.context.deinit();
        try out.entries.put(out.gpa, stream, entry);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const out = cast(ptr);
        if (out.entries.fetchRemove(stream)) |owned| {
            out.s.synchronize() catch {};
            owned.value.context.deinit();
            out.gpa.destroy(owned.value);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const out = cast(ptr);
        for (items) |item| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != dspark.taps.len * dspark.hidden * 2 or f.rows == 0 or f.rows != item.follow.len)
                return error.DraftFeaturesUnsupported;
            try out.head.absorb(out.s, &entry.context, f.buffer + f.offset, item.start, f.rows);
            entry.count = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const out = cast(ptr);
        if (items.len == 0 or items.len > engine.max_slots) return error.DSparkHoldGeometry;
        var contexts: [engine.max_slots]*dspark.Context = undefined;
        var pending: [engine.max_slots]u32 = undefined;
        var max_depth: usize = 0;
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            if (item.lanes != null or item.depth == 0 or item.depth > dspark.depth or
                item.position != entry.context.end + 1) return error.DSparkHoldGeometry;
            contexts[i] = &entry.context;
            pending[i] = item.pending;
            max_depth = @max(max_depth, item.depth);
        }
        var picks: [engine.max_slots * dspark.rows]u32 = undefined;
        try out.head.draftMany(out.s, contexts[0..items.len], pending[0..items.len], max_depth, picks[0 .. items.len * dspark.rows]);
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream).?;
            @memcpy(entry.held[0..item.depth], picks[i * dspark.rows + 1 ..][0..item.depth]);
            entry.count = item.depth;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
        const out = cast(ptr);
        if (streams.len != destinations.len) return error.DraftHeldCount;
        for (streams, destinations) |stream, dest| {
            const entry = out.entries.get(stream) orelse return error.DraftStreamUnknown;
            if (dest.len > entry.count) return error.DraftHeldFewer;
            @memcpy(dest, entry.held[0..dest.len]);
        }
    }
};

test "dspark streamBytes matches one stream's context rings, newest row, and partials" {
    const Hook = struct {
        bytes: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.bytes += len;
            const p = h.next;
            h.next += std.mem.alignForward(u64, len, 512);
            return p;
        }
        fn free(_: *anyopaque, _: u64) bool {
            return true;
        }
    };
    const drv: *const cuda.Driver = @ptrFromInt(0x1000);
    var rec: Hook = .{};
    const prev = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Hook.alloc, .free = Hook.free });
    defer cuda.memory.setHook(prev);
    const context: u32 = 8192;
    var ctx = try dspark.Context.init(drv, context);
    defer ctx.deinit();
    try std.testing.expectEqual(rec.bytes + dspark.Head.partialsPerStream(context), Drafter.streamBytes(context));
}

test "DSpark prices admitted stream counts and only the six extra draft steps" {
    var buf: [4]usize = undefined;
    try std.testing.expectEqualSlices(usize, &.{ 1, 2 }, priceCounts(2, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 1, 3 }, priceCounts(3, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 1, 4 }, priceCounts(7, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 1, 4, 8, 16 }, priceCounts(16, &buf));
    try std.testing.expectEqual(@as(f64, 0.5), stepMs(1, 4));
    try std.testing.expectEqual(@as(f64, 0), stepMs(4, 1));
}

test "Mini DSpark startup: an untimed head stays unpriced, a timed one reports costs" {
    const a = std.testing.allocator;
    var target: @import("loop_backend.zig").Backend = undefined;
    target.copy_drafts = true;
    var draft: Drafter = undefined;
    draft.context = 128;
    draft.step_ms = 0;
    draft.n_lone = 0;
    draft.n_shared = 0;
    draft.n_hold = 0;
    var wrap: lanes.drafted.Drafted = .{ .gpa = a, .target = undefined, .drafter = draft.drafter() };
    defer wrap.deinit();
    for ([_]u32{ 1, 4 }) |streams| {
        var model = wrap.facts(target.facts());
        model.max_streams = streams;
        try std.testing.expect(model.mtp and model.fixed_draft_block);
        try std.testing.expect(!model.shared_heads);
        try std.testing.expect(model.window_costs_lone and model.shared_costs.len == 0);
        var config = try lanes.Config.init(a, model, engine.window_rows, engine.window_rows - 1);
        defer config.deinit(a);
        try config.checkSharedPrices();
        try std.testing.expect(config.family_mtp and config.most_drafts > 0);
        model.shared_heads = true;
        var invalid = try lanes.Config.init(a, model, engine.window_rows, engine.window_rows - 1);
        defer invalid.deinit(a);
        try std.testing.expectError(error.UnpricedSharedDrafts, invalid.checkSharedPrices());
    }
    // A timed head reports its tables: lone rows, shared totals, and a batched hold's price.
    draft.step_ms = 0.4;
    draft.lone[0] = .{ .width = 1, .ms = 0.5 };
    draft.lone[1] = .{ .width = 2, .ms = 0.9 };
    draft.lone[2] = .{ .width = 3, .ms = 1.3 };
    draft.n_lone = 3;
    draft.shared[0] = .{ .width = 1, .ms = 0.5 };
    draft.shared[1] = .{ .width = 2, .ms = 0.9 };
    draft.shared[2] = .{ .width = 4, .ms = 1.7 };
    draft.n_shared = 3;
    draft.hold[0] = .{ .streams = 1, .depth = 1, .ms = 0.8 };
    draft.hold[1] = .{ .streams = 4, .depth = dspark.depth, .ms = 1.6 };
    draft.n_hold = 2;
    for ([_]u32{ 1, 4 }) |streams| {
        var model = wrap.facts(target.facts());
        model.max_streams = streams;
        try std.testing.expect(model.shared_heads and model.window_costs_lone);
        try std.testing.expectEqual(@as(u32, 7), model.drafts);
        try std.testing.expect(model.limit_shared_drafts);
        try std.testing.expectEqual(@as(usize, 3), model.window_costs.len);
        try std.testing.expectEqual(@as(usize, 3), model.shared_costs.len);
        try std.testing.expectEqual(@as(usize, 2), model.hold_costs.len);
        var config = try lanes.Config.init(a, model, engine.window_rows, engine.window_rows - 1);
        defer config.deinit(a);
        try config.checkSharedPrices();
        try std.testing.expect(config.family_mtp and config.most_drafts > 0);
    }
}

test {
    _ = @import("cuda_dspark_test.zig");
}
