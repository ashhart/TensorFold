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

const dr = lanes.drafter;
const Stream = lanes.Stream;
const prior = [_]f64{ 0.55, 0.45, 0.35 };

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
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        out.s.synchronize() catch {};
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
            .shared_heads = false,
            .depth = 2, // longer shared verification windows spend more target work on rejected proposals
            .step_ms = 0,
            .prior = &prior,
            .plain_guard = false,
            .fixed_block = true,
            .batched = true,
            .copy_first = true,
            .copy_match = 12,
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

test "Mini DSpark startup: unpriced heads draft only lone rounds at one and four streams" {
    const a = std.testing.allocator;
    var target: @import("loop_backend.zig").Backend = undefined;
    target.copy_drafts = true;
    var draft: Drafter = undefined;
    draft.context = 128;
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
}

test "Drafter.reserve sizes the partials the server's stream count asks for, with rollback" {
    const Sync = struct {
        const abi = cuda.abi;
        var calls: usize = 0;
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            calls += 1;
            return abi.success;
        }
        fn name(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
            out.* = "mock";
            return 0;
        }
    };
    const Hook = struct {
        allocs: usize = 0,
        frees: usize = 0,
        bytes: usize = 0,
        live: i64 = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.allocs += 1;
            h.bytes += len;
            h.live += 1;
            const p = h.next;
            h.next += std.mem.alignForward(u64, len, 512);
            return p;
        }
        fn free(ctx: *anyopaque, _: u64) bool {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.frees += 1;
            h.live -= 1;
            return true;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuStreamSynchronize = Sync.sync;
    driver.api.cuGetErrorName = Sync.name;
    driver.api.cuGetErrorString = Sync.name;
    const w_proj: dspark.Proj = .{
        .qkv = cuda.modelopt.bf16Weight(0, dspark.query + 2 * dspark.kv, dspark.hidden),
        .ctx_kv = cuda.modelopt.bf16Weight(0, 2 * dspark.kv, dspark.hidden),
        .o = cuda.modelopt.bf16Weight(0, dspark.hidden, dspark.query),
        .gu = cuda.modelopt.bf16Weight(0, 2 * dspark.inter, dspark.hidden),
        .down = cuda.modelopt.bf16Weight(0, dspark.hidden, dspark.inter),
    };
    const w: dspark.Weights = .{
        .proj = .{ w_proj, w_proj, w_proj },
        .norms = undefined,
        .alpha = 0,
        .dflare = 0,
        .mask = 0,
        .norm = 0,
        .hidden_w = 0,
        .hidden_b = 0,
        .markov = 0,
        .rnn = 0,
        .rnn_b = 0,
        .unembed = cuda.modelopt.bf16Weight(0, 200_058, dspark.hidden),
    };
    var tw: @import("loop_weights.zig").Weights = undefined;
    tw.c.text.unpadded_vocab = 200_058;
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false;
    const drv: *const cuda.Driver = @ptrFromInt(0x1000);
    const dk: *const dsp.Kernels = @ptrFromInt(0x2000);
    const glue: *const ops.Kernels = @ptrFromInt(0x3000);
    const target: dspark.Target = .{ .w = &tw, .lane = &lane, .unembed = w.unembed };
    var rec: Hook = .{};
    const prev = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Hook.alloc, .free = Hook.free });
    defer cuda.memory.setHook(prev);
    {
        var d: Drafter = undefined;
        d.gpa = std.testing.allocator;
        d.d = &driver;
        d.s = .{ .d = &driver, .handle = @ptrFromInt(16) };
        d.kernels = undefined;
        d.target = undefined;
        d.context = 8192;
        d.lane = lane;
        d.weights = w;
        d.entries = .empty;
        d.head = try dspark.Head.init(std.testing.allocator, drv, &w, dk, glue, target, 8192);
        defer {
            d.head.deinit(std.testing.allocator);
            d.entries.deinit(d.gpa);
        }
        try std.testing.expectEqual(@as(usize, 1), d.head.po_streams);
        const partials = dspark.Head.partialsPerStream(8192);
        const one = Drafter.streamBytes(8192);
        try std.testing.expectEqual(partials, one - (one - partials));
        // The first grow past the reserved stream synchronizes the stream, then replaces the buffers.
        const bytes_before = rec.bytes;
        const frees_before = rec.frees;
        try d.reserve(4);
        try std.testing.expectEqual(@as(usize, 1), Sync.calls);
        try std.testing.expectEqual(@as(usize, 4), d.head.po_streams);
        try std.testing.expectEqual(4 * partials, rec.bytes - bytes_before);
        try std.testing.expectEqual(frees_before + 2, rec.frees);
        // A re-reserve at or below the count is a no-op; a stream count past the cap is refused by name.
        const allocs_after = rec.allocs;
        try d.reserve(1);
        try d.reserve(4);
        try std.testing.expectEqual(allocs_after, rec.allocs);
        try std.testing.expectError(error.Inkling2TooManyStreams, d.reserve(engine.max_slots + 1));
        // A failed growth rolls back: the prior buffers stay, and no allocation leaks.
        const live_before = rec.live;
        const used_before = cuda.memory.usage(false).device;
        const maxc = d.head.cap / dsp.chunk + 2;
        const grow_bytes: u64 = @as(u64, engine.max_slots) * maxc * dspark.rows * 24 * dsp.head_dim * 4;
        const prev_lim = try cuda.memory.setAllocationLimit(used_before + grow_bytes);
        defer _ = cuda.memory.setAllocationLimit(prev_lim) catch {};
        try std.testing.expectError(error.OutOfDeviceMemory, d.reserve(engine.max_slots));
        try std.testing.expectEqual(@as(usize, 4), d.head.po_streams);
        try std.testing.expectEqual(live_before, rec.live);
        _ = try cuda.memory.setAllocationLimit(prev_lim);
        // The cap itself fits, so the whole server range reserves.
        try d.reserve(engine.max_slots);
        try std.testing.expectEqual(@as(usize, engine.max_slots), d.head.po_streams);
    }
    try std.testing.expectEqual(rec.allocs, rec.frees);
}
