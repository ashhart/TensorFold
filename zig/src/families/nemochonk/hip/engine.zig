//! Own the selected device, staged checkpoint and one round of working storage. Buffers never outlive their runtime.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const host = @import("host.zig");
const c = host.config;
const abi = host.abi;
const plan = host.plan;
const forward = @import("forward.zig");
const shortlist = @import("shortlist.zig");
const Ops = @import("ops.zig").Ops;
const A = std.mem.Allocator;
const GiB = 1 << 30;
const bytes = std.mem.sliceAsBytes;

pub fn cacheAsked(gib: ?f64, slots: u32) !u64 {
    const n = gib orelse 1;
    if (!std.math.isFinite(n) or n < 0 or n >= 1 << 34) return error.InvalidPromptCache;
    return if (slots == 0) 0 else @intFromFloat(n * GiB);
}

const Sizing = struct {
    memory: host.Footprint,
    chunk: u32,
    cache_bytes: u64,
};

/// Account for download buffers, lane metadata and snapshots on UMA before fitting the first slot.
fn size(p: *const host.weights.Plan, policy: hip.Policy, options: serve.Options, room: u64) !Sizing {
    if (options.streams == 0 or (options.fixed and options.streams > c.max_streams)) return error.InvalidNemochonkCapacity;
    if (options.window == 0 or options.window > c.max_context) return error.InvalidNemochonkCapacity;
    const context: u32 = @intCast(options.window);
    const chunk = try plan.promptChunk(context, policy.prefill_step);
    const asked = try cacheAsked(options.cache_gib, policy.slots);
    const minimum = try host.disk.bytes(1, p.use_mtp);
    const budget = if (asked >= minimum) asked else 0;
    var n: u32 = @intCast(@min(options.streams, c.max_streams));
    while (n > 0) : (n -= 1) {
        const f = try host.Footprint.init(p, .{ .context = context, .streams = n, .use_mtp = p.use_mtp }, 1, chunk, .staged);
        // Includes a host copy of every scored row until keep, and each stream's last row.
        const map_bytes: u64 = if (p.use_mtp) @sizeOf(shortlist.Ids) else 0;
        const buffers = @as(u64, f.work.logits_rows + n + 2) * c.vocab * @sizeOf(f32) + (4 << 20) + map_bytes;
        const spare = room -| buffers;
        const keep = if (options.cache_gib != null) budget else @min(budget, spare -| @max(f.loading, f.serving));
        const retained = if (keep >= minimum) keep else 0;
        f.check(spare -| retained) catch |err| {
            if (options.fixed or n == 1) return err;
            continue;
        };
        return .{ .memory = f, .chunk = chunk, .cache_bytes = retained };
    }
    return error.InsufficientUma;
}

pub const Engine = struct {
    gpa: A,
    driver: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    ops: Ops,
    weights: host.weights.Weights,
    cache: host.state.State,
    work: host.scratch.Scratch,
    matrix: bool,
    depth: u32,
    draft_ids: ?*const shortlist.Ids,
    chunk: u32,
    cache_bytes: u64,
    cache_slots: u32,
    identity: ?u64,
    costs: serve.costs.Costs,
    serving_bytes: u64,

    pub fn init(gpa: A, io: std.Io, dev: hip.Device, dir: []const u8, options: serve.Options) !*Engine {
        const depth = dev.policy.mtp.drafts;
        const use_mtp = depth > 0;
        var checkpoint = try host.weights.Plan.open(gpa, io, dir, use_mtp);
        defer checkpoint.deinit();
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        // Parse and release tokenizer storage before staging the checkpoint on UMA.
        e.draft_ids = if (use_mtp) try shortlist.load(gpa, io, dir) else null;
        errdefer if (e.draft_ids) |ids| gpa.destroy(ids);
        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        e.ctx = try hip.Context.init(&e.driver, dev.index);
        errdefer e.ctx.deinit();
        e.ops = try Ops.load(&e.driver, dev.index);
        errdefer e.ops.unload();
        const pool = try hip.admission.budget(gpa, io, e.ctx);
        const fit = try size(&checkpoint, dev.policy, options, pool.room(0));
        e.chunk = fit.chunk;
        e.serving_bytes = fit.memory.serving;
        e.cache_bytes = fit.cache_bytes;
        e.cache_slots = dev.policy.slots;
        // The disk host binds its verified binary, machine, shards and probe separately, in addition to this suffix.
        e.identity = if (fit.cache_bytes != 0) host.disk.keyFromDir(gpa, io, dir, 0, use_mtp) catch null else null;
        e.matrix = dev.policy.matrix != .off and dev.policy.gemmOn();
        e.depth = depth;
        e.costs = .{};
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        e.weights = try checkpoint.load(gpa, &e.driver, .staged);
        errdefer e.weights.deinit();
        e.cache = try host.state.State.init(&e.driver, fit.memory.cache, .device);
        errdefer e.cache.deinit();
        e.work = try host.scratch.Scratch.init(&e.driver, fit.memory.work, .device);
        errdefer e.work.deinit();
        if (e.draft_ids) |ids| try e.work.storage.device.upload(e.work.layout.mtp.?.draft_ids.off, bytes(ids));
        if (use_mtp) try e.calibrate();
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.ctx.makeCurrent() catch {};
        e.stream.synchronize() catch {};
        e.work.deinit();
        e.cache.deinit();
        e.weights.deinit();
        e.stream.deinit();
        e.ops.unload();
        e.ctx.deinit();
        e.driver.close();
        if (e.draft_ids) |ids| e.gpa.destroy(ids);
        e.gpa.destroy(e);
    }

    pub fn context(e: *const Engine) u32 {
        return e.cache.layout.max_context;
    }

    pub fn rows(e: *const Engine) u32 {
        return e.work.layout.logits_rows;
    }

    fn pass(e: *Engine) forward.Pass {
        return .{
            .stream = e.stream,
            .cache = &e.cache,
            .work = &e.work,
            .ops = &e.ops,
            .model = &e.weights.model,
            .matrix = e.matrix,
            .shortlist = e.draft_ids != null,
        };
    }

    pub fn tokens(ids: []const u32) !void {
        for (ids) |id| if (id >= c.vocab) return error.NemochonkTokenOutOfRange;
    }

    /// Synchronous boundaries keep HtoD metadata writes and DtoH sampling outside the nonblocking launch stream.
    pub fn target(e: *Engine, segments: []const plan.Segment, ids: []const u32, parents: ?[]const i32, logits: u32) !void {
        try tokens(ids);
        var gs: [c.max_streams]abi.GdpSeg = undefined;
        var mr: [plan.prompt_rows]abi.DsaRow = undefined;
        const streams = e.cache.streams[0..e.cache.layout.streams];
        const r = if (parents) |tree| blk: {
            if (segments.len != 1 or segments[0].commit or tree.len != segments[0].rows) return error.InvalidTree;
            break :blk try plan.treeRound(streams, e.context(), segments[0].slot, tree, &gs[0], &mr);
        } else try plan.round(streams, e.context(), segments, &gs, &mr);
        if (ids.len != r.rows) return error.InvalidRound;
        try e.work.layout.checkRound(r, logits);
        const planes = &e.work.layout.planes;
        const buf = e.work.storage.device;
        try buf.upload(planes.ids.off, bytes(ids));
        try buf.upload(planes.gseg.off, bytes(gs[0..r.nseg]));
        try buf.upload(planes.mrows.off, bytes(mr[0..r.rows]));
        errdefer e.stream.synchronize() catch {};
        try e.pass().target(r, logits);
        try e.stream.synchronize();
    }

    pub fn readLogits(e: *const Engine, out: []f32) !void {
        if (out.len % c.vocab != 0 or out.len / c.vocab > e.rows()) return error.InvalidRound;
        try e.work.storage.device.download(e.work.layout.planes.logits.off, bytes(out));
    }

    pub fn readDraft(e: *const Engine, out: []f32) ![]const f32 {
        const n: usize = if (e.draft_ids != null) c.draft_vocab else c.vocab;
        if (out.len < n) return error.InvalidRound;
        try e.work.storage.device.download(e.work.layout.planes.logits.off, bytes(out[0..n]));
        return out[0..n];
    }

    pub fn readHidden(e: *const Engine, first: usize, out: []u8) !void {
        const width = forward.hidden_bytes;
        if (first >= e.work.layout.rows or out.len % width != 0 or out.len / width > e.work.layout.rows - first)
            return error.InvalidRound;
        try e.work.storage.device.download(e.work.layout.planes.h_final.off + first * width, out);
    }

    pub fn uploadHidden(e: *Engine, data: []const u8) !u64 {
        const m = e.work.layout.mtp orelse return error.MissingNemochonkMtp;
        if (data.len == 0 or data.len > m.h_in.len or data.len % forward.hidden_bytes != 0) return error.InvalidRound;
        try e.work.storage.device.upload(m.h_in.off, data);
        return e.work.mtpRef(.h_in);
    }

    /// Committed pairs and lookahead use the same path. Only the caller advances the committed MTP cursor.
    pub fn predict(e: *Engine, slot: u32, start: u32, ids: []const u32, h_in: u64, score: bool) !void {
        if (slot >= e.cache.layout.streams or start >= e.context() or ids.len == 0 or ids.len > e.context() - start)
            return error.ContextFull;
        if (ids.len > e.work.layout.rows) return error.InvalidRound;
        var mr: [plan.prompt_rows]abi.DsaRow = undefined;
        for (mr[0..ids.len], 0..) |*row, i| row.* = .{ .slot = slot, .pos = start + @as(u32, @intCast(i)) };
        try e.mtpPass(ids, mr[0..ids.len], h_in, score, 0);
    }

    /// The uncommitted draft KV tail is an append-only tree. Siblings never read each other.
    pub fn branch(e: *Engine, row: abi.DsaRow, id: u32, h_in: u64, output_row: u32) !void {
        if (row.slot >= e.cache.layout.streams or row.pos >= e.context() or row.pos < row.base_pos)
            return error.ContextFull;
        const i = row.pos - row.base_pos;
        if (i >= abi.log_rows or row.anc_mask >> @intCast(i) != 1) return error.InvalidTree;
        try e.mtpPass(&.{id}, &.{row}, h_in, true, output_row);
    }

    fn mtpPass(e: *Engine, ids: []const u32, mr: []const abi.DsaRow, h_in: u64, score: bool, output_row: u32) !void {
        const mtp = e.work.layout.mtp orelse return error.MissingNemochonkMtp;
        try tokens(ids);
        const r: plan.Round = .{
            .rows = @intCast(ids.len),
            .active_keys = mr[mr.len - 1].pos + 1,
            .nseg = 1,
            .chunk = null,
        };
        try e.work.layout.checkRound(r, @intFromBool(score));
        try e.work.storage.device.upload(mtp.sync_ids.off, bytes(ids));
        try e.work.storage.device.upload(mtp.mrows.off, bytes(mr));
        errdefer e.stream.synchronize() catch {};
        try e.pass().mtp(r, h_in, score, output_row);
        try e.stream.synchronize();
    }

    pub fn compact(e: *Engine, slot: u32, st: host.state.StreamState) !void {
        const desc = try plan.compact(&e.cache.layout, slot, st);
        errdefer e.stream.synchronize() catch {};
        for (0..c.dsa_count) |i| {
            const layer = try e.cache.layout.dsaState(i, e.cache.base);
            try e.ops.compact(e.stream, layer, desc);
        }
        try e.stream.synchronize();
    }

    /// A zero-row commit materializes accepted GDP logs without consuming a token or touching DSA.
    pub fn materialize(e: *Engine, slot: u32) !void {
        const state = &e.cache.streams[slot];
        if (state.kept == 0) return;
        try state.checkReplay(e.context());
        const seg: abi.GdpSeg = .{ .first = 0, .slot = slot, .rows = 0, .kept = state.kept, .keep_path = state.keep_path, .flags = abi.seg_commit };
        try e.work.storage.device.upload(e.work.layout.planes.gseg.off, std.mem.asBytes(&seg));
        errdefer e.stream.synchronize() catch {};
        const sc = &e.work;
        for (&e.weights.model.blocks) |*b| {
            if (b.mixer != .gdp) continue;
            const layer = try e.cache.layout.gdpState(b.spec.gdp_idx, e.cache.base, 0);
            try e.ops.run(.tf_nc_gdp_dec, e.stream, abi.Grid.gdpDecode(1), .{
                try sc.ref(.qkvg), try sc.ref(.gdp_y), try sc.ref(.gseg), layer, b.mixer.gdp.weights, .{},
            });
        }
        try e.stream.synchronize();
        try state.commit(0, e.context());
    }

    pub fn calibrate(e: *Engine) !void {
        const buf = try e.gpa.alloc(f32, c.vocab * @as(usize, e.rows()));
        defer e.gpa.free(buf);
        var timer: Timer = .{ .e = e, .logits = buf };
        const limit = if (e.depth == @import("mtp.zig").max_depth) abi.log_rows else e.depth + 1;
        const width = @min(limit, e.context(), e.rows());
        const capacity = if (e.context() < serve.costs.window) width else e.rows();
        timer.prices = try windowPrices(&timer, width);
        try serve.costs.forwards(&timer, width, e.cache.layout.streams, capacity, &e.costs);
        e.costs.step_ms = timer.prices[0];
        for (0..e.cache.layout.streams) |i| try e.cache.reset(@intCast(i));
    }
};

fn priceMs(samples: []u64) f64 {
    // A single host stall can exceed the cost of the entire next window. Price the middle observed pass.
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return @as(f64, @floatFromInt(samples[samples.len / 2])) / 1e6;
}

test "tree pricing ignores isolated slow calibration passes instead of pruning a whole width" {
    var five = [_]u64{ 141_990_000, 256_050_000, 63_150_000, 63_330_000, 63_150_000 };
    try std.testing.expectEqual(@as(f64, 63.33), priceMs(&five));
    var three = [_]u64{ 85_000_000, 355_000_000, 83_000_000 };
    try std.testing.expectEqual(@as(f64, 85.0), priceMs(&three));
}

test "a burst spanning consecutive launches cannot turn a three-row verify into the slowest width" {
    const Probe = struct {
        passes: usize = 0,

        fn elapsed(p: *@This(), widths: []const usize) !u64 {
            if (widths.len == 0) return 1_900_000;
            p.passes += 1;
            // Width three used to occupy passes 17 to 24, including all five of its samples.
            if (p.passes >= 19 and p.passes <= 24) return 176_516_269;
            return (40 + 5 * widths[0]) * 1_000_000;
        }
    };
    var p: Probe = .{};
    const prices = try windowPrices(&p, abi.log_rows);
    try std.testing.expectEqual(@as(f64, 1.9), prices[0]);
    for (prices[1..], 1..) |ms, n| try std.testing.expectEqual(@as(f64, @floatFromInt(40 + 5 * n)), ms);
}

const Prices = [abi.log_rows + 1]f64;

/// Space samples of each width a sweep apart so a burst of slow launches cannot skew a whole window's median.
fn windowPrices(t: anytype, width: usize) !Prices {
    const warm = serve.costs.warm;
    var samples: [abi.log_rows + 1][serve.costs.reps]u64 = undefined;
    for (0..warm + serve.costs.reps) |i| {
        for (1..width + 1) |n| {
            if (i + serve.costs.runs(n).warm < warm) continue;
            const ns = try t.elapsed(&.{n});
            if (i >= warm) samples[n][i - warm] = ns;
        }
        // Entry zero prices a draft step after the target forward has written its hidden rows.
        const step = try t.elapsed(&.{});
        if (i >= warm) samples[0][i - warm] = step;
    }
    var prices: Prices = @splat(0);
    for (0..width + 1) |n| prices[n] = priceMs(&samples[n]);
    return prices;
}

/// Calibrate with the actual full-vocabulary verify batches and draft transfer width.
const Timer = struct {
    e: *Engine,
    logits: []f32,
    prices: Prices = @splat(0),

    /// Reuse a lone window's price for an identical shared shape. Time the remaining shapes separately.
    pub fn time(t: *Timer, widths: []const usize) !f64 {
        if (widths.len == 1 and t.prices[widths[0]] > 0) return t.prices[widths[0]];
        var total: usize = 0;
        for (widths) |n| total += n;
        const laps = serve.costs.runs(total);
        const reps = @max(3, laps.reps);
        var samples: [@max(3, serve.costs.reps)]u64 = undefined;
        for (0..laps.warm + reps) |i| {
            const ns = try t.elapsed(widths);
            if (i >= laps.warm) samples[i - laps.warm] = ns;
        }
        return priceMs(samples[0..reps]);
    }

    /// Include the transfer used at inference in both the target and draft prices.
    fn elapsed(t: *Timer, widths: []const usize) !u64 {
        var segments: [c.max_streams]plan.Segment = undefined;
        // Repeating a token in every row underprices expert reads for distinct speculative branches.
        var ids: [abi.log_rows]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(1 + i * 3079);
        var total: usize = 0;
        for (widths, 0..) |n, slot| {
            segments[slot] = .{ .slot = @intCast(slot), .rows = @intCast(n), .commit = false };
            total += n;
        }
        const start = serve.backend.nowNs();
        if (widths.len == 0) {
            try t.e.predict(0, 0, &.{1}, try t.e.work.ref(.h_final), true);
            _ = try t.e.readDraft(t.logits);
        } else {
            try t.e.target(segments[0..widths.len], ids[0..total], null, @intCast(total));
            try t.e.readLogits(t.logits[0 .. total * c.vocab]);
        }
        return serve.backend.nowNs() - start;
    }
};

test "one staged slot fits before an automatic snapshot, but explicit slots and cache bytes stay binding" {
    const t = std.testing;
    const p: host.weights.Plan = .{
        .cfg = try c.testConfig(),
        .shards = undefined,
        .use_mtp = true,
        .transfers = .{
            .jobs = &.{},
            .sizes = &.{},
            .payload = 59781435838,
            .table_bytes = 475136,
            .mapped_bytes = 63290582542,
            .staged_bytes = 59781510400,
        },
    };
    const policy: hip.Policy = .{ .prefill_step = 4096 };
    const one = try size(&p, policy, .{ .window = 8192, .streams = 1 }, 128 * GiB);
    try t.expectEqual(plan.prompt_rows, one.chunk);
    try t.expectEqual(GiB, one.cache_bytes);
    const room = one.memory.serving + (32 << 20);
    var o: serve.Options = .{ .window = 8192, .streams = 2 };
    const reduced = try size(&p, policy, o, room);
    try t.expectEqual(1, reduced.memory.cache.streams);
    try t.expectEqual(0, reduced.cache_bytes);
    try t.expectEqual(one.memory.serving, reduced.memory.serving);
    const partial = try size(&p, policy, o, room + (32 << 20));
    try t.expect(partial.cache_bytes >= try host.disk.bytes(1, true));
    try t.expect(partial.cache_bytes < GiB);
    o.fixed = true;
    try t.expectError(error.InsufficientUma, size(&p, policy, o, room));
    o.streams = 1;
    o.cache_gib = 1;
    try t.expectError(error.InsufficientUma, size(&p, policy, o, room));
    o.cache_gib = 0;
    try t.expectEqual(0, (try size(&p, policy, o, room)).cache_bytes);
    try t.expectError(error.InvalidPromptCache, cacheAsked(std.math.nan(f64), 1));
    try t.expectError(error.InvalidPromptCache, cacheAsked(std.math.inf(f64), 1));
}
