//! Own the selected device, staged checkpoint and one round of working storage. Buffers never outlive their runtime.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const host = @import("host.zig");
const c = host.config;
const abi = host.abi;
const plan = host.plan;
const forward = @import("forward.zig");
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
        const buffers = @as(u64, f.work.logits_rows + n + 1) * c.vocab * @sizeOf(f32) + (4 << 20);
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
    chunk: u32,
    cache_bytes: u64,
    cache_slots: u32,
    identity: ?u64,
    serving_bytes: u64,

    pub fn init(gpa: A, io: std.Io, dev: hip.Device, dir: []const u8, options: serve.Options) !*Engine {
        var checkpoint = try host.weights.Plan.open(gpa, io, dir, false);
        defer checkpoint.deinit();
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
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
        e.identity = if (fit.cache_bytes != 0) host.disk.keyFromDir(gpa, io, dir, 0, false) catch null else null;
        e.matrix = dev.policy.matrix != .off and dev.policy.gemmOn();
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        e.weights = try checkpoint.load(gpa, &e.driver, .staged);
        errdefer e.weights.deinit();
        e.cache = try host.state.State.init(&e.driver, fit.memory.cache, .device);
        errdefer e.cache.deinit();
        e.work = try host.scratch.Scratch.init(&e.driver, fit.memory.work, .device);
        errdefer e.work.deinit();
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

    pub fn readHidden(e: *const Engine, first: usize, out: []u8) !void {
        const width = forward.hidden_bytes;
        if (first >= e.work.layout.rows or out.len % width != 0 or out.len / width > e.work.layout.rows - first)
            return error.InvalidRound;
        try e.work.storage.device.download(e.work.layout.planes.h_final.off + first * width, out);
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
};

test "one staged slot fits before an automatic snapshot, but explicit slots and cache bytes stay binding" {
    const t = std.testing;
    const p: host.weights.Plan = .{
        .cfg = try c.testConfig(),
        .shards = undefined,
        .use_mtp = false,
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
    try t.expect(partial.cache_bytes >= try host.disk.bytes(1, false));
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
