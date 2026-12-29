//! DFlash-2 on Muse Glimmer's HIP engine: per-slot tap rings, their features, and the embedding and head it shares.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const c = @import("muse_glimmer_config");
const eng = @import("engine.zig");
const snap = @import("snap.zig");
const calibrate = @import("draft_calibrate.zig");

const quant = core.quant;
const dcfg = serve.draft_config;

pub const measure = calibrate.measure;

/// A tap ring's rows: the drafter's window and the rows of one forward past it (a prompt chunk keeps its last ones).
pub fn ringRows(chunk: usize) usize {
    return dcfg.tap_window + chunk;
}

/// One ring row: every tapped layer's residual, bf16.
pub fn rowBytes(taps: usize) usize {
    return taps * c.hidden * 2;
}

/// Device bytes a stream's tap ring takes.
pub fn streamBytes(taps: usize, chunk: usize) usize {
    return ringRows(chunk) * rowBytes(taps);
}

/// The drafter's geometry against this target.
pub fn spec() dcfg.Target {
    return .{ .hidden = c.hidden, .layers = c.layers, .vocab = c.vocab };
}

/// Device bytes the drafter in `dir` takes before any stream: its checkpoint, the widened embedding table, scratch.
pub fn spareBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !usize {
    const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
    defer gpa.free(path);
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    const file: usize = @intCast(stat.size);
    const tables = c.vocab * (c.hidden / quant.nvfp4.group) * 2;
    return file + file / 8 + tables + (512 << 20);
}

/// Acceptance by depth before a stream has its own: the assistant's chains accept about 0.78 a step at every depth.
pub const prior: [15]f64 = @splat(0.78);

pub const Taps = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    spec: dcfg.Taps,
    rings: []hip.DeviceBuffer,
    plan_desc: u64 = 0,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    embed: hip.quant.Projection,
    head: hip.quant.Projection,

    /// Rings for `e`'s slots at `layers`; the engine's embedding codes (scales widened on GPU) and W4A16 head records.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *eng.Engine, dir: []const u8, layers: []const u32) !*Taps {
        _ = io;
        _ = dir;
        if (layers.len == 0 or layers.len > dcfg.max_layers) return error.BadTaps;
        const t = try gpa.create(Taps);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .e = e, .spec = .{ .n = layers.len, .rows = ringRows(eng.round_rows) }, .rings = &.{}, .embed = undefined, .head = undefined };
        var made: usize = 0;
        errdefer {
            e.stream.synchronize() catch {};
            for (t.rings[0..made]) |*r| r.free();
            if (t.rings.len > 0) gpa.free(t.rings);
            t.freeBuffers();
        }
        for (layers, 0..) |l, i| {
            if (l >= c.layers) return error.BadTaps;
            t.spec.layers[i] = l;
        }
        // Reserve both buffer slots up front so `t.buffers` is the sole owner of `scale_buf` and `pb`.
        try t.buffers.ensureTotalCapacity(gpa, 2);
        // Widen the engine's E4M3 embedding group scales to BF16 directly on GPU (exact, zero checkpoint reopen).
        const n_scales = c.vocab * (c.hidden / quant.nvfp4.group);
        const scale_buf = try hip.DeviceBuffer.alloc(&e.driver, n_scales * 2);
        t.buffers.appendAssumeCapacity(scale_buf);
        try e.ops.e4m3ToBf16(e.stream, e.w.embed.scales, scale_buf.base(), n_scales);
        t.embed = .{ .n = c.vocab, .k = c.hidden, .nvfp4 = .{ .codes = e.w.embed.codes, .scale = scale_buf.base(), .tables = .bf16, .global = e.w.embed.global } };
        // The head is the engine's own lossless W4A16 WMMA records, read in place.
        const h = e.w.head;
        t.head = .{ .n = @intCast(h.n), .k = @intCast(h.k), .nvfp4 = .{ .codes = 0, .scale = 0, .tables = .bf16, .global = h.global, .records = h.pack } };
        t.rings = try gpa.alloc(hip.DeviceBuffer, e.streams());
        for (t.rings) |*r| {
            r.* = try hip.DeviceBuffer.alloc(&e.driver, t.spec.ringBytes(c.hidden));
            made += 1;
        }
        const n = t.rings.len;
        const pb = try hip.DeviceBuffer.alloc(&e.driver, n * 2 * @sizeOf(u64));
        t.buffers.appendAssumeCapacity(pb);
        const host = try gpa.alloc(u64, n * 2);
        defer gpa.free(host);
        for (0..n) |i| {
            host[i] = pb.base() + (n + i) * @sizeOf(u64);
            host[n + i] = t.rings[i].base();
        }
        try pb.upload(0, std.mem.sliceAsBytes(host));
        t.plan_desc = pb.base();
        try e.stream.synchronize();
        return t;
    }

    fn freeBuffers(t: *Taps) void {
        for (t.buffers.items) |*b| b.free();
        t.buffers.deinit(t.gpa);
    }

    pub fn deinit(t: *Taps) void {
        if (t.e.taps) |s| if (s.ctx == @as(*anyopaque, @ptrCast(t))) {
            t.e.taps = null;
        };
        t.e.stream.synchronize() catch {};
        for (t.rings) |*r| r.free();
        t.gpa.free(t.rings);
        t.freeBuffers();
        t.gpa.destroy(t);
    }

    /// The engine's hook: every forward then writes its tapped layers' rows into their slots' rings.
    pub fn sink(t: *Taps) eng.TapSink {
        return .{ .ctx = t, .layers = t.spec.layers[0..t.spec.n], .take = take, .takePlan = takePlan };
    }

    /// Slot `slot`'s ring as a kept state reads and writes it.
    pub fn ring(t: *const Taps, slot: usize) snap.TapRing {
        return .{ .base = t.rings[slot].base(), .rows = t.spec.rows, .row = rowBytes(t.spec.n) };
    }

    fn takePlan(ctx: *anyopaque, layer: u32, h: u64, pos: u64, slot: u64, rows: usize, _: hip.Stream) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        const index = t.spec.of(layer) orelse return error.BadTaps;
        const o = t.e.drawOps();
        const skip = rows -| t.spec.rows;
        const x: hip.ops.Tensor = .{ .ptr = h + skip * c.hidden * 2, .kind = .bf16 };
        const p: hip.plan_ops.Plan = .{
            .args = .{ .pos = pos + skip * 4, .slot = slot + skip * 4, .desc = t.plan_desc, .pages = 1 },
            .rows = rows - skip,
            .slots = t.rings.len,
        };
        try hip.plan_ops.tap(o, x, p, c.hidden, index, t.spec.n, t.spec.rows);
    }

    fn take(ctx: *anyopaque, layer: u32, h: u64, segments: []const eng.Segment, _: hip.Stream) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ctx));
        const index = t.spec.of(layer) orelse return error.BadTaps;
        const o = t.e.drawOps();
        var at: usize = 0;
        for (segments) |s| {
            const skip = s.tokens.len -| t.spec.rows;
            const x: hip.ops.Tensor = .{ .ptr = h + (at + skip) * c.hidden * 2, .kind = .bf16 };
            try hip.plan_ops.tapRows(o, x, t.rings[s.slot].base(), s.tokens.len - skip, c.hidden, index, t.spec.n, t.spec.rows, s.p0 + skip);
            at += s.tokens.len;
        }
    }

    /// The handles the drafter shares with the target.
    pub fn target(t: *Taps) serve.draft.Target {
        return .{
            .driver = &t.e.driver,
            .lib = &t.e.launcher,
            .stream = t.e.stream,
            .blas = &t.e.blas,
            .act = .bf16,
            .spec = spec(),
            .embed = t.embed,
            .head = t.head,
            .taps = &t.spec,
            .graphs = t.e.graphs_on,
            .prior = &prior,
            // the assistant's noise block is always 16 rows: a shorter one changes even its first drafts
            .full_block = true,
        };
    }

    /// Rows [start, start + count) of slot `slot`'s ring, `written` the positions it holds (every row a forward wrote).
    pub fn features(t: *const Taps, slot: usize, layers: []const u32, start: u64, count: u32, written: usize) !lanes.backend.Features {
        if (!std.mem.eql(u32, layers, t.spec.layers[0..t.spec.n])) return error.TapsMismatch;
        const end = start + count;
        if (count == 0 or end > written or @max(start, end -| serve.draft_config.tap_window) + t.spec.rows < written) return error.RowsNotHeld;
        return .{
            .buffer = t.rings[slot].base(),
            .offset = start,
            .rows = count,
            .row_bytes = @intCast(rowBytes(t.spec.n)),
            .space = .device,
            .dtype = .bf16,
        };
    }
};

/// The timed costs as the lane core reads them: lone windows guard plain decode, shared rounds price shared drafts.
pub fn applyCosts(m: *lanes.Model, costs: *const serve.costs.Costs) void {
    if (costs.windows > 0) {
        m.window_costs = costs.window[0..costs.windows];
        m.plain_guard = true;
    }
    if (costs.shareds > 0) {
        m.shared_costs = costs.shared[0..costs.shareds];
        m.window_costs_lone = true;
    }
}

test "muse_glimmer hip draft: a ring holds the drafter's window and a chunk; features hold only written rows" {
    try std.testing.expectEqual(@as(usize, 2048 + 1024), ringRows(1024));
    try std.testing.expectEqual(@as(usize, 5 * 6656 * 2), rowBytes(5));
    var t: Taps = undefined;
    t.spec = .{ .n = 2, .rows = ringRows(1024) };
    t.spec.layers[0..2].* = .{ 1, 13 };
    var ring: [1]hip.DeviceBuffer = undefined;
    ring[0] = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1 };
    t.rings = &ring;
    try std.testing.expectError(error.TapsMismatch, t.features(0, &.{1}, 0, 4, 10));
    try std.testing.expectError(error.RowsNotHeld, t.features(0, &.{ 1, 13 }, 8, 4, 10));
    try std.testing.expectError(error.RowsNotHeld, t.features(0, &.{ 1, 13 }, 0, 4, 4000));
    const long = try t.features(0, &.{ 1, 13 }, 0, 4000, 4000);
    try std.testing.expectEqual(@as(u32, 4000), long.rows);
    const f = try t.features(0, &.{ 1, 13 }, 6, 4, 10);
    try std.testing.expectEqual(@as(u64, 6), f.offset);
    try std.testing.expectEqual(@as(u32, 2 * 6656 * 2), f.row_bytes);
}

test "muse_glimmer hip draft: a long prompt's absorb asks only the drafter's reach, which the ring holds" {
    var t: Taps = undefined;
    t.spec = .{ .n = 2, .rows = ringRows(eng.round_rows) };
    t.spec.layers[0..2].* = .{ 1, 13 };
    var ring: [1]hip.DeviceBuffer = undefined;
    ring[0] = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1 };
    t.rings = &ring;
    var cfg: dcfg.Config = undefined;
    cfg.window = dcfg.tap_window;
    const reach = cfg.promptReach();
    for ([_]u64{ 3073, 5744, 10240, 131072 }) |len| {
        const from = (len - 1) - reach;
        const f = try t.features(0, &.{ 1, 13 }, from, reach, len);
        try std.testing.expectEqual(from, f.offset);
        try std.testing.expectEqual(reach, f.rows);
    }
}
