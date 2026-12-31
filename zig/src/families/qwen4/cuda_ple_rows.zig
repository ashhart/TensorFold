//! PLE row selection and lookup share one ID window and write the CUDA copy source without intermediate rows.
const std = @import("std");
const rows = @import("ple_rows.zig");
const bound = @import("ple_bound.zig");
const utq_manifest = @import("utq_manifest_serve.zig");
const mapped = @import("core").safetensors.mapped_rows;
const default_limit = utq_manifest.ple_staging_default_limit;
pub const stagingLimit = utq_manifest.pleStagingLimit;
pub const stagingBytes = utq_manifest.pleStagingBytes;

/// The cap is per CUDA GPU owner, across every PLE stage and every stream in its batch.
pub fn Staging(comptime C: type) type {
    const Stage = C.copy_source.Stage;
    return struct {
        const Self = @This();
        comptime {
            std.debug.assert(Stage.minimum_capacity == 4096);
        }
        pub const Plan = struct { rows: usize, slots: usize };
        limit: usize = default_limit,
        slots: [2]Stage = .{ .{}, .{} },
        next: usize = 0,
        peak_bytes: usize = 0,

        fn slotBytes(slot: *const Stage) usize {
            if (comptime @hasField(Stage, "buf")) {
                if (slot.buf) |b| return b.bytes.len;
            }
            return 0;
        }

        /// Records the actual pinned allocations owned by the two copy-source stages.
        pub fn observe(s: *Self) void {
            var live: usize = 0;
            for (&s.slots) |*slot| live = std.math.add(usize, live, slotBytes(slot)) catch std.math.maxInt(usize);
            s.peak_bytes = @max(s.peak_bytes, live);
        }

        pub fn highWater(s: *const Self) usize {
            return s.peak_bytes;
        }

        pub fn plan(s: *const Self, bytes_per_token: usize) !Plan {
            if (bytes_per_token == 0) return error.InvalidNgramGeometry;
            const minimum = @max(bytes_per_token, Stage.minimum_capacity);
            if (s.limit < minimum) return error.Qwen4PleStagingTooSmall;
            const count: usize = if (s.limit / s.slots.len >= minimum) s.slots.len else 1;
            return .{ .rows = s.limit / count / bytes_per_token, .slots = count };
        }

        pub fn deinit(s: *Self) void {
            for (&s.slots) |*slot| slot.deinit();
            s.next = 0;
        }
    };
}

pub fn stage(comptime C: type, g: anytype, a: std.mem.Allocator, weights: anytype, w: anytype, tokens: []const u32, embedding: anytype, offset: usize, problem: anytype) !void {
    const c = g.c;
    const stride = try std.math.mul(usize, c.ple_dim, @sizeOf(u16));
    const bytes = try std.math.mul(usize, tokens.len, stride);
    const to = try std.math.add(usize, embedding.offset, try std.math.mul(usize, offset, stride));
    if (to > embedding.buffer.len or bytes > embedding.buffer.len - to) return error.Qwen4StateRange;
    if (tokens.len == 0) return;
    const staging = &g.ple_staging;
    const plan = try staging.plan(stride);
    if (comptime @hasField(@TypeOf(g.*), "decode_graph")) {
        if (g.decode_graph) |*dg| if (dg.active and tokens.len <= @import("cuda_decode_graph.zig").max_rows and offset == 0) {
            return g.backend.copy(embedding.buffer, to, dg.d_ple, 0, bytes);
        };
    }
    const heads = (c.ngram - 1) * c.ngram_heads;
    const width = c.ple_dim / heads;
    const early: ?[]const u16 = if (comptime @hasField(@TypeOf(g.*), "prompt_rows")) if (g.prompt_rows) |work| work.take(w.table, tokens, offset) else null else null;
    const n = if (early != null) 0 else try std.math.mul(usize, tokens.len, heads);
    var local: [256]usize = undefined;
    const ids = if (n <= local.len) local[0..n] else try a.alloc(usize, n);
    defer if (n > local.len) a.free(ids);
    if (early == null) try g.ple_history.ids(w.policy, offset, tokens, ids);
    try g.backend.enter();
    if (embedding.buffer.d != g.backend.driver) return error.Qwen4DeviceContext;
    try C.copy_source.admit(g.backend.driver);
    // One clip per PLE prefill window: chunk boundaries must not renew Bound.cap.
    var window_clip: ?bound.Clip = null;
    if (g.ple_bound) |b| if (g.ple_readahead) {
        window_clip = b.advise(.{});
    };
    const advice: ?mapped.Advise = if (g.ple_readahead) .{} else null;
    var first: usize = 0;
    while (first < tokens.len) {
        const count = @min(plan.rows, tokens.len - first);
        const upload = &staging.slots[staging.next];
        // take waits before returning writable memory. A failed wait leaves the slot and cursor intact.
        const host = upload.take(g.backend.driver, count * stride) catch |err| retry: {
            if (err != error.CopySourceLimit or C.copy_source.spareCount() == 0) return err;
            C.copy_source.dropSpares(g.backend.driver, C.copy_source.current());
            break :retry try upload.take(g.backend.driver, count * stride);
        };
        staging.observe();
        errdefer upload.deinit();
        const dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(host)));
        if (early) |staged| {
            @memcpy(dst, staged[first * c.ple_dim ..][0..dst.len]);
        } else {
            const selection = ids[first * heads ..][0 .. count * heads];
            try fillChunk(a, weights, w.table, selection, count, heads, width, dst, problem, g.ple_bound, advice, if (window_clip) |*clip| clip else null);
        }
        try upload.copyTo(embedding.buffer, to + first * stride, g.backend.stream);
        staging.next = (staging.next + 1) % plan.slots;
        first += count;
    }
}

pub fn fill(a: std.mem.Allocator, weights: anytype, table: []const u8, ids: []const usize, count: usize, heads: usize, width: usize, dst: []u16, problem: anytype, held: ?*bound.Bound, advise: ?mapped.Advise) !void {
    return fillChunk(a, weights, table, ids, count, heads, width, dst, problem, held, advise, null);
}

/// Fills one staging chunk, optionally sharing a single advice clip with the other chunks in its window.
pub fn fillChunk(a: std.mem.Allocator, weights: anytype, table: []const u8, ids: []const usize, count: usize, heads: usize, width: usize, dst: []u16, problem: anytype, held: ?*bound.Bound, advise: ?mapped.Advise, window_clip: ?*bound.Clip) !void {
    if (held) |b| {
        var bounded: bound.Bounded(@TypeOf(weights.*)) = .{ .inner = weights, .bound = b };
        if (advise) |to| {
            if (window_clip) |clip| {
                rows.adviseIds(a, &bounded, table, ids, width, problem, clip.advice()) catch {};
            } else {
                var clip = b.advise(to);
                rows.adviseIds(a, &bounded, table, ids, width, problem, clip.advice()) catch {};
            }
        }
        for (ids, 0..) |id, i| try bounded.lookup(table, id, dst[i * width ..][0..width], problem);
    } else {
        if (advise) |hint| rows.adviseIds(a, weights, table, ids, width, problem, hint) catch {};
        try weights.lookupPleBatch(table, ids, count, heads, width, dst, problem);
    }
}

/// Maximum contiguous BF16 PLE rows fitting one slot of `limit` bytes (matches `Staging.plan`).
pub fn maxRowsForLimit(limit: usize, ple_dim: usize) usize {
    const stride = std.math.mul(usize, ple_dim, @sizeOf(u16)) catch return 0;
    if (stride == 0) return 0;
    const minimum = @max(stride, 4096);
    if (limit < minimum) return 0;
    const slots: usize = if (limit / 2 >= minimum) 2 else 1;
    return limit / slots / stride;
}

/// Stage `count` PLE rows into `dst_buf` via `g.ple_staging` without allocating outside the byte cap.
pub fn stageRowsTo(
    comptime C: type,
    g: anytype,
    a: std.mem.Allocator,
    weights: anytype,
    table: []const u8,
    ids: []const usize,
    count: usize,
    heads: usize,
    width: usize,
    dst_buf: C.DeviceBuffer,
    stream: C.Stream,
    problem: anytype,
    advise: ?@import("core").safetensors.mapped_rows.Advise,
) !void {
    if (count == 0) return;
    if (dst_buf.d != stream.d) return error.Qwen4DeviceContext;
    const stride = try std.math.mul(usize, g.c.ple_dim, @sizeOf(u16));
    const bytes = try std.math.mul(usize, count, stride);
    const staging = &g.ple_staging;
    const p = try staging.plan(stride);
    if (count > p.rows) return error.Qwen4PleStagingTooSmall;
    try C.copy_source.admit(stream.d);
    const upload = &staging.slots[staging.next];
    const host = upload.take(stream.d, bytes) catch |err| retry: {
        if (err != error.CopySourceLimit or C.copy_source.spareCount() == 0) return err;
        C.copy_source.dropSpares(stream.d, C.copy_source.current());
        break :retry try upload.take(stream.d, bytes);
    };
    staging.observe();
    errdefer upload.deinit();
    const dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(host)));
    try fill(a, weights, table, ids, count, heads, width, dst, problem, g.ple_bound, advise);
    try upload.copyTo(dst_buf, 0, stream);
    staging.next = (staging.next + 1) % p.slots;
}
