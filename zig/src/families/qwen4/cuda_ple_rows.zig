//! PLE row selection and lookup share one ID window and write the CUDA copy source without intermediate rows.
const std = @import("std");
const rows = @import("ple_rows.zig");
const bound = @import("ple_bound.zig");
const cfg = @import("config.zig");
const env = @import("sys").environment;

const limit_name = "TF_QWEN4_PLE_STAGING_BYTES";
const default_limit = 8 << 20;

pub fn stagingLimit(dim: usize, p: *cfg.Problem) !usize {
    const limit: usize = @intCast(env.read(u64, limit_name, default_limit) catch
        return p.reject(limit_name ++ " expects a whole byte count from 4096 to 67108864"));
    if (dim > limit / @sizeOf(u16)) return p.reject(limit_name ++ " cannot fit one BF16 PLE token row");
    return limit;
}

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
    // A prepared prompt window owns the ID work; keep this stage's counters local to fallback work.
    const n = if (early != null) 0 else try std.math.mul(usize, tokens.len, heads);
    const diagnostics = if (comptime @hasField(@TypeOf(g.*), "ple_diagnostics")) g.ple_diagnostics else false;
    var counts: @import("ple_prefill.zig").IdCounts = .{};
    var consumed: usize = 0;
    var looked_up: usize = 0;
    defer if (diagnostics) std.debug.print("qwen4_ple_stage ids_planned={d} ids_attempted={d} ids_completed={d} ids_lookup_completed={d} ids_consumed={d} ids_discarded={d}\n", .{ n, counts.attempted, counts.completed, looked_up, consumed, counts.completed - consumed });
    var local: [256]usize = undefined;
    const ids = if (n <= local.len) local[0..n] else try a.alloc(usize, n);
    defer if (n > local.len) a.free(ids);
    if (early == null) try g.ple_history.idsCounted(w.policy, offset, tokens, ids, if (diagnostics) &counts else null);
    try g.backend.enter();
    if (embedding.buffer.d != g.backend.driver) return error.Qwen4DeviceContext;
    try C.copy_source.admit(g.backend.driver);
    var staged_hash: ?std.crypto.hash.sha2.Sha256 = if (diagnostics) std.crypto.hash.sha2.Sha256.init(.{}) else null;
    var staged_digest: [32]u8 = undefined;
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
        errdefer upload.deinit();
        const dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(host)));
        if (early) |staged| {
            @memcpy(dst, staged[first * c.ple_dim ..][0..dst.len]);
        } else {
            const selection = ids[first * heads ..][0 .. count * heads];
            try fill(a, weights, w.table, selection, count, heads, width, dst, problem, g.ple_bound, if (g.ple_readahead) .{} else null);
            looked_up += count * heads;
        }
        if (staged_hash) |*hash| hash.update(std.mem.sliceAsBytes(dst));
        try upload.copyTo(embedding.buffer, to + first * stride, g.backend.stream);
        staging.next = (staging.next + 1) % plan.slots;
        first += count;
    }
    if (staged_hash) |*hash| {
        hash.final(&staged_digest);
        try g.backend.drain();
        consumed = n;
        var id_digest: [32]u8 = undefined;
        var token_digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &id_digest, .{});
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(tokens), &token_digest, .{});
        const id_hex = std.fmt.bytesToHex(id_digest, .lower);
        const token_hex = std.fmt.bytesToHex(token_digest, .lower);
        const staged_hex = std.fmt.bytesToHex(staged_digest, .lower);
        const id_source: []const u8 = if (early != null) "prepared_rows" else "history";
        std.debug.print("qwen4_ple_stage_sha256 rows={d} offset={d} bytes={d} tokens_sha256={s} id_source={s} id_sha256={s} sha256={s}\n", .{ tokens.len, offset, bytes, &token_hex, id_source, &id_hex, &staged_hex });
    }
}

pub fn fill(a: std.mem.Allocator, weights: anytype, table: []const u8, ids: []const usize, count: usize, heads: usize, width: usize, dst: []u16, problem: anytype, held: ?*bound.Bound, advise: ?@import("core").safetensors.mapped_rows.Advise) !void {
    if (held) |b| {
        var bounded: bound.Bounded(@TypeOf(weights.*)) = .{ .inner = weights, .bound = b };
        var clip = b.advise(advise orelse .{});
        if (advise != null) rows.adviseIds(a, &bounded, table, ids, width, problem, clip.advice()) catch {};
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
    errdefer upload.deinit();
    const dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(host)));
    try fill(a, weights, table, ids, count, heads, width, dst, problem, g.ple_bound, advise);
    try upload.copyTo(dst_buf, 0, stream);
    staging.next = (staging.next + 1) % p.slots;
}
