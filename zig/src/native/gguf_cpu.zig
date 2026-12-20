//! Native CPU serving engine for admitted GGUF checkpoints behind TensorFold's LaneHost.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const fwd = @import("gguf_cpu_forward.zig");
const admit = @import("cpu_admit.zig");
const be = lanes.backend;
const Allocator = std.mem.Allocator;

fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    return admit.memory(reset_peak);
}

const CpuBackend = struct {
    gpa: Allocator,
    model: *fwd.Model,
    capacity: usize,
    streams: u32,
    scratch: fwd.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *fwd.KvCache) = .empty,

    fn init(gpa: Allocator, model: *fwd.Model, capacity: usize, streams: u32) !*CpuBackend {
        const b = try gpa.create(CpuBackend);
        errdefer gpa.destroy(b);
        b.* = .{
            .gpa = gpa,
            .model = model,
            .capacity = capacity,
            .streams = streams,
            .scratch = try fwd.Scratch.init(gpa, model.info(), capacity),
        };
        return b;
    }

    fn deinit(b: *CpuBackend) void {
        var it = b.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            b.gpa.destroy(cache.*);
        }
        b.caches.deinit(b.gpa);
        b.scratch.deinit();
        b.gpa.destroy(b);
    }

    fn facts(b: *const CpuBackend) lanes.Model {
        return .{ .exact_width = 1, .hidden_rows = false, .batch_rows = 1, .max_streams = b.streams, .streams_exact = true };
    }

    fn backend(b: *CpuBackend) be.Backend {
        return .{
            .ptr = b,
            .chunk_invariant = true,
            .vtable = &.{
                .prefill = prefillFn,
                .first = firstFn,
                .first_masked = firstMaskedFn,
                .queue = queueFn,
                .read = readFn,
                .verify = verifyFn,
                .keep = keepFn,
                .draft = draftFn,
                .release = releaseFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *CpuBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn cacheOf(b: *CpuBackend, stream: *lanes.Stream) !*fwd.KvCache {
        return b.caches.get(stream) orelse error.UnknownGgufStream;
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const b = cast(ptr);
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > b.capacity or b.caches.contains(stream))
            return error.InvalidGgufPrompt;
        const cap = @min(b.capacity, ids.len + stream.max_new + 1);
        const cache = try b.gpa.create(fwd.KvCache);
        errdefer b.gpa.destroy(cache);
        cache.* = try fwd.KvCache.init(b.gpa, b.model.info(), cap);
        errdefer cache.deinit();
        try b.caches.put(b.gpa, stream, cache);
        errdefer _ = b.caches.remove(stream);
        for (ids, 0..) |tok, i| {
            try fwd.stepToken(b.model, cache, &b.scratch, tok, i + 1 == ids.len);
        }
    }

    fn drawToken(b: *CpuBackend, logits: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const n = @min(logits.len, b.model.info().vocab_size);
        if (n == 0) return error.NoAllowedGgufToken;
        if (sampling == null or sampling.?.temperature <= 0) {
            var best_id: ?u32 = null;
            var best_val: f64 = -std.math.inf(f64);
            for (0..n) |i| {
                const v: f64 = logits[i];
                if (!std.math.isFinite(v)) return error.NonfiniteGgufLogits;
                if (mask.len > 0 and !lanes.grammar.allows(mask, i)) continue;
                if (best_id == null or v > best_val) {
                    best_val = v;
                    best_id = @intCast(i);
                }
            }
            return best_id orelse error.NoAllowedGgufToken;
        }
        const vals = try b.gpa.alloc(f64, n);
        defer b.gpa.free(vals);
        const ids = try b.gpa.alloc(u64, n);
        defer b.gpa.free(ids);
        var any_allowed = false;
        for (0..n) |i| {
            const v: f64 = logits[i];
            if (!std.math.isFinite(v)) return error.NonfiniteGgufLogits;
            const ok = mask.len == 0 or lanes.grammar.allows(mask, i);
            if (ok) any_allowed = true;
            vals[i] = if (ok) v else -std.math.inf(f64);
            ids[i] = i;
        }
        if (!any_allowed) return error.NoAllowedGgufToken;
        return @intCast(try lanes.sampling.choose(b.gpa, vals, ids, position, sampling.?));
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        const b = cast(ptr);
        const cache = try b.cacheOf(stream);
        if (position != cache.len) return error.InvalidGgufPosition;
        return try b.drawToken(cache.logits, stream.sampling, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const b = cast(ptr);
        const cache = try b.cacheOf(stream);
        if (position != cache.len) return error.InvalidGgufPosition;
        return try b.drawToken(cache.logits, stream.sampling, position, mask);
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, feed: be.Feed, position: u64) !u64 {
        const b = cast(ptr);
        const cache = try b.cacheOf(stream);
        if (position != cache.len + 1) return error.InvalidGgufPosition;
        const tok: u32 = switch (feed) {
            .value => |v| v,
            .handle => |h| @intCast(h),
        };
        try fwd.stepToken(b.model, cache, &b.scratch, tok, true);
        return try b.drawToken(cache.logits, stream.sampling, position, &.{});
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        const b = cast(ptr);
        if (handle >= b.model.info().vocab_size) return error.InvalidGgufToken;
        return @intCast(handle);
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const b = cast(ptr);
        if (windows.len != out.len) return error.InvalidGgufWindows;
        const mask_words = (b.model.info().vocab_size + 31) / 32;
        for (windows, out) |w, *res| {
            const cache = try b.cacheOf(w.stream);
            if (w.held != 0 or w.rows() != w.positions.len or w.rows() > res.sampled.len) return error.InvalidGgufWindows;
            for (0..w.rows()) |r| {
                const tok = if (r == 0) w.pending else w.tokens[r - 1];
                try fwd.stepToken(b.model, cache, &b.scratch, tok, true);
                const row_mask: []const u32 = if (w.masks.len > 0) w.masks[r * mask_words ..][0..mask_words] else &.{};
                res.sampled[r] = try b.drawToken(cache.logits, w.stream.sampling, w.positions[r], row_mask);
            }
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const b = cast(ptr);
        for (windows, paths) |w, path| {
            const cache = try b.cacheOf(w.stream);
            const drop = w.rows() -| path.len;
            cache.len -|= drop;
        }
    }

    fn draftFn(_: *anyopaque, _: []const be.DraftRequest) !void {}

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const b = cast(ptr);
        if (b.caches.fetchRemove(stream)) |kv| {
            kv.value.deinit();
            b.gpa.destroy(kv.value);
        }
    }
};

const Host = struct {
    gpa: Allocator,
    model: *fwd.Model,
    cpu: *CpuBackend,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        h.core.deinit();
        h.config.deinit(h.gpa);
        h.cpu.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

/// Opens an admitted dense GQA GGUF file on the host CPU behind TensorFold's LaneHost.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const model = fwd.Model.open(gpa, io, o.dir, a, problem) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => return null,
        else => {
            problem.* = try std.fmt.allocPrint(a, "cannot open GGUF model ({s})", .{@errorName(err)});
            return null;
        },
    };
    errdefer model.deinit();

    const info = model.info();
    const native_ctx: i64 = @intCast(info.context_length);
    const window: i64 = o.context orelse @min(native_ctx, 4096);
    if (window < 1 or window > native_ctx) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} exceeds this GGUF model's {d}-token window", .{ window, native_ctx });
        model.deinit();
        return null;
    }

    const served: u32 = @max(@min(o.lanes, 8), 1);
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.model = model;
    h.cpu = try CpuBackend.init(gpa, model, @intCast(window), @max(served, 2));
    errdefer h.cpu.deinit();
    h.config = try lanes.Config.init(gpa, h.cpu.facts(), 1, 0);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, h.cpu.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .lanes = served,
        .context_window = @intCast(window),
        .prefill_step = 128,
        .decode_share = o.decode_share,
        .reasoning_optional = true,
        .structures = true,
    });
    h.host.memory = .{ .ctx = h, .read = readMemory };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}
