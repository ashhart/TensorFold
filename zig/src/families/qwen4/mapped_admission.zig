//! Metal capacity fitting prefers room for a lexical working set and preserves explicit settings.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const draw = @import("metal_draw.zig");

pub const Physical = struct { ram: u64, allocated: u64 = 0, margin: u64 = 2 << 30 };
pub const Request = struct {
    physical: Physical,
    room: u64,
    cache: u64,
    parallel_fixed: bool = false,
    context_fixed: bool = false,
    cache_fixed: bool = false,
};
pub const Weights = struct {
    fixed: u64,
    tfp6: bool = false,
    pub fn atRows(w: Weights, rows: usize) !u64 {
        return std.math.add(u64, w.fixed, if (w.tfp6) @import("metal_tfq6.zig").scratchBytes(rows) else 0);
    }
};
pub const Values = struct { streams: usize, capacity: usize, cache: u64 };
pub const Selection = struct {
    options: admission.Options,
    plan: admission.Plan,
    cache: u64,
    reserve: u64 = 0,
    mapped: u64 = 0,
    room: u64,
    original_room: u64,
    before: ?Values = null,
    reduced: bool = false,
    reserve_unmet: bool = false,
    pub fn values(s: Selection) Values {
        return .{ .streams = s.options.streams, .capacity = s.options.capacity, .cache = s.cache };
    }
    pub fn describe(s: Selection, buffer: []u8) ![]const u8 {
        const before = s.before orelse s.values();
        const gib = struct {
            fn of(n: u64) f64 {
                return @as(f64, @floatFromInt(n)) / 0x1p30;
            }
        }.of;
        if (s.reserve_unmet) return std.fmt.bufPrint(buffer, "Qwen4 mapped tables cannot stay in RAM at this size: need {d:.2} GiB for {d:.2} GiB mapped; keeping parallel {d}, context {d}, prompt cache {d:.2} GiB; prefill may read from disk; lower --parallel, --context or --prompt-cache-gib, or use a smaller pack", .{
            gib(s.reserve), gib(s.mapped), s.options.streams, s.options.capacity, gib(s.cache),
        });
        return std.fmt.bufPrint(buffer, "Qwen4 mapped tables: reserve {d:.2} GiB of {d:.2} GiB; Metal budget {d:.2}->{d:.2} GiB, parallel {d}->{d}, context {d}->{d}, prompt cache {d:.2}->{d:.2} GiB", .{
            gib(s.reserve),  gib(s.mapped),      gib(s.original_room), gib(s.room),  before.streams, s.options.streams,
            before.capacity, s.options.capacity, gib(before.cache),    gib(s.cache),
        });
    }
};

pub fn reserve(mapped: u64) u64 {
    // Reserve 2/3 for hashed lookups; the floor matches retention's 8 GiB ceiling, capped at actual bytes.
    return @min(mapped, @max(@as(u64, 8) << 30, mapped - mapped / 3));
}

pub fn room(r: Request, mapped: u64) u64 {
    if (mapped == 0 or r.physical.ram == 0) return r.room;
    return @min(r.room, r.physical.ram -| r.physical.allocated -| r.physical.margin -| reserve(mapped));
}

fn attempt(c: *const cfg.Config, backend: admission.Backend, weights: Weights, base: admission.Options, streams: usize, capacity: usize, cache: u64, limit: u64, p: *cfg.Problem) !?Selection {
    var o = base;
    o.streams = streams;
    o.capacity = capacity;
    o.mapped = null;
    const draw_bytes = try draw.requestedBytes(c.vocab, try admission.verifyRows(o), streams);
    if (cache > limit or draw_bytes > limit - cache) return null;
    o.budget = limit - cache - draw_bytes;
    const plan = admission.Plan.make(c, backend, try weights.atRows(try admission.maxBatchRows(o)), o, p) catch |err| {
        if (err == error.Qwen4PathDoesNotFit) return null;
        return err;
    };
    return .{ .options = o, .plan = plan, .cache = cache, .room = limit, .original_room = limit };
}

pub fn legacy(c: *const cfg.Config, weights: Weights, o: admission.Options, r: Request, p: *cfg.Problem) !Selection {
    var streams = o.streams;
    while (streams > 0) : (streams -= 1) {
        if (try attempt(c, .metal, weights, o, streams, o.capacity, r.cache, r.room, p)) |s| return s;
        if (r.parallel_fixed) break;
    }
    return error.Qwen4PathDoesNotFit;
}

fn fitCapacity(c: *const cfg.Config, weights: Weights, o: admission.Options, streams: usize, cache: u64, limit: u64, p: *cfg.Problem) !?Selection {
    const least = @min(o.window, o.capacity);
    var best = (try attempt(c, .metal, weights, o, streams, least, cache, limit, p)) orelse return null;
    var low = least;
    var high = o.capacity;
    while (low < high) {
        const mid = low + (high - low) / 2 + 1;
        if (try attempt(c, .metal, weights, o, streams, mid, cache, limit, p)) |s| {
            best = s;
            low = mid;
        } else high = mid - 1;
    }
    return best;
}

pub fn select(c: *const cfg.Config, backend: admission.Backend, weights: Weights, o: admission.Options, r: Request, mapped: u64, p: *cfg.Problem) !Selection {
    if (backend != .metal) return .{
        .options = o,
        .plan = try admission.Plan.make(c, backend, try weights.atRows(try admission.maxBatchRows(o)), o, p),
        .cache = r.cache,
        .room = r.room,
        .original_room = r.room,
    };
    const limit = room(r, mapped);
    if (limit == r.room) return legacy(c, weights, o, r, p);
    const before: ?Selection = legacy(c, weights, o, r, p) catch |err| blk: {
        if (err != error.Qwen4PathDoesNotFit) return err;
        break :blk null;
    };
    var chosen: ?Selection = null;
    var streams = o.streams;
    while (streams > 0) : (streams -= 1) {
        chosen = try attempt(c, .metal, weights, o, streams, o.capacity, r.cache, limit, p);
        if (chosen != null or r.parallel_fixed) break;
    }
    const least_streams = if (r.parallel_fixed) o.streams else 1;
    if (chosen == null and !r.cache_fixed) {
        if (try attempt(c, .metal, weights, o, least_streams, o.capacity, 0, limit, p)) |zero| {
            var s = zero;
            const draw_bytes = try draw.requestedBytes(c.vocab, try admission.verifyRows(s.options), least_streams);
            s.cache = @min(r.cache, limit - s.plan.device - draw_bytes);
            s.options.budget -= s.cache;
            chosen = s;
        }
    }
    if (chosen == null and !r.context_fixed)
        chosen = try fitCapacity(c, weights, o, least_streams, if (r.cache_fixed) r.cache else 0, limit, p);
    if (chosen == null) {
        // The mapped allowance is advisory: preserve every plan the GPU-only path can already serve.
        var s = before orelse return error.Qwen4PathDoesNotFit;
        s.reserve = reserve(mapped);
        s.mapped = mapped;
        s.reserve_unmet = true;
        return s;
    }
    var s = chosen.?;
    s.reserve = reserve(mapped);
    s.mapped = mapped;
    s.original_room = r.room;
    s.before = if (before) |b| b.values() else .{ .streams = o.streams, .capacity = o.capacity, .cache = r.cache };
    s.reduced = if (before) |b| !std.meta.eql(b.values(), s.values()) else true;
    return s;
}
