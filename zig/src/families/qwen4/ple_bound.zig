//! TF_QWEN4_PLE_HOST_MIB: a byte cap on the mapped PLE table pages that Qwen4's CUDA row reads keep resident.
const std = @import("std");
const builtin = @import("builtin");
const ple_rows = @import("ple_rows.zig");
const mapped = @import("core").safetensors.mapped_rows;

pub const env_name = "TF_QWEN4_PLE_HOST_MIB";

/// The most MiB the setting takes (1 TiB); 0 and unset keep the tables' pages as the kernel leaves them.
pub const max_mib: u64 = 1 << 20;

/// The accounting unit: an aligned run at least as wide as the kernel's fault-around window, so no mapped page escapes.
pub fn granule() usize {
    return @max(std.heap.pageSize(), 64 * 1024);
}

/// The call that gives the pages back: madvise(MADV_DONTNEED) by default, a test's recorder in its place.
pub const Release = struct {
    call: *const fn (ctx: ?*anyopaque, lo: usize, len: usize) error{Qwen4PleHostRelease}!void = dontNeed,
    ctx: ?*anyopaque = null,
};

/// A read-only file mapping's pages leave the process; a later read faults the same stored bytes back in.
pub fn dontNeed(_: ?*anyopaque, lo: usize, len: usize) error{Qwen4PleHostRelease}!void {
    if (comptime builtin.os.tag != .linux) return error.Qwen4PleHostRelease;
    const rc = std.os.linux.madvise(@ptrFromInt(lo), len, std.os.linux.MADV.DONTNEED);
    if (std.os.linux.errno(rc) != .SUCCESS) return error.Qwen4PleHostRelease;
}

/// The cap in bytes, null when unset or 0; malformed text is refused at startup by the environment check.
pub fn capFromEnv() !?usize {
    const mib = try @import("sys").environment.read(u64, env_name, 0);
    return try capOf(mib);
}

pub fn capOf(mib: u64) !?usize {
    if (mib == 0) return null;
    if (mib > max_mib) return error.Qwen4PleHostCap;
    return std.math.cast(usize, mib << 20) orelse error.Qwen4PleHostCap;
}

pub const Stats = struct { resident: usize = 0, peak: usize = 0, released: u64 = 0, releases: u64 = 0, advised: u64 = 0 };

/// One held granule's pages inside the mapped tensor that touched it: a release never leaves that mapping.
pub const Span = struct { lo: usize, hi: usize };

/// The granules row reads have mapped since the last release: never more than `cap` bytes of them at once.
pub const Bound = struct {
    a: std.mem.Allocator,
    cap: usize,
    unit: usize,
    held: std.AutoArrayHashMapUnmanaged(Span, void) = .empty,
    release: Release = .{},
    stats: Stats = .{},

    pub fn init(a: std.mem.Allocator, cap: usize, release: Release) !Bound {
        const unit = granule();
        if (cap < 2 * unit) return error.Qwen4PleHostCap;
        return .{ .a = a, .cap = cap - cap % unit, .unit = unit, .release = release };
    }

    /// The backend's own bound: TF_QWEN4_PLE_HOST_MIB's cap, released by madvise.
    pub fn create(a: std.mem.Allocator, cap: usize) !*Bound {
        const b = try a.create(Bound);
        errdefer a.destroy(b);
        b.* = try init(a, cap, .{});
        return b;
    }

    pub fn destroy(b: *Bound) void {
        const a = b.a;
        b.deinit();
        a.destroy(b);
    }

    pub fn deinit(b: *Bound) void {
        b.held.deinit(b.a);
    }

    /// Accounts `row`'s granules, cut to the pages of `region` (its mapped tensor), before it is read.
    pub fn touch(b: *Bound, row: []const u8, region: []const u8) !void {
        if (row.len == 0) return;
        const at = @intFromPtr(row.ptr);
        const from = @intFromPtr(region.ptr);
        if (at < from or at + row.len > from + region.len) return error.Qwen4PleHostRegion;
        const page = std.heap.pageSize();
        const rlo = std.mem.alignBackward(usize, from, page);
        const rhi = std.mem.alignForward(usize, from + region.len, page);
        const lo = at / b.unit;
        const hi = (at + row.len - 1) / b.unit + 1;
        if ((hi - lo) * b.unit > b.cap) return error.Qwen4PleHostCap;
        var fresh: usize = 0;
        for (lo..hi) |g| fresh += @intFromBool(!b.held.contains(cut(b.unit, g, rlo, rhi)));
        if (fresh == 0) return;
        if ((b.held.count() + fresh) * b.unit > b.cap) try b.drop();
        try b.held.ensureUnusedCapacity(b.a, hi - lo);
        for (lo..hi) |g| b.held.putAssumeCapacity(cut(b.unit, g, rlo, rhi), {});
        b.stats.resident = b.held.count() * b.unit;
        b.stats.peak = @max(b.stats.peak, b.stats.resident);
    }

    fn cut(unit: usize, g: usize, rlo: usize, rhi: usize) Span {
        return .{ .lo = @max(g * unit, rlo), .hi = @min((g + 1) * unit, rhi) };
    }

    /// Gives every held span back in address order, touching spans in one call; a refused call keeps its spans held.
    pub fn drop(b: *Bound) error{Qwen4PleHostRelease}!void {
        b.held.sort(Higher{ .keys = b.held.keys() });
        const keys = b.held.keys();
        var left = keys.len;
        defer {
            b.held.shrinkRetainingCapacity(left);
            b.stats.resident = left * b.unit;
        }
        while (left > 0) {
            const lo = keys[left - 1].lo;
            var hi = keys[left - 1].hi;
            var j = left - 1;
            while (j > 0 and keys[j - 1].lo <= hi) : (j -= 1) hi = @max(hi, keys[j - 1].hi);
            try b.release.call(b.release.ctx, lo, hi - lo);
            b.stats.releases += 1;
            b.stats.released += hi - lo;
            left = j;
        }
    }

    /// Highest address first, so the spans still held after a refused release are a prefix the map can keep.
    const Higher = struct {
        keys: []const Span,
        pub fn lessThan(c: Higher, x: usize, y: usize) bool {
            return c.keys[x].lo > c.keys[y].lo;
        }
    };

    /// Read-ahead under the cap: advice reaches only the first `cap` bytes of a window's pages, the rest go unadvised.
    pub fn advise(b: *Bound, to: mapped.Advise) Clip {
        return .{ .bound = b, .to = to, .left = b.cap };
    }
};

pub const Clip = struct {
    bound: *Bound,
    to: mapped.Advise,
    left: usize,

    fn call(ctx: ?*anyopaque, lo: usize, len: usize) void {
        const c: *Clip = @ptrCast(@alignCast(ctx.?));
        const n = @min(len, c.left);
        if (n == 0) return;
        c.left -= n;
        c.bound.stats.advised += n;
        c.to.call(c.to.ctx, lo, n);
    }

    pub fn advice(c: *Clip) mapped.Advise {
        return .{ .call = call, .ctx = c };
    }
};

/// `weights` with every row's mapped bytes accounted in `bound` before the read; the read itself is the inner one.
pub fn Bounded(comptime W: type) type {
    return struct {
        inner: *W,
        bound: *Bound,

        pub fn rowBytes(s: *@This(), table: []const u8, id: usize, len: usize, problem: anytype) !?[]const u8 {
            return s.inner.rowBytes(table, id, len, problem);
        }

        pub fn lookup(s: *@This(), table: []const u8, id: usize, out: []u16, problem: anytype) !void {
            const row = (try s.inner.rowBytes(table, id, out.len, problem)) orelse return refuse(problem, unmapped_why, error.Qwen4PleHostFormat);
            const region = (try s.inner.rowRegion(table, id, out.len, problem)) orelse return refuse(problem, unmapped_why, error.Qwen4PleHostFormat);
            s.bound.touch(row, region) catch |err| return if (err == error.Qwen4PleHostRelease) refuse(problem, release_why, err) else err;
            return s.inner.lookup(table, id, out, problem);
        }
    };
}

/// A table with no mapped row range (EXL3, MLX, NVFP4, lazy maps) is refused by name, never read unbounded.
const unmapped_why = ": this Qwen4 PLE table's format has no mapped row range to bound; unset it";
/// Pages the host would not give back still count against the cap, so the next row is refused instead of read over it.
const release_why = ": the host refused to release capped PLE table pages; the next row was not read";

fn refuse(problem: anytype, comptime why: []const u8, err: anyerror) anyerror {
    const P = @TypeOf(problem);
    if (comptime @typeInfo(P) == .pointer and @hasDecl(@typeInfo(P).pointer.child, "reject"))
        return problem.reject(env_name ++ why);
    return err;
}

/// `load(args)`'s GPU owner holding `cap`'s bound; the bound comes first, so neither failure strands the other's owner.
pub fn loadBounded(comptime G: type, a: std.mem.Allocator, cap: ?usize, comptime load: anytype, args: anytype) !G {
    const bound: ?*Bound = if (cap) |c| try Bound.create(a, c) else null;
    errdefer if (bound) |b| b.destroy();
    var g: G = try @call(.auto, load, args);
    g.ple_bound = bound;
    return g;
}

/// ple_rows.stage, through `gpu.ple_bound` when the backend holds one and it is set; else exactly as before.
pub fn stage(a: std.mem.Allocator, gpu: anytype, weights: anytype, table: []const u8, policy: anytype, eos: u32, history: []const u32, tokens: []const u32, width: usize, problem: anytype, sink: anytype, advise: ?mapped.Advise) !void {
    const bound: ?*Bound = if (comptime @hasField(@TypeOf(gpu.*), "ple_bound")) gpu.ple_bound else null;
    const b = bound orelse return ple_rows.stage(a, weights, table, policy, eos, history, tokens, width, problem, sink, advise);
    var bounded: Bounded(@TypeOf(weights.*)) = .{ .inner = weights, .bound = b };
    var clip = b.advise(advise orelse .{});
    return ple_rows.stage(a, &bounded, table, policy, eos, history, tokens, width, problem, sink, if (advise != null) clip.advice() else null);
}
