//! Window-control research switches, all off unless set; read once at first use.
const std = @import("std");
const platform = @import("sys");
const env = platform.environment;

var inited = false;
var fd: c_int = -1;
var dense_on = false;
var policy_on: u8 = 0;
var copy_cap: ?usize = null;

fn init() void {
    if (inited) return;
    inited = true;
    if (env.path("TF_X3_TRACE", env.rawText("TF_X3_TRACE")) catch null) |path| {
        const file = std.heap.page_allocator.dupeSentinel(u8, path, 0) catch return;
        fd = platform.c.open(file, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o644));
        if (fd < 0) std.log.warn("TF_X3_TRACE={s}: cannot open; no trace", .{path}) else std.log.info("TF_X3_TRACE={s}: round trace on", .{path});
    }
    dense_on = env.read(bool, "TF_X3_DENSE", false) catch false;
    policy_on = env.read(u8, "TF_X3_POLICY", 0) catch 0;
    copy_cap = env.read(?usize, "TF_X3_COPY_CAP", null) catch null;
    if (copy_cap) |c| std.log.info("TF_X3_COPY_CAP={d}: a copy window verifies at most {d} drafts", .{ c, c });
    if (dense_on) std.log.warn("TF_X3_DENSE=1: research mode, one token a round", .{});
    if (policy_on != 0) std.log.info("TF_X3_POLICY={d}: lone head windows priced by expected - rate x ms", .{policy_on});
}

pub fn tracing() bool {
    init();
    return fd >= 0;
}

pub fn dense() bool {
    init();
    return dense_on;
}

pub fn copyCap() ?usize {
    init();
    return copy_cap;
}

pub fn policy() u8 {
    init();
    return policy_on;
}

/// What the chooser saw and did this round (arena-owned slices, valid until the round ends).
pub const Rec = struct {
    t0_ns: i128 = 0,
    offered: usize = 0,
    tokens: []const u32 = &.{},
    parents: ?[]const i32 = null,
    copy: []const u32 = &.{},
    chances: []const f64 = &.{},
    prices: []const f64 = &.{},
    sources: []const u8 = &.{},
    pick: ?u32 = null, // the allocator's count before a probe or the dense override
    count: ?u32 = null, // the count the window kept
    probe: bool = false,
    path: []const u32 = &.{}, // the accepted rows before any cut
    rate: f64 = 0,
};

pub var rec: Rec = .{};

pub fn nowNs() i128 {
    var t: platform.c.timespec = undefined;
    _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &t);
    return @as(i128, t.sec) * 1_000_000_000 + t.nsec;
}

pub fn begin() void {
    rec = .{ .t0_ns = nowNs() };
}

/// Running tokens a ms of a lone stream (TF_X3_POLICY): an exponential average over its rounds.
var avg_tok: f64 = 0;
var avg_ms: f64 = 0;

pub fn rate() f64 {
    return if (avg_ms > 0) avg_tok / avg_ms else 0;
}

pub fn observeRate(tokens: usize, ms: f64) void {
    if (!(ms > 0) or !std.math.isFinite(ms) or tokens == 0) return;
    const t: f64 = @floatFromInt(tokens);
    if (avg_ms == 0) {
        avg_tok = t;
        avg_ms = ms;
    } else {
        avg_tok += 0.05 * (t - avg_tok);
        avg_ms += 0.05 * (ms - avg_ms);
    }
}

/// The count with the most expected tokens less `lambda` x its price (Dinkelbach's step for tokens a ms over rounds).
pub fn bestNet(chances: []const f64, prices: anytype, most: usize, lambda: f64) ?u32 {
    var best: ?u32 = null;
    var best_v = -std.math.inf(f64);
    var expected: f64 = 1;
    var k: usize = 0;
    while (k <= @min(most, chances.len)) : (k += 1) {
        if (k > 0) expected += chances[k - 1];
        const ms = prices.get(@intCast(k + 1)) orelse continue;
        const v = expected - lambda * ms;
        if (v > best_v) {
            best_v = v;
            best = @intCast(k);
        }
    }
    return best;
}

/// The lone head window's chooser this round, and TF_X3_POLICY's count over it; arena slices live until the round ends.
pub fn noteHead(a: std.mem.Allocator, counts: []u32, probs: []const f64, prices: anytype, samples: anytype, most: usize, width: usize, live: bool) !void {
    init();
    if (live and policy_on == 1 and rate() > 0) {
        if (bestNet(probs, prices, most, rate())) |k| counts[0] = k;
        rec.rate = rate();
    }
    rec.pick = counts[0];
    if (!tracing()) return;
    rec.chances = probs;
    if (!live) return;
    const pr = try a.alloc(f64, width + 1);
    const src = try a.alloc(u8, width + 1);
    for (pr, src, 1..) |*x, *y, rows| {
        x.* = prices.get(@intCast(rows)) orelse -1;
        const sm = samples.get(@intCast(rows - 1));
        y.* = if (sm != null and sm.? > 0) 0 else 1;
    }
    rec.prices = pr;
    rec.sources = src;
}

fn w(buf: *std.ArrayList(u8), a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) void {
    buf.print(a, fmt, args) catch {};
}

fn list(buf: *std.ArrayList(u8), a: std.mem.Allocator, name: []const u8, comptime fmt: []const u8, xs: anytype) void {
    w(buf, a, ",\"{s}\":[", .{name});
    for (xs, 0..) |x, i| {
        if (i > 0) w(buf, a, ",", .{});
        w(buf, a, fmt, .{x});
    }
    w(buf, a, "]", .{});
}

pub fn emit(a: std.mem.Allocator, stream: []const u8, position: u64, context: usize, kind: []const u8, rows: usize, got: []const u32, ms: f64) void {
    if (fd < 0) return;
    var buf: std.ArrayList(u8) = .empty;
    w(&buf, a, "{{\"s\":\"{s}\",\"t0\":{d},\"pos\":{d},\"ctx\":{d},\"kind\":\"{s}\",\"n\":{d},\"rows\":{d},\"ms\":{d:.4}", .{ stream, rec.t0_ns, position, context, kind, rec.offered, rows, ms });
    if (rec.pick) |p| w(&buf, a, ",\"pick\":{d}", .{p});
    if (rec.count) |c| w(&buf, a, ",\"cnt\":{d}", .{c});
    if (rec.probe) w(&buf, a, ",\"probe\":true", .{});
    if (rec.rate > 0) w(&buf, a, ",\"rate\":{d:.5}", .{rec.rate});
    list(&buf, a, "tok", "{d}", rec.tokens);
    if (rec.parents) |p| list(&buf, a, "par", "{d}", p);
    if (rec.copy.len > 0) list(&buf, a, "cp", "{d}", rec.copy);
    if (rec.chances.len > 0) list(&buf, a, "ch", "{e:.6}", rec.chances);
    if (rec.prices.len > 0) list(&buf, a, "pr", "{d:.3}", rec.prices);
    if (rec.sources.len > 0) list(&buf, a, "src", "{d}", rec.sources);
    list(&buf, a, "path", "{d}", rec.path);
    list(&buf, a, "got", "{d}", got);
    w(&buf, a, "}}\n", .{});
    const bytes = buf.items;
    var done: usize = 0;
    while (done < bytes.len) {
        const n = platform.c.write(fd, bytes.ptr + done, bytes.len - done);
        if (n <= 0) {
            fd = -1;
            return;
        }
        done += @intCast(n);
    }
}
