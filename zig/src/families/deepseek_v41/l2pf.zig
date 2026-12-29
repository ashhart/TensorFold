//! TF_DSV41_L2PF: the decode windows' L2 prefetch tables, filled at boot; prefetch launches on a side stream.

const std = @import("std");
const cuda = @import("cuda");
const block = @import("block.zig");
const fwd = @import("forward.zig");
const run = @import("run.zig");
const load = @import("cuda_weights.zig");

const log = std.log.scoped(.dsv41);

pub const Mode = enum { off, bulk };

pub const Settings = struct {
    mode: Mode = .off,
    rows: u32 = 16,
};

pub const Error = error{ L2pfTable, L2pfSpan };

fn get(name: [:0]const u8) ?[]const u8 {
    const v = @import("sys").environment.Process.get(.{}, name) orelse return null;
    const t = std.mem.trim(u8, v, " \t");
    return if (t.len == 0) null else t;
}

/// The knobs as l2pf.settings reads them; the emitter's fixed values checked against their own knobs.
pub fn settings(o: block.Options) !Settings {
    var s: Settings = .{};
    s.mode = @fromBackingInt(@intCast(try @import("sys").environment.read(u8, "TF_DSV41_L2PF", 0)));
    if (s.mode == .off) return s;
    s.rows = try @import("sys").environment.read(u32, "TF_DSV41_L2PF_ROWS", s.rows);
    // the emitter's launches carry these values (block.Options defaults): another value is refused
    const fixed = [_]struct { name: [:0]const u8, want: f64 }{
        .{ .name = "TF_DSV41_L2PF_MB", .want = @as(f64, @floatFromInt(o.l2pf_budget)) / (1 << 20) },
        .{ .name = "TF_DSV41_L2PF_CHUNK_KB", .want = @as(f64, @floatFromInt(o.l2pf_chunk)) / 1024 },
        .{ .name = "TF_DSV41_L2PF_PACE_GBPS", .want = o.l2pf_pace_gbps },
        .{ .name = "TF_DSV41_L2PF_PACE_CTAS", .want = @floatFromInt(o.l2pf_pace_ctas) },
        .{ .name = "TF_DSV41_L2PF_DELAY_US", .want = 0 },
    };
    for (fixed) |k| if (get(k.name)) |v| {
        const x = @import("sys").environment.value(f64, k.name, v, k.want) catch return error.InvalidEnvironment;
        if (x != k.want) {
            log.err("{s}={s}: the Zig emitter's L2 prefetch launches use {d} (the reference's)", .{ k.name, v, k.want });
            return error.InvalidEnvironment;
        }
    };
    for ([_][:0]const u8{ "TF_DSV41_L2PF_SITES", "TF_DSV41_L2PF_PACE_SITES", "TF_DSV41_L2PF_AT" }) |name|
        try @import("sys").environment.check(name, get(name));
    return s;
}

/// A span to prefetch: a 16-byte-aligned start and a multiple of 16 bytes.
pub const Span = struct { addr: u64, bytes: u64 };

/// Where a source lives: its first byte and the end of the allocation that holds it (the span may not pass it).
pub const Located = struct { addr: u64, end: u64 };

/// l2pf.take over located sources: each whole, the last one's head, `budget` bytes in all; unresolved sources skipped.
pub fn take(out: *std.ArrayList(Span), a: std.mem.Allocator, srcs: []const block.Emitter.L2Src, at: []const ?Located, budget: u64) !void {
    var left = budget;
    for (srcs, at) |s, loc| {
        if (left < 16) break;
        const l = loc orelse continue;
        const start = std.mem.alignForward(u64, l.addr, 16);
        const end = @min(l.addr + s.bytes, l.end);
        if (end <= start) continue;
        const n = @min(left, end - start) / 16 * 16;
        if (n == 0) continue;
        try out.append(a, .{ .addr = start, .bytes = n });
        left -= n;
    }
}

/// The emitter's own row count for a site (its table's shape): `take` over the declared sizes.
fn rowsOf(srcs: []const block.Emitter.L2Src, budget: u64) usize {
    var left = budget;
    var rows: usize = 0;
    for (srcs) |s| {
        if (left < 16) break;
        const n = @min(left, s.bytes) / 16 * 16;
        if (n == 0) continue;
        rows += 1;
        left -= n;
    }
    return rows;
}

/// The side stream and the filled tables (rank-local; every rank runs the same launches on its own weights).
pub const L2pf = struct {
    side: run.Runner.Side,
    tables: usize,
    bytes: [3]u64,

    pub fn deinit(p: *L2pf) void {
        p.side.stream.deinit();
        p.side.fork.deinit();
        p.side.join.deinit();
    }
};

/// Fills every "s.L<i>.pf.{o,f,x}" table and turns the side stream on; null when off; a bad table leaves it off.
pub fn install(gpa: std.mem.Allocator, f: *fwd.Forward, weights: *const load.Weights) !?*L2pf {
    const s = try settings(f.opts);
    if (s.mode == .off) return null;
    return fill(gpa, f, weights, s) catch |e| switch (e) {
        error.L2pfTable, error.L2pfSpan => {
            log.err("l2pf: OFF ({t}): the decode windows run without the L2 prefetch (TF_DSV41_L2PF=1 asked for it)", .{e});
            return null;
        },
        else => return e,
    };
}

fn fill(gpa: std.mem.Allocator, f: *fwd.Forward, weights: *const load.Weights, s: Settings) !*L2pf {
    const r = f.runner;
    var la = std.heap.ArenaAllocator.init(gpa);
    defer la.deinit();
    const a = la.allocator();
    var e: block.Emitter = .{ .a = a, .cfg = f.cfg, .w = f.widths, .o = f.opts, .n = 1, .start = 0 };
    const p = try gpa.create(L2pf);
    errdefer gpa.destroy(p);
    p.* = .{ .side = .{ .stream = try cuda.Stream.init(r.d, true), .fork = try cuda.Event.init(r.d, false), .join = try cuda.Event.init(r.d, false), .rows = s.rows }, .tables = 0, .bytes = @splat(0) };
    errdefer p.deinit();
    var nb: [64]u8 = undefined;
    for (try f.backbone(a)) |L| for (std.enums.values(block.Emitter.L2Site)) |site| {
        const role = try std.fmt.bufPrint(&nb, "s.L{d}.pf.{t}", .{ L, site });
        const table = r.addressOf(role) orelse continue;
        const srcs = try e.l2pfSources(L, site);
        const at = try a.alloc(?Located, srcs.len);
        for (srcs, at) |x, *y| y.* = try locate(r, weights, x);
        var spans: std.ArrayList(Span) = .empty;
        try take(&spans, a, srcs, at, f.opts.l2pf_budget);
        const want = rowsOf(srcs, f.opts.l2pf_budget);
        if (spans.items.len != want) {
            log.err("l2pf: {s} resolves {d} spans, the emitter's table holds {d}", .{ role, spans.items.len, want });
            return error.L2pfTable;
        }
        const words = try a.alloc(i64, 2 * spans.items.len);
        for (spans.items, 0..) |sp, i| {
            words[2 * i] = @intCast(sp.addr);
            words[2 * i + 1] = @intCast(sp.bytes);
            p.bytes[@backingInt(site)] += sp.bytes;
        }
        try cuda.DeviceBuffer.upload(.{ .d = r.d, .ptr = table, .len = 16 * spans.items.len }, 0, std.mem.sliceAsBytes(words));
        p.tables += 1;
    };
    p.tables += try busTables(r, weights, &e, try f.backbone(a));
    r.l2pf = &p.side;
    log.info("l2pf: bulk, {d} MiB a site, {d} tables (o {d:.1} / f {d:.1} / x {d:.1} MiB), sites x / f paced at {d} GB/s on {d} CTAs, windows <= {d} rows, a side stream", .{ f.opts.l2pf_budget >> 20, p.tables, mib(p.bytes[0]), mib(p.bytes[1]), mib(p.bytes[2]), f.opts.l2pf_pace_gbps, f.opts.l2pf_pace_ctas, s.rows });
    return p;
}

fn mib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 20);
}

/// A source's device address and the end of the allocation holding it; null: the rank has no such tensor (left out).
fn locate(r: *const run.Runner, weights: *const load.Weights, x: block.Emitter.L2Src) !?Located {
    switch (x.kind) {
        .weight => {
            const t = weights.get(x.name) orelse return null;
            return .{ .addr = t.ptr, .end = t.ptr + t.len };
        },
        .words => {
            var nb: [160]u8 = undefined;
            const lanes = try std.fmt.bufPrint(&nb, "s.{s}.lanes", .{x.name});
            // in place (TF_DSV41_FORMS_INPLACE) the form lives in its trellis weight's buffer
            if (r.addressOf(lanes)) |p| return .{ .addr = p, .end = ownedEnd(r, p) orelse weightEnd(weights, p) orelse return error.L2pfSpan };
            const tr = try std.fmt.bufPrint(&nb, "{s}.trellis", .{x.name});
            const t = weights.get(tr) orelse return null;
            return .{ .addr = t.ptr, .end = t.ptr + t.len };
        },
        .expert => {
            const tab = r.addressOf(x.name) orelse return null;
            var ptr: [8]u8 = undefined;
            try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = tab, .len = 8 * (@as(usize, x.index) + 1) }, 8 * @as(usize, x.index), &ptr);
            const addr = std.mem.readInt(u64, &ptr, .little);
            var it = weights.map.valueIterator();
            while (it.next()) |t| if (t.ptr <= addr and addr < t.ptr + t.len) return .{ .addr = addr, .end = t.ptr + t.len };
            if (ownedEnd(r, addr)) |end| return .{ .addr = addr, .end = end };
            log.err("l2pf: {s}[{d}] = 0x{x} is inside no allocation", .{ x.name, x.index, addr });
            return error.L2pfSpan;
        },
    }
}

/// The end of the runner-owned buffer holding `addr`.
fn ownedEnd(r: *const run.Runner, addr: u64) ?u64 {
    for (r.owned.items) |b| if (b.ptr <= addr and addr < b.ptr + b.len) return b.ptr + b.len;
    return null;
}

fn weightEnd(weights: *const load.Weights, addr: u64) ?u64 {
    var it = weights.map.valueIterator();
    while (it.next()) |t| if (t.ptr <= addr and addr < t.ptr + t.len) return t.ptr + t.len;
    return null;
}

test "l2pf.take: l2pf.py's spans (aligned starts, whole sources, the last one's head, missing ones left out)" {
    const a = std.testing.allocator;
    const S = block.Emitter.L2Src;
    const srcs = [_]S{
        .{ .kind = .weight, .name = "a", .bytes = 64 },
        .{ .kind = .weight, .name = "gone", .bytes = 32 },
        .{ .kind = .words, .name = "b", .bytes = 100 },
        .{ .kind = .weight, .name = "c", .bytes = 4096 },
        .{ .kind = .weight, .name = "d", .bytes = 64 },
    };
    const at = [_]?Located{ .{ .addr = 0x1000, .end = 0x1040 }, null, .{ .addr = 0x2008, .end = 0x3000 }, .{ .addr = 0x4000, .end = 0x9000 }, .{ .addr = 0xa000, .end = 0xb000 } };
    var out: std.ArrayList(Span) = .empty;
    defer out.deinit(a);
    try take(&out, a, &srcs, &at, 256);
    // a whole; b from 0x2010 to its end 0x206c (92 bytes -> 80); c's head: 256 - 64 - 80 = 112; budget spent before d
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
    try std.testing.expectEqual(Span{ .addr = 0x1000, .bytes = 64 }, out.items[0]);
    try std.testing.expectEqual(Span{ .addr = 0x2010, .bytes = 80 }, out.items[1]);
    try std.testing.expectEqual(Span{ .addr = 0x4000, .bytes = 112 }, out.items[2]);
    // with every source located and aligned, the spans are the emitter's rows
    const all = [_]?Located{ .{ .addr = 0x1000, .end = 0x1040 }, .{ .addr = 0x1100, .end = 0x1120 }, .{ .addr = 0x2000, .end = 0x3000 }, .{ .addr = 0x4000, .end = 0x9000 }, .{ .addr = 0xa000, .end = 0xb000 } };
    out.clearRetainingCapacity();
    try take(&out, a, &srcs, &all, 1 << 20);
    try std.testing.expectEqual(rowsOf(&srcs, 1 << 20), out.items.len);
}

test "l2pf.busWords: the mixing matrix's row first, then take's rows; other counts or a misaligned matrix refused" {
    const a = std.testing.allocator;
    const srcs = [_]block.Emitter.L2Src{
        .{ .kind = .weight, .name = "a", .bytes = 64 },
        .{ .kind = .weight, .name = "b", .bytes = 4096 },
    };
    const at = [_]?Located{ .{ .addr = 0x1000, .end = 0x1040 }, .{ .addr = 0x4000, .end = 0x9000 } };
    const mix: Span = .{ .addr = 0x20000, .bytes = 983_040 };
    var words: [3][2]i64 = undefined;
    try busWords(a, &words, mix, &srcs, &at, 256);
    try std.testing.expectEqual([3][2]i64{ .{ 0x20000, 983_040 }, .{ 0x1000, 64 }, .{ 0x4000, 192 } }, words);
    const gone = [_]?Located{ null, at[1] };
    try std.testing.expectError(error.L2pfTable, busWords(a, &words, mix, &srcs, &gone, 256));
    const odd: Span = .{ .addr = 0x20008, .bytes = 983_040 };
    try std.testing.expectError(error.L2pfTable, busWords(a, &words, odd, &srcs, &at, 256));
}

/// TF_DSV41_BUS_PREFETCH=mhc: decode's own .bus. tables, filled beside the .pf. tables; how many it filled.
fn busTables(r: *run.Runner, w: *const load.Weights, e: *block.Emitter, backbone: []const u32) !usize {
    const bus = @import("bus.zig");
    if (!bus.set.mhc) return 0;
    var n: usize = 0;
    const lists = [_]bus.List{ .x, .f };
    for (backbone) |L| for (lists) |list| {
        const role = try bus.role(e, L, list);
        const table = r.addressOf(role) orelse continue;
        const words = try e.a.alloc([2]i64, @intCast(try bus.rowsOf(e, L, list)));
        try busTable(r, w, e, L, list, words);
        const to: cuda.DeviceBuffer = .{ .d = r.d, .ptr = table, .len = 16 * words.len };
        try to.upload(0, std.mem.sliceAsBytes(words));
        n += 1;
    };
    return n;
}

fn busTable(
    r: *run.Runner,
    w: *const load.Weights,
    e: *block.Emitter,
    L: u32,
    list: @import("bus.zig").List,
    words: [][2]i64,
) !void {
    const bus = @import("bus.zig");
    const mix: ?Span = if (try bus.matrix(e, L, list)) |mr|
        .{ .addr = r.addressOf(mr) orelse return error.L2pfTable, .bytes = bus.matrixBytes(e) }
    else
        null;
    const srcs = try bus.sources(e, L, list);
    const at = try e.a.alloc(?Located, srcs.len);
    for (srcs, at) |x, *y| y.* = try locate(r, w, x);
    try busWords(e.a, words, mix, srcs, at, e.o.l2pf_budget);
}

/// A .bus. table: the mixing matrix's row first, then take's rows; an error if the emitter counted other rows.
fn busWords(
    a: std.mem.Allocator,
    words: [][2]i64,
    mix: ?Span,
    srcs: []const block.Emitter.L2Src,
    at: []const ?Located,
    budget: u64,
) !void {
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(a);
    if (mix) |m| {
        if (m.addr % 16 != 0) return error.L2pfTable;
        try spans.append(a, m);
    }
    try take(&spans, a, srcs, at, budget);
    if (spans.items.len != words.len) return error.L2pfTable;
    for (spans.items, words) |sp, *word| word.* = .{ @intCast(sp.addr), @intCast(sp.bytes) };
}
