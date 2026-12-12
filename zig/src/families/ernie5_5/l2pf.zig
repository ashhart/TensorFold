//! TF_ERNIE55_L2PF: at two ranks, the weights a rank reads after each gather read into L2 on a side stream meanwhile.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");

/// A layer's sites: a before the attention's z gather, b before its halves' gather, c before the feed-forward's.
pub const Site = enum(u2) { a, b, c };

/// One site's rows of the table and their bytes.
pub const Span = struct { at: u32 = 0, rows: u32 = 0, bytes: u64 = 0 };

/// GLM's TF_GLM_L2PF defaults (DeepSeek V4.1's): a site's budget, the CTAs it spreads over, its pace beside a gather.
pub const budget: u64 = 12 << 20;
const ctas: u32 = 2;
const pace_gbps: u32 = 150;
/// DeepSeek V4.1's launch: 32 KiB pieces, paced as one piece per `chunk / rate` ns.
const chunk: u32 = 32 << 10;
const max_sources = 16;

/// Whether a call of `n` rows prefetches: at most `heads` rows, so every verify window and any prompt chunk that short.
pub fn rowsPrefetch(n: usize, heads: usize) bool {
    return n <= heads;
}

const Sources = struct {
    ptrs: [max_sources]u64 = undefined,
    len: usize = 0,
    /// A source past `max_sources` was dropped: the table turns prefetch off rather than run a partial site.
    over: bool = false,

    fn add(s: *Sources, p: u64) void {
        if (p == 0) return;
        if (s.len == max_sources) {
            s.over = true;
            return;
        }
        s.ptrs[s.len] = p;
        s.len += 1;
    }

    fn lane(s: *Sources, q: cuda.qmmf.Weight) void {
        s.add(q.scales);
        s.add(q.codes);
    }
};

/// The attention's first reads: HCA's q_down and kv, DSA's q_a and kv_a.
fn head(s: *Sources, l: weights.Layer) void {
    switch (l.attention) {
        .hca => |h| {
            s.lane(h.q_down);
            s.lane(h.kv);
        },
        .dsa => |d| {
            s.lane(d.q_a);
            s.lane(d.kv_a);
        },
    }
}

/// The buffers rank `r` reads first after site `site` of layer `j`, in its matmuls' order.
fn sources(layers: []const weights.Layer, j: usize, site: Site, r: usize) Sources {
    var s: Sources = .{};
    const l = layers[j];
    switch (site) {
        .a => switch (l.attention) {
            .hca => |h| {
                const rg = h.wa.len / 2;
                for (h.wa[r * rg ..][0..rg]) |w| s.lane(w);
                s.lane(h.gate_ranks[r]);
                s.lane(h.wb[r]);
            },
            .dsa => |d| {
                s.lane(d.gate_ranks[r]);
                s.lane(d.wo[r]);
            },
        },
        .b => {
            s.add(l.hyper[1].fnw);
            switch (l.ffn) {
                .dense => |f| {
                    s.lane(f.gate_ranks[r]);
                    s.lane(f.up_ranks[r]);
                },
                .moe => |m| {
                    s.lane(m.router);
                    s.lane(m.fc1);
                    s.lane(m.s_gate_ranks[r]);
                    s.lane(m.s_up_ranks[r]);
                },
            }
        },
        .c => {
            if (l.ffn == .moe) s.lane(l.ffn.moe.fc2);
            if (j + 1 < layers.len) {
                s.add(layers[j + 1].hyper[0].fnw);
                head(&s, layers[j + 1]);
            }
        },
    }
    return s;
}

/// l2pf.take: the bytes of each of `sizes` in order within `limit`, 16-byte multiples, the last one's head, 0 past it.
pub fn take(sizes: []const u64, limit: u64, out: []u64) void {
    var left = limit;
    for (sizes, out) |n, *got| {
        got.* = if (left < 16) 0 else @min(left, n) / 16 * 16;
        left -= got.*;
    }
}

/// Rank r's (address, bytes) rows per site from `bufs`; false if a source starts no upload or a site has too many.
pub fn table(gpa: std.mem.Allocator, bufs: []const cuda.DeviceBuffer, layers: []const weights.Layer, r: usize, limit: u64, rows: *std.ArrayList([2]i64), spans: []Span) !bool {
    std.debug.assert(spans.len == layers.len * 3);
    for (layers, 0..) |_, j| for ([_]Site{ .a, .b, .c }) |site| {
        const sp = &spans[j * 3 + @backingInt(site)];
        sp.* = .{ .at = @intCast(rows.items.len) };
        const src = sources(layers, j, site, r);
        if (src.over) {
            std.log.warn("TF_ERNIE55_L2PF: layer {d}'s site {t} reads more than {d} weight buffers; prefetch off", .{ j, site, max_sources });
            return false;
        }
        var sizes: [max_sources]u64 = undefined;
        for (src.ptrs[0..src.len], sizes[0..src.len]) |p, *n| n.* = for (bufs) |b| {
            if (b.ptr == p) break b.len;
        } else {
            std.log.warn("TF_ERNIE55_L2PF: layer {d}'s site {t} reads 0x{x}, which starts no weight buffer; prefetch off", .{ j, site, p });
            return false;
        };
        var got: [max_sources]u64 = undefined;
        take(sizes[0..src.len], limit, got[0..src.len]);
        for (src.ptrs[0..src.len], got[0..src.len]) |p, b| if (b > 0) {
            try rows.append(gpa, .{ @intCast(p), @intCast(b) });
            sp.rows += 1;
            sp.bytes += b;
        };
    };
    return true;
}

/// The prefetch's own stream, events, kernels and table; the main stream forks at each site and joins once a call.
pub const L2pf = struct {
    gpa: std.mem.Allocator,
    side: cuda.Stream,
    fork_ev: cuda.Event,
    join_ev: cuda.Event,
    mods: [2]cuda.Module,
    paced: cuda.Function,
    rows: cuda.DeviceBuffer,
    spans: []Span,

    /// Rank r's table over the loaded weights; null when a source is not an upload of its own.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, r: usize) !?L2pf {
        const spans = try gpa.alloc(Span, w.layers.len * 3);
        errdefer gpa.free(spans);
        var host: std.ArrayList([2]i64) = .empty;
        defer host.deinit(gpa);
        if (!try table(gpa, w.buffers.items, w.layers, r, budget, &host, spans)) {
            gpa.free(spans);
            return null;
        }
        if (host.items.len == 0) return error.NoPrefetchRows;
        var total: u64 = 0;
        for (spans) |sp| total += sp.bytes;
        std.log.info("TF_ERNIE55_L2PF: rank {d}, {d} rows, {d} MiB a token, {d} CTAs a site at {d} GB/s", .{ r, host.items.len, total >> 20, ctas, pace_gbps });
        var rows = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(host.items));
        errdefer rows.free();
        var mods: [2]cuda.Module = .{ try cuda.Module.load(d, cuda.kernels.l2pf), undefined };
        errdefer mods[0].unload();
        mods[1] = try cuda.Module.load(d, cuda.kernels.l2pace);
        errdefer mods[1].unload();
        var side = try cuda.Stream.init(d, true);
        errdefer side.deinit();
        var fork_ev = try cuda.Event.init(d, false);
        errdefer fork_ev.deinit();
        var join_ev = try cuda.Event.init(d, false);
        errdefer join_ev.deinit();
        const paced = try mods[1].function("_ZN12dsv41_l2pace12paced_kernelEPKlijmm");
        return .{ .gpa = gpa, .side = side, .fork_ev = fork_ev, .join_ev = join_ev, .mods = mods, .paced = paced, .rows = rows, .spans = spans };
    }

    /// Before the weights free: the side stream drains first (Stream.deinit synchronizes).
    pub fn deinit(p: *L2pf) void {
        p.side.deinit();
        p.fork_ev.deinit();
        p.join_ev.deinit();
        p.rows.free();
        for (&p.mods) |*m| m.unload();
        p.gpa.free(p.spans);
        p.* = undefined;
    }

    /// Site `site` of layer `j` read into L2 on the side stream, paced, from this point of `main` on.
    pub fn fork(p: *const L2pf, main: cuda.Stream, j: usize, site: Site) !void {
        const sp = p.spans[j * 3 + @backingInt(site)];
        if (sp.rows == 0) return;
        try p.fork_ev.record(main);
        try p.side.wait(p.fork_ev);
        var a: cuda.Args = .{};
        a.add(p.rows.ptr + @as(u64, sp.at) * 16);
        a.add(@as(c_int, @intCast(sp.rows)));
        a.add(chunk);
        a.add(@as(u64, @max(1, (chunk + pace_gbps / 2) / pace_gbps))); // GB/s is bytes a ns
        a.add(@as(u64, 0));
        try cuda.launch.launch(p.paced, .{ .grid = .{ .x = ctas }, .block = .{ .x = 32 } }, p.side, &a);
    }

    /// A call's end: `main` waits for every site forked on it, so nothing is in flight past the call.
    pub fn join(p: *const L2pf, main: cuda.Stream) !void {
        try p.join_ev.record(p.side);
        try main.wait(p.join_ev);
    }
};

fn bf16At(codes: u64) cuda.qmmf.Weight {
    return .{ .mode = .bf16, .codes = codes, .scales = 0, .n = 64, .k = 64, .npad = 64 };
}

test "the table: rank 1's weights after each site in their order, the next layer's head after the last, a 12 MiB budget" {
    const t = std.testing;
    const MiB = 1 << 20;
    const at = struct {
        fn p(i: u64) u64 {
            return 0x10_0000_0000 + i * 0x1000_0000;
        }
    }.p;
    var wa = [_]cuda.qmmf.Weight{ bf16At(at(0)), bf16At(at(1)), bf16At(at(2)), bf16At(at(3)) };
    var l0: weights.Layer = undefined; // HCA, MoE
    l0.attention = .{ .hca = undefined };
    l0.attention.hca.wa = &wa;
    l0.attention.hca.gate_ranks[1] = .{ .mode = .fp8g, .codes = at(5), .scales = at(4), .n = 64, .k = 64, .npad = 64 };
    l0.attention.hca.wb[1] = bf16At(at(6));
    l0.hyper[1].fnw = at(7);
    l0.ffn = .{ .moe = undefined };
    l0.ffn.moe.router = bf16At(at(8));
    l0.ffn.moe.fc1 = bf16At(at(9));
    l0.ffn.moe.s_gate_ranks[1] = bf16At(at(10));
    l0.ffn.moe.s_up_ranks[1] = bf16At(at(11));
    l0.ffn.moe.fc2 = bf16At(at(12));
    var l1: weights.Layer = undefined; // DSA, dense
    l1.hyper[0].fnw = at(13);
    l1.attention = .{ .dsa = undefined };
    l1.attention.dsa.q_a = bf16At(at(14));
    l1.attention.dsa.kv_a = bf16At(at(15));
    l1.attention.dsa.gate_ranks[1] = bf16At(at(16));
    l1.attention.dsa.wo[1] = bf16At(at(17));
    l1.hyper[1].fnw = at(18);
    l1.ffn = .{ .dense = undefined };
    l1.ffn.dense.gate_ranks[1] = bf16At(at(19));
    l1.ffn.dense.up_ranks[1] = bf16At(at(20));
    const sizes = [_]u64{ 9, 9, 1, 1, 1, 1, 34, 2, 8, 8, 1, 1, 4, 2, 4, 4, 1, 1, 1, 1, 1 };
    var bufs: [sizes.len]cuda.DeviceBuffer = undefined;
    for (&bufs, sizes, 0..) |*b, n, i| b.* = .{ .d = undefined, .ptr = at(i), .len = n * MiB };
    var rows: std.ArrayList([2]i64) = .empty;
    defer rows.deinit(t.allocator);
    var spans: [6]Span = undefined;
    try t.expect(try table(t.allocator, &bufs, &.{ l0, l1 }, 1, budget, &rows, &spans));
    const ai = struct {
        fn p(i: u64) i64 {
            return @intCast(at(i));
        }
    }.p;
    const want = [_][2]i64{
        // layer 0's a: rank 1's two groups, its gate's scales then codes, its o_proj half's head
        .{ ai(2), MiB },      .{ ai(3), MiB },      .{ ai(4), MiB },     .{ ai(5), MiB },      .{ ai(6), 8 * MiB },
        // b: the feed-forward's mHC map, the router, fc1's head
        .{ ai(7), 2 * MiB },  .{ ai(8), 8 * MiB },  .{ ai(9), 2 * MiB },
        // c: fc2, then layer 1's mHC map and its attention's head
        .{ ai(12), 4 * MiB }, .{ ai(13), 2 * MiB },
        .{ ai(14), 4 * MiB }, .{ ai(15), 2 * MiB },
        // layer 1's a: DSA's gate and o_proj, rank 1's; b: the mHC map, the dense gate and up, rank 1's
        .{ ai(16), MiB },    .{ ai(17), MiB },     .{ ai(18), MiB },
        .{ ai(19), MiB },     .{ ai(20), MiB },
    };
    try t.expectEqualSlices([2]i64, &want, rows.items);
    // the last layer's c: a dense one, and no layer after it
    try t.expectEqualSlices(Span, &.{
        .{ .at = 0, .rows = 5, .bytes = 12 * MiB }, .{ .at = 5, .rows = 3, .bytes = 12 * MiB },
        .{ .at = 8, .rows = 4, .bytes = 12 * MiB }, .{ .at = 12, .rows = 2, .bytes = 2 * MiB },
        .{ .at = 14, .rows = 3, .bytes = 3 * MiB }, .{ .at = 17 },
    }, &spans);
    rows.clearRetainingCapacity();
    // wa[2], rank 1's first group, starts no buffer: prefetch off
    try t.expect(!try table(t.allocator, bufs[3..], &.{ l0, l1 }, 1, budget, &rows, &spans));
}

test "take: each size in order within the budget, in 16-byte multiples, the last one's head and nothing past it" {
    const t = std.testing;
    var out: [3]u64 = undefined;
    take(&.{ 1 << 20, 34 << 20, 2 << 20 }, 12 << 20, &out);
    try t.expectEqual([3]u64{ 1 << 20, 11 << 20, 0 }, out);
    take(&.{ 1000, 50, 7 }, 4096, &out);
    try t.expectEqual([3]u64{ 992, 48, 0 }, out);
}

/// One HCA, dense layer whose rank-1 site a reads `groups` o_proj groups plus its gate and o_proj half.
fn capacityLayer(wa: []cuda.qmmf.Weight, w: fn (u64) cuda.qmmf.Weight) weights.Layer {
    const g: u64 = wa.len;
    for (wa, 0..) |*x, i| x.* = w(i);
    var l: weights.Layer = undefined;
    l.attention = .{ .hca = undefined };
    l.attention.hca.wa = wa;
    l.attention.hca.gate_ranks[1] = w(g);
    l.attention.hca.wb[1] = w(g + 1);
    l.hyper[1].fnw = w(g + 2).codes;
    l.ffn = .{ .dense = undefined };
    l.ffn.dense.gate_ranks[1] = w(g + 3);
    l.ffn.dense.up_ranks[1] = w(g + 4);
    return l;
}

fn capAt(i: u64) u64 {
    return 0x20_0000_0000 + i * 0x1000_0000;
}

fn capFp8(i: u64) cuda.qmmf.Weight {
    return .{ .mode = .fp8g, .codes = capAt(2 * i + 1), .scales = capAt(2 * i), .n = 64, .k = 64, .npad = 64 };
}

fn capBf16(i: u64) cuda.qmmf.Weight {
    return bf16At(capAt(2 * i + 1));
}

test "the table: a site of exactly 16 sources builds, more turns prefetch off, zero scale pointers count none" {
    const t = std.testing;
    const MiB = 1 << 20;
    var bufs: [64]cuda.DeviceBuffer = undefined;
    for (&bufs, 0..) |*b, i| b.* = .{ .d = undefined, .ptr = capAt(i), .len = MiB };
    var rows: std.ArrayList([2]i64) = .empty;
    defer rows.deinit(t.allocator);
    var spans: [3]Span = undefined;
    // 6 rank-1 fp8 groups, then the gate and o_proj half: 2 * 6 + 2 + 2 = 16 sources, the capacity
    var wa16: [12]cuda.qmmf.Weight = undefined;
    try t.expect(try table(t.allocator, &bufs, &.{capacityLayer(&wa16, capFp8)}, 1, budget, &rows, &spans));
    try t.expectEqual(Span{ .at = 0, .rows = 12, .bytes = 12 * MiB }, spans[0]);
    try t.expectEqual(@as(i64, @intCast(capAt(12))), rows.items[0][0]);
    // 7 groups: 18 sources, past the capacity; the table refuses before any write past it
    rows.clearRetainingCapacity();
    var wa18: [14]cuda.qmmf.Weight = undefined;
    try t.expect(!try table(t.allocator, &bufs, &.{capacityLayer(&wa18, capFp8)}, 1, budget, &rows, &spans));
    // the same 7 groups in BF16 have no scales: 7 + 1 + 1 = 9 sources, which fit
    rows.clearRetainingCapacity();
    try t.expect(try table(t.allocator, &bufs, &.{capacityLayer(&wa18, capBf16)}, 1, budget, &rows, &spans));
    try t.expectEqual(Span{ .at = 0, .rows = 9, .bytes = 9 * MiB }, spans[0]);
    // rank 1's first scales (at 12) starting no upload still turns prefetch off
    rows.clearRetainingCapacity();
    try t.expect(!try table(t.allocator, bufs[13..], &.{capacityLayer(&wa16, capFp8)}, 1, budget, &rows, &spans));
}

test "rowsPrefetch: calls of up to heads() rows prefetch: verify windows and short prompt cuts, not longer chunks" {
    const t = std.testing;
    // heads() is min(window_rows 8, the prompt chunk's rows): 8 for 512-row chunks
    try t.expect(rowsPrefetch(1, 8));
    try t.expect(rowsPrefetch(8, 8));
    try t.expect(!rowsPrefetch(9, 8));
    try t.expect(!rowsPrefetch(512, 8));
    // feed's last cut of a 515-token prompt in 512-row chunks is 3 rows, so it prefetches
    try t.expect(rowsPrefetch(515 - 512, 8));
    // with 4-row prompt chunks heads() is 4, and every call, chunk or window, prefetches
    for (1..5) |n| try t.expect(rowsPrefetch(n, 4));
}
