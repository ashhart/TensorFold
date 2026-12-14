//! Host checks of the XPU_HOST_CACHE_FAST=1 pipelines against the stock slab layout and a mock copy queue.
const std = @import("std");
const ld = @import("xpu_load.zig");
const st = @import("xpu_state.zig");
const hc = @import("xpu_host_cache.zig");
const dma = @import("xpu_host_cache_dma.zig");

const t = std.testing;
const pages = std.heap.page_allocator;

fn fake(rk: usize, kind: usize, i: usize) *anyopaque {
    return @ptrFromInt(((rk + 1) << 40) | (kind << 32) | ((i + 1) << 24));
}

fn fakeRank(rk: usize) st.RankSeq {
    var rs: st.RankSeq = .{};
    for (0..ld.linear_n) |i| {
        rs.conv[i] = fake(rk, 1, i);
        rs.state[i] = fake(rk, 2, i);
    }
    for (0..ld.attn_n) |i| {
        rs.kc[i] = fake(rk, 3, i);
        rs.vc[i] = fake(rk, 4, i);
        rs.ikc[i] = fake(rk, 5, i);
        rs.pooled[i] = fake(rk, 6, i);
    }
    rs.ple_tail = fake(rk, 7, 0);
    rs.last_streams = fake(rk, 8, 0);
    rs.mtp_kc = fake(rk, 9, 0);
    rs.mtp_vc = fake(rk, 10, 0);
    rs.mtp_ikc = fake(rk, 11, 0);
    rs.mtp_pooled = fake(rk, 12, 0);
    return rs;
}

fn checkPlans(shp: ld.TpShape, tp: usize, has_mtp: bool, at: u32) !void {
    var ranks: [ld.max_tp]st.RankSeq = undefined;
    for (0..tp) |rk| ranks[rk] = fakeRank(rk);
    var plans: [ld.max_tp]dma.RankPlan = undefined;
    const total = dma.buildRankPlans(shp, has_mtp, at, ranks[0..tp], plans[0..tp]);
    try t.expectEqual(hc.slabLayout(shp, tp, has_mtp, at), total);

    var parts: [1024]hc.SlabPart = undefined;
    const n = hc.slabParts(shp, tp, has_mtp, at, &parts);
    const per_rank = n / tp;
    try t.expectEqual(n, per_rank * tp);

    for (0..tp) |rk| {
        try t.expectEqual(per_rank, plans[rk].n);
        for (plans[rk].slice(), parts[rk * per_rank ..][0..per_rank]) |op, part| {
            try t.expectEqual(part.offset, op.slab_off);
            try t.expectEqual(part.len, op.len);
        }
    }

    var all: [1024]dma.TransferOp = undefined;
    var m: usize = 0;
    for (0..tp) |rk| for (plans[rk].slice()) |op| {
        try t.expectEqual(@as(usize, 0), op.slab_off % 64);
        try t.expect(op.slab_off + op.len <= total);
        if (op.len == 0) continue;
        all[m] = op;
        m += 1;
    };
    std.mem.sort(dma.TransferOp, all[0..m], {}, struct {
        fn less(_: void, a: dma.TransferOp, b: dma.TransferOp) bool {
            return a.slab_off < b.slab_off;
        }
    }.less);
    for (1..m) |i| try t.expect(all[i - 1].slab_off + all[i - 1].len <= all[i].slab_off);
}

test "host cache dma: rank plans match stock slabParts byte for byte" {
    for ([_]ld.geometry.Shape{ ld.geometry.qwen4_q4g32, ld.geometry.flash_next }) |model| {
        for ([_]usize{ 1, 2, 4 }) |tp| {
            const shp = try ld.TpShape.forModel(model, tp);
            for ([_]bool{ false, true }) |has_mtp| {
                for ([_]u32{ 0, 1, 4096, 125000 }) |at| try checkPlans(shp, tp, has_mtp, at);
            }
        }
    }
}

/// In-order mock copy queue executing copies only on wait so staging-buffer reuse races corrupt output.
const Mock = struct {
    const Cmd = union(enum) { copy: struct { dst: [*]u8, src: [*]const u8, len: usize }, signal: u1 };
    const Kind = enum { copy, signal, wait };

    stg: [2][]u8,
    cmds: []Cmd,
    head: usize = 0,
    tail: usize = 0,
    queued: [2]bool = .{ false, false },
    signalled: [2]bool = .{ false, false },
    signals: usize = 0,
    retired: usize = 0,
    both_in_flight: bool = false,
    calls: [3]usize = .{ 0, 0, 0 },
    fail: ?struct { kind: Kind, at: usize } = null,

    fn init(cap: usize) !Mock {
        const a = try pages.alloc(u8, cap);
        const b = try pages.alloc(u8, cap);
        return .{ .stg = .{ a, b }, .cmds = try pages.alloc(Cmd, 4096) };
    }

    fn deinit(m: *Mock) void {
        pages.free(m.stg[0]);
        pages.free(m.stg[1]);
        pages.free(m.cmds);
    }

    fn call(m: *Mock, kind: Kind) !void {
        const i = m.calls[@backingInt(kind)];
        m.calls[@backingInt(kind)] += 1;
        if (m.fail) |f| if (f.kind == kind and f.at == i) return error.Planted;
    }

    fn push(m: *Mock, c: Cmd) !void {
        if (m.tail - m.head == m.cmds.len) return error.MockQueueFull;
        m.cmds[m.tail % m.cmds.len] = c;
        m.tail += 1;
    }

    fn step(m: *Mock) void {
        switch (m.cmds[m.head % m.cmds.len]) {
            .copy => |c| @memcpy(c.dst[0..c.len], c.src[0..c.len]),
            .signal => |s| {
                m.queued[s] = false;
                m.signalled[s] = true;
            },
        }
        m.head += 1;
    }

    pub fn staging(m: *Mock, slot: u1) []u8 {
        return m.stg[slot];
    }

    pub fn copy(m: *Mock, dst: *anyopaque, src: *const anyopaque, len: usize) !void {
        try m.call(.copy);
        try m.push(.{ .copy = .{ .dst = @ptrCast(dst), .src = @ptrCast(src), .len = len } });
    }

    pub fn signal(m: *Mock, slot: u1) !void {
        try m.call(.signal);
        if (m.queued[slot] or m.signalled[slot]) return error.EventReusedBeforeReset;
        if (m.queued[slot ^ 1]) m.both_in_flight = true;
        try m.push(.{ .signal = slot });
        m.queued[slot] = true;
        m.signals += 1;
    }

    pub fn wait(m: *Mock, slot: u1) !void {
        try m.call(.wait);
        if (!m.queued[slot] and !m.signalled[slot]) return error.WaitWouldHang;
        while (!m.signalled[slot]) m.step();
    }

    pub fn reset(m: *Mock, slot: u1) !void {
        if (m.queued[slot]) return error.ResetInFlight;
        if (m.signalled[slot]) m.retired += 1;
        m.signalled[slot] = false;
    }

    pub fn drain(m: *Mock) !void {
        while (m.head < m.tail) m.step();
    }

    fn expectIdle(m: *const Mock) !void {
        try t.expectEqual(m.tail, m.head);
        try t.expectEqual([2]bool{ false, false }, m.queued);
        try t.expectEqual([2]bool{ false, false }, m.signalled);
    }
};

fn pattern(buf: []u8, seed: u64) void {
    var x = seed *% 0x9e3779b97f4a7c15 +% 1;
    const words = buf.len / 8;
    for (0..words) |i| {
        x +%= 0x9e3779b97f4a7c15;
        std.mem.writeInt(u64, buf[i * 8 ..][0..8], x ^ (x >> 29), .little);
    }
    for (buf[words * 8 ..], 0..) |*b, i| b.* = @truncate(seed +% i);
}

const Rig = struct {
    tp: usize,
    src: [2][]u8 = .{ &.{}, &.{} },
    dst: [2][]u8 = .{ &.{}, &.{} },
    slab: []u8 = &.{},
    save: [2]dma.RankPlan = .{ .{}, .{} },
    restore: [2]dma.RankPlan = .{ .{}, .{} },
    ports: [2]Mock = undefined,

    const gap = 64;

    fn init(sizes: []const []const usize, cap: usize) !Rig {
        var r: Rig = .{ .tp = sizes.len };
        var cur: hc.SlabCursor = .{};
        for (sizes, 0..) |list, rk| {
            var bytes: usize = gap;
            for (list) |len| bytes += std.mem.alignForward(usize, len, 64) + gap;
            r.src[rk] = try pages.alloc(u8, bytes);
            r.dst[rk] = try pages.alloc(u8, bytes);
            pattern(r.src[rk], rk + 1);
            @memcpy(r.dst[rk], r.src[rk]);
            var at: usize = 0;
            for (list, 0..) |len, i| {
                const slab_off = cur.take(len);
                r.save[rk].ops[i] = .{ .dev_ptr = &r.src[rk][at], .slab_off = slab_off, .len = len };
                r.restore[rk].ops[i] = .{ .dev_ptr = &r.dst[rk][at], .slab_off = slab_off, .len = len };
                @memset(r.dst[rk][at..][0..len], 0);
                at += std.mem.alignForward(usize, len, 64) + gap;
            }
            r.save[rk].n = list.len;
            r.restore[rk].n = list.len;
            r.ports[rk] = try Mock.init(cap);
        }
        r.slab = try pages.alloc(u8, cur.total());
        @memset(r.slab, 0x5a);
        return r;
    }

    fn deinit(r: *Rig) void {
        for (0..r.tp) |rk| {
            pages.free(r.src[rk]);
            pages.free(r.dst[rk]);
            r.ports[rk].deinit();
        }
        pages.free(r.slab);
    }

    fn run(r: *Rig, dir: dma.Direction) !void {
        const plans = if (dir == .save) &r.save else &r.restore;
        return dma.transfer(Mock, dir, r.ports[0..r.tp], plans[0..r.tp], r.slab);
    }

    fn roundTrip(r: *Rig) !void {
        try r.run(.save);
        var end: usize = 0;
        for (0..r.tp) |rk| {
            try r.ports[rk].expectIdle();
            for (r.save[rk].slice()) |op| {
                for (r.slab[end..op.slab_off]) |b| try t.expectEqual(@as(u8, 0x5a), b);
                const dev: [*]const u8 = @ptrCast(op.dev_ptr);
                try t.expect(std.mem.eql(u8, dev[0..op.len], r.slab[op.slab_off..][0..op.len]));
                end = op.slab_off + op.len;
            }
        }
        try r.run(.restore);
        for (0..r.tp) |rk| {
            try r.ports[rk].expectIdle();
            try t.expectEqual(r.ports[rk].signals, r.ports[rk].retired);
            try t.expect(std.mem.eql(u8, r.src[rk], r.dst[rk]));
        }
    }
};

test "host cache dma: round trip at staging boundaries, one and two ranks" {
    const a = [_]usize{ 0, 1, 63, 64, 65, 255, 256, 257, 512, 1000, 0, 4096, 7 };
    const b = [_]usize{ 300, 0, 192, 64, 5000, 1 };
    for ([_][]const []const usize{ &.{&a}, &.{ &a, &b }, &.{ &b, &.{} } }) |sizes| {
        var r = try Rig.init(sizes, 256);
        defer r.deinit();
        try r.roundTrip();
        try t.expect(r.ports[0].both_in_flight);
    }
}

test "host cache dma: more tensors than one save batch holds" {
    var sizes: [dma.max_rank_ops]usize = @splat(8);
    for ([_]usize{ 64 << 10, 4096 }) |cap| {
        var r = try Rig.init(&.{ &sizes, &sizes }, cap);
        defer r.deinit();
        try r.roundTrip();
    }
    comptime std.debug.assert(dma.max_rank_ops <= dma.max_pending);
}

test "host cache dma: round trip on 32 MiB staging with tensors under, at and over cap" {
    const m = 1 << 20;
    const a = [_]usize{ 1000, 5 * m + 3, 32 * m, 40 * m + 12345, 64, 0, 32 * m - 64, 4 * m };
    const b = [_]usize{ 40 * m + 1, 17, 32 * m, 9 * m };
    var r = try Rig.init(&.{ &a, &b }, 32 * m);
    defer r.deinit();
    try r.roundTrip();
    for (r.ports[0..2]) |p| try t.expect(p.both_in_flight);
}

test "host cache dma: failed rank joins, drains, and leaves no event signalled" {
    const a = [_]usize{ 100, 900, 64, 2000, 1, 700 };
    for ([_]dma.Direction{ .save, .restore }) |dir| {
        for ([_]Mock.Kind{ .copy, .signal, .wait }) |kind| {
            for ([_]usize{ 0, 1, 2, 5 }) |at| {
                for (0..2) |bad| {
                    var r = try Rig.init(&.{ &a, &a }, 256);
                    defer r.deinit();
                    r.ports[bad].fail = .{ .kind = kind, .at = at };
                    try t.expectError(error.Planted, r.run(dir));
                    for (r.ports[0..2]) |*p| try p.expectIdle();
                    r.ports[bad].fail = null;
                    try r.roundTrip();
                }
            }
        }
    }
}

test "host cache dma: split host copy" {
    for ([_]usize{ 0, 1, dma.split_min - 1, dma.split_min, dma.split_min + 4097, 3 * dma.split_min + 11 }) |len| {
        const src = try pages.alloc(u8, len + 1);
        defer pages.free(src);
        const dst = try pages.alloc(u8, len + 1);
        defer pages.free(dst);
        pattern(src, len);
        @memset(dst, 0);
        dma.hostCopy(dst[0..len], src[0..len]);
        try t.expect(std.mem.eql(u8, src[0..len], dst[0..len]));
        try t.expectEqual(@as(u8, 0), dst[len]);
    }
}

test "host cache dma: pipeChunkCap adapts chunk granularity to per-rank snapshot size" {
    const cap: usize = 32 << 20;
    try t.expectEqual(@as(usize, 8 << 20), dma.pipeChunkCap(46 << 20, cap));
    try t.expectEqual(@as(usize, 8 << 20), dma.pipeChunkCap(128 << 20, cap));
    try t.expectEqual(@as(usize, 16 << 20), dma.pipeChunkCap(208 << 20, cap));
    try t.expectEqual(@as(usize, 16 << 20), dma.pipeChunkCap(384 << 20, cap));
    try t.expectEqual(@as(usize, 32 << 20), dma.pipeChunkCap(711 << 20, cap));
    try t.expectEqual(@as(usize, 4 << 20), dma.pipeChunkCap(711 << 20, 4 << 20));
}

test "host cache dma: Level Zero entry points compile" {
    _ = &dma.saveFast;
    _ = &dma.restoreFast;
    _ = &hc.snapPipeline;
    _ = &hc.deinitStaging;
}
