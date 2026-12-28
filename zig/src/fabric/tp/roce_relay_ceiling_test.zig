//! Actual hybrid routing through a deferred fake ring and an independent rank-ordered NCCL byte oracle.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("hybrid.zig");
const Roce = @import("roce_multi.zig").Roce;
const Nccl = @import("nccl.zig").Nccl;
const fixture = @import("roce_relay_fixture.zig");
const consumers = @import("roce_relay_collectives.zig");
const t = std.testing;

const Fake = struct {
    var h: *fixture.Harness = undefined;
    var rank: u32 = 0;
    var seq: u32 = 0;
    var wires: usize = 0;
    var nccls: usize = 0;
    var max_op_bytes: usize = 0;
    var source: []u8 = undefined;
    const Args = extern struct {
        src: u64,
        dst: u64,
        send: u64,
        recv: u64,
        flags: u64,
        ctrl: u64,
        state: u64,
        n: u64,
        slot_bytes: u64,
        timeout_ns: u64,
        rank: u32,
        mode: u32,
        n_hca: u32,
        opts: u32,
        lens: u64,
        chunk: u64,
        world: u32,
        _pad: u32,
    };
    fn oracle(out: []u8, n: usize) void {
        for (0..4) |r| for (0..n / 4) |i|
            std.mem.writeInt(u32, out[r * n + i * 4 ..][0..4], fixture.pattern(seq, @intCast(r), @intCast(i)), .little);
    }
    fn nccl(src: u64, dst: u64, n: usize, _: cuda.nccl.DataType, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        if (src != @intFromPtr(source.ptr)) return 1;
        nccls += 1;
        const out: [*]u8 = @ptrFromInt(dst);
        oracle(out[0 .. 4 * n], n);
        return 0;
    }
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const a: *const Args = @ptrCast(@alignCast(args.?[0].?));
        if (a.src != @intFromPtr(source.ptr)) return 1;
        if (a.lens != 0) {
            if (runVar(a) catch return 1) wires += 1;
            return 0;
        }
        run(a.dst, @intCast(a.n)) catch return 1;
        wires += 1;
        return 0;
    }
    fn run(dst: u64, n: u32) !void {
        for (0..4) |r| try h.stage(@intCast(r), seq, n);
        const at = h.fabric.layout.sendAt(seq & 1);
        try t.expectEqualSlices(u8, source[0..n], h.fabric.regions[rank][at..][0..n]);
        var done: [4]bool = @splat(false);
        var rounds: u32 = 0;
        while (!std.mem.allEqual(bool, &done, true)) : (rounds += 1) {
            if (rounds > 128) return error.Stalled;
            for (0..4) |r| {
                try h.tick(true, @intCast(r));
                if (!done[r] and h.ready(@intCast(r), seq)) {
                    if (r == rank) {
                        const out: [*]u8 = @ptrFromInt(dst);
                        try consumers.consume(h.fabric.regions[r], h.fabric.layout, @intCast(r), seq, n, .gather, out[0 .. 4 * n]);
                    }
                    try h.check(@intCast(r), seq);
                    done[r] = true;
                }
            }
        }
    }
    fn runVar(a: *const Args) !bool {
        const ls: *const [4]u32 = @ptrFromInt(a.lens);
        const off: usize = @intCast(a.chunk);
        const stride: usize = @intCast(a.n);
        const slot: usize = @intCast(a.slot_bytes);
        var parts: [4]usize = @splat(0);
        var empty = true;
        for (0..4) |r| {
            parts[r] = @min(ls[r] -| off, slot);
            if (parts[r] > 0) empty = false;
        }
        if (off > 0 and empty) return false;
        seq += 1;
        for (0..4) |r| {
            const padded = @max(16, std.mem.alignForward(usize, parts[r], 16));
            if (padded > max_op_bytes) max_op_bytes = padded;
            try h.stage(@intCast(r), seq, @intCast(padded));
        }
        const send_at = h.fabric.layout.sendAt(seq & 1);
        if (parts[rank] > 0) try t.expectEqualSlices(u8, source[off..][0..parts[rank]], h.fabric.regions[rank][send_at..][0..parts[rank]]);
        var done: [4]bool = @splat(false);
        var rounds: u32 = 0;
        while (!std.mem.allEqual(bool, &done, true)) : (rounds += 1) {
            if (rounds > 128) return error.Stalled;
            for (0..4) |r| {
                try h.tick(true, @intCast(r));
                if (!done[r] and h.ready(@intCast(r), seq)) {
                    if (r == rank) {
                        const out: [*]u8 = @ptrFromInt(a.dst);
                        for (0..4) |src| if (parts[src] > 0) {
                            const at = if (src == rank) send_at else h.fabric.layout.recvAt(@intCast(src), seq & 1);
                            @memcpy(out[src * stride + off ..][0..parts[src]], h.fabric.regions[r][at..][0..parts[src]]);
                        };
                    }
                    try h.check(@intCast(r), seq);
                    done[r] = true;
                }
            }
        }
        return true;
    }
};

test "relay ceiling: hybrid changes paths at the ceiling and both return every byte unchanged" {
    var h: fixture.Harness = undefined;
    try h.init(256 * 1024);
    defer h.deinit();
    Fake.h = &h;
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    var lib: cuda.nccl.Library = undefined;
    lib.api.ncclAllGather = Fake.nccl;
    const a = t.allocator;
    const source = try a.alloc(u8, 256 * 1024);
    defer a.free(source);
    Fake.source = source;
    const result = try a.alloc(u8, 4 * source.len);
    defer a.free(result);
    const want = try a.alloc(u8, result.len);
    defer a.free(want);
    var seq: u32 = 0;
    for (0..4) |rank| for ([_]usize{ 65520, 65536, 65552, 128 * 1024, 256 * 1024 }) |n| {
        seq += 1;
        Fake.rank = @intCast(rank);
        Fake.seq = seq;
        Fake.wires = 0;
        Fake.nccls = 0;
        for (0..n / 4) |i| std.mem.writeInt(u32, source[i * 4 ..][0..4], fixture.pattern(seq, @intCast(rank), @intCast(i)), .little);
        Fake.oracle(want[0 .. 4 * n], n);
        var nccl: Nccl = .{ .d = &d, .lib = &lib, .comm = null, .me = @intCast(rank), .size = 4, .scratch = undefined, .stream = undefined };
        var r: Roce = .{ .me = @intCast(rank), .world = 4, .relay = true, .layout = h.fabric.layout, .slot_bytes = source.len, .timeout_ns = 1000, .region = h.fabric.regions[rank], .mapping = h.fabric.regions[rank], .wire = .{ .verbs = h.fabric.wires[rank] }, .cpu = null, .d = &d, .dev = 0x3000, .state = .{ .d = &d, .ptr = 0x4000, .len = 16 }, .func = .{ .d = &d, .handle = @ptrFromInt(1) }, .chunk_abi = true };
        var route: tp.Hybrid = .{ .small = .{ .roce_multi = &r }, .nccl = &nccl, .max_bytes = source.len, .chunked_bytes = 1 << 20 };
        try route.iface().allGather(@intFromPtr(source.ptr), @intFromPtr(result.ptr), n, .u8, null);
        try t.expectEqualSlices(u8, want[0 .. 4 * n], result[0 .. 4 * n]);
        try t.expectEqual(@as(usize, @intFromBool(n <= 65536)), Fake.wires);
        try t.expectEqual(@as(usize, @intFromBool(n > 65536)), Fake.nccls);
        if (n > 65536) {
            try t.expect(!route.iface().varFits(n));
            r.relay_max_bytes = source.len;
            try route.iface().allGather(@intFromPtr(source.ptr), @intFromPtr(result.ptr), n, .u8, null);
            try t.expectEqualSlices(u8, want[0 .. 4 * n], result[0 .. 4 * n]);
        }
        route.max_bytes = 0;
        try route.iface().allGather(@intFromPtr(source.ptr), @intFromPtr(result.ptr), n, .u8, null);
        try t.expectEqualSlices(u8, want[0 .. 4 * n], result[0 .. 4 * n]);
        route.max_bytes = source.len;
        r.relay_max_bytes = 128 * 1024;
        try t.expect(r.fits(128 * 1024));
        try t.expect(!r.fits(128 * 1024 + 16));
        r.relay = false;
        try t.expect(r.fits(n));
        try t.expect(route.iface().varFits(source.len + 16));
        r.relay = true;
        r.relay_max_bytes = 64 * 1024;
        try t.expect(!route.iface().varFits(source.len + 16));
        r.relay_max_bytes = source.len;
        try t.expect(route.iface().varFits(source.len + 16));
    };
}

test "relay ceiling: chunked allGatherV past the ceiling moves exact bytes per op and falls back to NCCL when unsuited" {
    const slot: usize = 64 * 1024;
    const stride: usize = 3 * slot;
    var h: fixture.Harness = undefined;
    try h.init(slot);
    defer h.deinit();
    Fake.h = &h;
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    var lib: cuda.nccl.Library = undefined;
    lib.api.ncclAllGather = Fake.nccl;
    const a = t.allocator;
    const source = try a.alloc(u8, stride);
    defer a.free(source);
    Fake.source = source;
    const result = try a.alloc(u8, 4 * stride);
    defer a.free(result);
    const want = try a.alloc(u8, 4 * stride);
    defer a.free(want);
    const cases = [_]struct { lens: [4]u32, ops: usize }{
        .{ .lens = .{ 0, 16, slot + 32, stride }, .ops = 3 },
        .{ .lens = .{ 0, 16, slot + 32, 2 * slot - 16 }, .ops = 2 },
    };
    var seq: u32 = 0;
    var nccl_seq: u32 = 1000;
    for (0..4) |rank| {
        var nccl: Nccl = .{ .d = &d, .lib = &lib, .comm = null, .me = @intCast(rank), .size = 4, .scratch = undefined, .stream = undefined };
        var r: Roce = .{ .me = @intCast(rank), .world = 4, .relay = true, .relay_max_bytes = slot, .layout = h.fabric.layout, .slot_bytes = slot, .timeout_ns = 1000, .region = h.fabric.regions[rank], .mapping = h.fabric.regions[rank], .wire = .{ .verbs = h.fabric.wires[rank] }, .cpu = null, .d = &d, .dev = 0x3000, .state = .{ .d = &d, .ptr = 0x4000, .len = 16 }, .func = .{ .d = &d, .handle = @ptrFromInt(1) }, .chunk_abi = true };
        var route: tp.Hybrid = .{ .small = .{ .roce_multi = &r }, .nccl = &nccl, .max_bytes = slot, .chunked_bytes = 4 * slot };
        try t.expect(route.iface().varFits(stride));
        for (cases) |c| {
            @memset(result, 0xa5);
            @memset(source, 0);
            for (0..c.ops) |chunk| {
                const off = chunk * slot;
                const op_seq = seq + @as(u32, @intCast(chunk)) + 1;
                const mine = @min(c.lens[rank] -| off, slot);
                for (0..mine / 4) |i| std.mem.writeInt(u32, source[off + i * 4 ..][0..4], fixture.pattern(op_seq, @intCast(rank), @intCast(i)), .little);
                for (0..4) |src| {
                    const part = @min(c.lens[src] -| off, slot);
                    for (0..part / 4) |i| std.mem.writeInt(u32, want[src * stride + off + i * 4 ..][0..4], fixture.pattern(op_seq, @intCast(src), @intCast(i)), .little);
                }
            }
            Fake.rank = @intCast(rank);
            Fake.seq = seq;
            Fake.wires = 0;
            Fake.nccls = 0;
            Fake.max_op_bytes = 0;
            try route.iface().allGatherV(@intFromPtr(source.ptr), @intFromPtr(result.ptr), stride, @intFromPtr(&c.lens), .u8, null);
            seq = Fake.seq;
            try t.expectEqual(c.ops, Fake.wires);
            try t.expectEqual(@as(usize, 0), Fake.nccls);
            try t.expect(Fake.max_op_bytes <= r.relay_max_bytes);
            for (0..4) |src| {
                const n = c.lens[src];
                try t.expectEqualSlices(u8, want[src * stride ..][0..n], result[src * stride ..][0..n]);
                for (result[src * stride + n .. (src + 1) * stride]) |b| try t.expectEqual(@as(u8, 0xa5), b);
            }
        }
        // Fallback to NCCL when slot_bytes exceeds relay_max_bytes or stride exceeds chunked_bytes.
        for ([_][2]usize{ .{ slot / 2, 4 * slot }, .{ slot, 2 * slot } }) |limits| {
            r.relay_max_bytes = limits[0];
            route.chunked_bytes = limits[1];
            try t.expect(!route.iface().varFits(stride));
            nccl_seq += 1;
            Fake.rank = @intCast(rank);
            Fake.seq = nccl_seq;
            Fake.wires = 0;
            Fake.nccls = 0;
            for (0..stride / 4) |i| std.mem.writeInt(u32, source[i * 4 ..][0..4], fixture.pattern(nccl_seq, @intCast(rank), @intCast(i)), .little);
            Fake.oracle(want[0 .. 4 * stride], stride);
            try route.iface().allGatherV(@intFromPtr(source.ptr), @intFromPtr(result.ptr), stride, @intFromPtr(&cases[0].lens), .u8, null);
            try t.expectEqual(@as(usize, 0), Fake.wires);
            try t.expectEqual(@as(usize, 1), Fake.nccls);
            try t.expectEqualSlices(u8, want[0 .. 4 * stride], result[0 .. 4 * stride]);
        }
    }
}
