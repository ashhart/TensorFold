//! Host API dispatch, ABI, refusal, and lifecycle tests for BulkChannel without a GPU or libibverbs.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const tp_group = @import("tp_group.zig");
const rank_scatter = @import("rank_scatter.zig");
const bulk = @import("roce_bulk.zig");
const BulkChannel = bulk.BulkChannel;
const BulkLayout = bulk.BulkLayout;
const BulkRegion = bulk.BulkRegion;
const MoeCombineParams = bulk.MoeCombineParams;
const PiecePlan = bulk.PiecePlan;
const t = std.testing;

const Seen = struct {
    var calls: usize = 0;
    var f: usize = 0;
    var grid: u32 = 0;
    var block: u32 = 0;
    var region: BulkRegion = std.mem.zeroes(BulkRegion);
    var region_idx: usize = 0;
    var combine: MoeCombineParams = std.mem.zeroes(MoeCombineParams);
    var got_combine: bool = false;

    fn reset(reg_arg_index: usize, expect_combine: bool) void {
        calls = 0;
        f = 0;
        grid = 0;
        block = 0;
        region = std.mem.zeroes(BulkRegion);
        region_idx = reg_arg_index;
        combine = std.mem.zeroes(MoeCombineParams);
        got_combine = expect_combine;
    }

    fn launch(
        fun: abi.Function,
        gx: c_uint,
        _: c_uint,
        _: c_uint,
        bx: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: abi.Stream,
        argv: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        calls += 1;
        f = @intFromPtr(fun);
        grid = gx;
        block = bx;
        const p = argv.?[region_idx].?;
        region = @as(*align(1) const BulkRegion, @ptrCast(p)).*;
        if (got_combine) {
            combine = @as(*align(1) const MoeCombineParams, @ptrCast(argv.?[0].?)).*;
        }
        return abi.success;
    }
};

fn fakeChannel(d: *Driver, region_mem: []align(4096) u8, rank: u8, world: u8, slot_bytes: usize) BulkChannel {
    const layout = BulkLayout.of(slot_bytes, world);
    @memset(region_mem, 0);
    return .{
        .gpa = t.allocator,
        .d = d,
        .lib = undefined,
        .api = undefined,
        .rank = rank,
        .world = world,
        .layout = layout,
        .region = .{ .d = d, .bytes = region_mem[0..layout.total] },
        .region_dev = 0x2000_0000,
        .counters = .{ .d = d, .ptr = 0x3000_0000, .len = 256 },
        .module = undefined,
        .f_all_gather = .{ .d = d, .handle = @ptrFromInt(11) },
        .f_reduce_scatter = .{ .d = d, .handle = @ptrFromInt(12) },
        .f_all_to_all = .{ .d = d, .handle = @ptrFromInt(13) },
        .f_moe_combine_rs = .{ .d = d, .handle = @ptrFromInt(14) },
        .plan = .{ .stripes = 2 },
        .running = .init(true),
    };
}

test "BulkChannel API dispatch passes exact ABI structs, grids, and skips empty calls" {
    try t.expectEqual(@as(usize, 72), @sizeOf(BulkRegion));
    try t.expectEqual(@as(usize, 96), @sizeOf(MoeCombineParams));
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    const layout = BulkLayout.of(65536, 4);
    const backing = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), layout.total);
    defer t.allocator.free(backing);
    var ch = fakeChannel(&d, backing, 2, 4, 65536);

    // Zero-size requests are strict no-ops.
    Seen.reset(3, false);
    try ch.allGatherBulk(null, 0x1000, 0x2000, 0);
    try ch.reduceScatterF32(null, 0x1000, 0x2000, 0, 128, false);
    try ch.reduceScatterF32(null, 0x1000, 0x2000, 16, 0, true);
    try ch.allToAllU8(null, 0x1000, 0x2000, 0, 64);
    try ch.allToAllU8(null, 0x1000, 0x2000, 16, 0);
    try ch.moeCombineReduceScatter(null, std.mem.zeroes(MoeCombineParams));
    try t.expectEqual(@as(usize, 0), Seen.calls);
    try t.expectEqual(@as(u64, 0), ch.ops);

    // 1. allGatherBulk
    Seen.reset(3, false);
    try ch.allGatherBulk(null, 0x1000, 0x2000, 131072);
    const ag_plan = PiecePlan.of(131072, layout.slot_bytes);
    try t.expectEqual(@as(usize, 11), Seen.f);
    try t.expectEqual(ag_plan.grid, Seen.grid);
    try t.expectEqual(@as(u32, 512), Seen.block);
    try t.expectEqual(@as(u64, 0x2000_0000 + layout.ctrl), Seen.region.ctrl);
    try t.expectEqual(@as(u64, 0x3000_0000), Seen.region.counters);
    try t.expectEqual(@as(i32, 2), Seen.region.rank);
    try t.expectEqual(@as(i32, 4), Seen.region.world);
    try t.expectEqual(@as(i32, 2), Seen.region.stripes);
    try t.expectEqual(ag_plan.klass, Seen.region.klass);

    // 2. reduceScatterF32
    Seen.reset(5, false);
    try ch.reduceScatterF32(null, 0x4000, 0x5000, 33, 512, true);
    try t.expectEqual(@as(usize, 12), Seen.f);
    try t.expectEqual(PiecePlan.of(9 * 512 * 4, (layout.slot_bytes / 16) * 16).grid, Seen.grid);

    // 3. allToAllU8
    Seen.reset(4, false);
    try ch.allToAllU8(null, 0x6000, 0x7000, 17, 2048);
    try t.expectEqual(@as(usize, 13), Seen.f);
    try t.expectEqual(PiecePlan.of(5 * 2048, layout.slot_bytes).grid, Seen.grid);

    // 4. moeCombineReduceScatter
    const mp: MoeCombineParams = .{
        .dout = 0x8000,
        .wts = 0xa000,
        .order = 0xb000,
        .shout = 0x9000,
        .out = 0xc000,
        .rows = 16,
        .col0 = 256,
        .cols = 512,
        .dout_stride = 4096,
        .shout_stride = 4096,
        .out_stride = 512,
        .topk = 8,
        .out_bf16 = 1,
    };
    Seen.reset(1, true);
    try ch.moeCombineReduceScatter(null, mp);
    try t.expectEqual(@as(usize, 14), Seen.f);
    try t.expectEqual(mp.dout, Seen.combine.dout);
    try t.expectEqual(mp.col0, Seen.combine.col0);
    try t.expectEqual(mp.out_stride, Seen.combine.out_stride);
    try t.expectEqual(@as(u64, 4), ch.ops);
}

test "BulkChannel refuses unsupported world sizes and propagates abort or proxy failure" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    const s: Stream = .{ .d = &d, .handle = null };
    for ([_]usize{ 0, 1, bulk.max_world + 1 }) |bad_world| {
        const g: tp_group.Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = bad_world };
        try t.expectError(error.PeerRefused, BulkChannel.init(t.allocator, t.io, &d, &g, s, bulk.default_slot_bytes));
    }

    const layout = BulkLayout.of(65536, 2);
    const backing = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), layout.total);
    defer t.allocator.free(backing);
    var ch = fakeChannel(&d, backing, 0, 2, 65536);
    ch.running.store(true, .release);
    try ch.check();

    // Abort clears running and sets c_abort in the shared control page.
    ch.abort();
    try t.expect(!ch.running.load(.acquire));
    const ctrl: [*]u32 = @ptrCast(@alignCast(ch.region.bytes.ptr + layout.ctrl));
    try t.expectEqual(@as(u32, 1), ctrl[6]);

    // Proxy or device error surfaces via check() and blocks further collective launches.
    ch.failed.store(true, .release);
    try t.expectError(error.ProxyFailed, ch.check());
    Seen.reset(3, false);
    try t.expectError(error.ProxyFailed, ch.allGatherBulk(null, 0x1000, 0x2000, 4096));
    try t.expectEqual(@as(usize, 0), Seen.calls);
}

const Fault = enum { abort, stopped, device_error, proxy_error };

/// Every collective with nonempty work; each returns the error its dispatch gave, or null when it launched.
fn dispatchAll(ch: *BulkChannel) [4]?anyerror {
    var got: [4]?anyerror = @splat(null);
    Seen.region_idx = 3;
    ch.allGatherBulk(null, 0x1000, 0x2000, 4096) catch |e| {
        got[0] = e;
    };
    Seen.region_idx = 5;
    ch.reduceScatterF32(null, 0x1000, 0x2000, 8, 64, false) catch |e| {
        got[1] = e;
    };
    Seen.region_idx = 4;
    ch.allToAllU8(null, 0x1000, 0x2000, 8, 64) catch |e| {
        got[2] = e;
    };
    const mp: MoeCombineParams = .{
        .dout = 0x8000,
        .out = 0xc000,
        .rows = 8,
        .cols = 64,
        .dout_stride = 64,
        .out_stride = 64,
        .topk = 2,
    };
    Seen.region_idx = 1;
    Seen.got_combine = true;
    ch.moeCombineReduceScatter(null, mp) catch |e| {
        got[3] = e;
    };
    return got;
}

test "BulkChannel fails closed after an abort, a stopped proxy, a device or a proxy error: nothing launches" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    const layout = BulkLayout.of(65536, 2);
    const backing = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), layout.total);
    defer t.allocator.free(backing);

    var healthy = fakeChannel(&d, backing, 0, 2, 65536);
    Seen.reset(3, false);
    for (dispatchAll(&healthy)) |e| try t.expectEqual(@as(?anyerror, null), e);
    try t.expectEqual(@as(usize, 4), Seen.calls);

    for ([_]Fault{ .abort, .stopped, .device_error, .proxy_error }) |fault| {
        var ch = fakeChannel(&d, backing, 0, 2, 65536);
        const ctrl: [*]u32 = @ptrCast(@alignCast(ch.region.bytes.ptr + layout.ctrl));
        switch (fault) {
            .abort => ch.abort(),
            .stopped => ch.running.store(false, .release),
            .device_error => ctrl[bulk.c_error] = 9,
            .proxy_error => ctrl[bulk.c_proxy_err] = 1,
        }
        const want: anyerror = switch (fault) {
            .abort, .stopped => error.ChannelAborted,
            .device_error, .proxy_error => error.ProxyFailed,
        };
        Seen.reset(3, false);
        for (dispatchAll(&ch)) |e| try t.expectEqual(@as(?anyerror, want), e);
        try ch.allGatherBulk(null, 0x1000, 0x2000, 0);
        try t.expectEqual(@as(usize, 0), Seen.calls);
        try t.expectEqual(@as(u64, 0), ch.ops);
        // an error, once seen, stays: clearing the control word does not revive the channel
        ctrl[bulk.c_error] = 0;
        ctrl[bulk.c_proxy_err] = 0;
        const again = ch.allGatherBulk(null, 0x1000, 0x2000, 4096);
        if (want == error.ProxyFailed) try t.expectError(error.ProxyFailed, again);
        try t.expectEqual(@as(usize, 0), Seen.calls);
    }
}

fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn bf16Val(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "BulkLayout, piece splitting and balanced dual-HCA 50/50 split across worlds 2, 3, 4 and 8" {
    for ([_]usize{ 2, 3, 4, 8 }) |w| {
        const l = BulkLayout.of(bulk.default_slot_bytes, w);
        try t.expect(l.recv == 0 and l.peers == w - 1 and l.flags % 4096 == 0 and l.acks % 4096 == 0 and l.send % 4096 == 0 and l.ctrl % 4096 == 0);
        for (0..bulk.slots) |s| for (0..l.peers) |p| {
            try t.expect(l.recvAt(s, p) + l.slot_bytes <= l.flags and l.sendAt(s, p) + l.slot_bytes <= l.ctrl);
            try t.expect(l.ackAt(p) + bulk.flag_stride <= l.send and l.flagAt(s, p, bulk.max_hcas - 1, bulk.max_hcas) + bulk.flag_stride <= l.acks);
        };
        for ([_]bulk.CollectiveKind{ .all_gather, .reduce_scatter, .all_to_all, .moe_combine_rs }) |kind| for (0..w) |r| {
            const bal = bulk.accountDirectSwitch(kind, w, r, 2, 64 << 10, 64 * w, 4096);
            try t.expectEqual(@as(u64, 0), bal.relay_bytes);
            try t.expectEqual(bal.bytes[0], bal.bytes[1]);
            try t.expectEqual(bal.direct_bytes, bal.bytes[0] + bal.bytes[1]);
            if (w == 4 and kind != .all_gather) try t.expectEqual(@as(u64, 3 * (64 * 4096) / 2), bal.bytes[0]);
        };
    }
    try t.expectEqual(@as(usize, 16), PiecePlan.of(8 << 20, bulk.default_slot_bytes).pieces);
    try t.expectEqual([2]bulk.Stripe{ .{ .offset = 0, .len = 7 }, .{ .offset = 7, .len = 6 } }, bulk.splitBalanced(13, 2, 0, 0));
    try t.expectEqual([2]bulk.Stripe{ .{ .offset = 0, .len = 6 }, .{ .offset = 6, .len = 7 } }, bulk.splitBalanced(13, 2, 1, 0));
}

test "deterministic rank_fold FP32 reduce-scatter and fused moe_combine_rs match whole-tensor references bit-for-bit" {
    const gpa = t.allocator;
    const S = struct {
        const w = 4;
        const rows = 13;
        const full_d = 48;
        const col0 = 12;
        const cols = 24;
        const topk = 4;
        fn term(dout: []const u16, shout: []const u16, wts: []const f32, r: usize, row: usize, c: usize) f32 {
            var acc: f32 = 0.0;
            for (0..topk) |k| acc = @mulAdd(f32, wts[(r * rows + row) * topk + k], bf16Val(dout[((r * rows + row) * topk + k) * full_d + col0 + c]), acc);
            const huge: f32 = if (r == 0) 1.0e7 else if (r == 1) -1.0e7 else 0.0;
            return (acc + bf16Val(shout[(r * rows + row) * full_d + col0 + c])) + huge;
        }
    };
    const dout = try gpa.alloc(u16, S.w * S.rows * S.topk * S.full_d);
    defer gpa.free(dout);
    const shout = try gpa.alloc(u16, S.w * S.rows * S.full_d);
    defer gpa.free(shout);
    const wts = try gpa.alloc(f32, S.w * S.rows * S.topk);
    defer gpa.free(wts);
    var rng = std.Random.DefaultPrng.init(0x5eed_cafe);
    for (dout) |*x| x.* = bf16Bits((rng.random().float(f32) - 0.5) * 4.0);
    for (shout) |*x| x.* = bf16Bits((rng.random().float(f32) - 0.5) * 2.0);
    for (wts) |*x| x.* = rng.random().float(f32);
    const sep = try gpa.alloc(f32, S.w * S.rows * S.cols);
    defer gpa.free(sep);
    for (0..S.w) |r| for (0..S.rows) |row| for (0..S.cols) |c| {
        sep[(r * S.rows + row) * S.cols + c] = S.term(dout, shout, wts, r, row, c);
    };
    var order_matters = false;
    for (0..S.w) |me| {
        const sh = rank_scatter.share(S.rows, S.w, me);
        for (sh[0]..sh[1]) |row| for (0..S.cols) |c| {
            var ref_sum = sep[row * S.cols + c];
            var fused_sum = S.term(dout, shout, wts, 0, row, c);
            for (1..S.w) |r| {
                ref_sum += sep[(r * S.rows + row) * S.cols + c];
                fused_sum += S.term(dout, shout, wts, r, row, c);
            }
            var rev = sep[((S.w - 1) * S.rows + row) * S.cols + c];
            var rr: usize = S.w - 1;
            while (rr > 0) : (rr -= 1) rev += sep[((rr - 1) * S.rows + row) * S.cols + c];
            if (@as(u32, @bitCast(ref_sum)) != @as(u32, @bitCast(rev))) order_matters = true;
            try t.expectEqual(@as(u32, @bitCast(ref_sum)), @as(u32, @bitCast(fused_sum)));
            try t.expectEqual(bf16Bits(ref_sum), bf16Bits(fused_sum));
        };
    }
    try t.expect(order_matters);
}

fn shapeChannel(d: *Driver, backing: []align(4096) u8) BulkChannel {
    d.api.cuLaunchKernel = Seen.launch;
    Seen.reset(3, false);
    return fakeChannel(d, backing, 1, 4, 65536);
}

test "BulkChannel refuses shapes whose extents overflow the host or the kernels' int64 indexing before any launch" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    const backing = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), BulkLayout.of(65536, 4).total);
    defer t.allocator.free(backing);
    var ch = shapeChannel(&d, backing);
    const max: usize = std.math.maxInt(usize);
    const i64_max: usize = std.math.maxInt(i64);
    try t.expectError(error.InvalidShape, ch.allGatherBulk(null, 0x1000, 0x2000, max));
    try t.expectError(error.InvalidShape, ch.allGatherBulk(null, 0x1000, 0x2000, i64_max / 4 + 1));
    try t.expectError(error.InvalidShape, ch.reduceScatterF32(null, 0x1000, 0x2000, max, 16, false));
    try t.expectError(error.InvalidShape, ch.reduceScatterF32(null, 0x1000, 0x2000, 1 << 40, 1 << 21, true));
    try t.expectError(error.InvalidShape, ch.allToAllU8(null, 0x1000, 0x2000, max, 8));
    try t.expectError(error.InvalidShape, ch.allToAllU8(null, 0x1000, 0x2000, 1 << 32, 1 << 31));
    try t.expectError(error.InvalidShape, ch.allToAllU8(null, 0x1000, 0x2000, 5, i64_max / 5));
    const mp: MoeCombineParams = .{ .dout = 0x8000, .out = 0xc000, .rows = std.math.maxInt(i64), .cols = 512, .dout_stride = 4096, .out_stride = 512, .topk = 8 };
    try t.expectError(error.InvalidShape, ch.moeCombineReduceScatter(null, mp));
    try t.expectEqual(@as(usize, 0), Seen.calls);
    try t.expectEqual(@as(u64, 0), ch.ops);
    // The largest extents that still fit launch unchanged.
    try ch.allGatherBulk(null, 0x1000, 0x2000, i64_max / 4);
    try ch.allToAllU8(null, 0x1000, 0x2000, 1 << 20, 1 << 20);
    try ch.reduceScatterF32(null, 0x1000, 0x2000, 1 << 20, 1 << 20, false);
    try t.expectEqual(@as(usize, 3), Seen.calls);
}

test "BulkChannel refuses MoE combine params that address outside their rows before any launch" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    const backing = try t.allocator.alignedAlloc(u8, .fromByteUnits(4096), BulkLayout.of(65536, 4).total);
    defer t.allocator.free(backing);
    var ch = shapeChannel(&d, backing);
    const ok: MoeCombineParams = .{ .dout = 0x8000, .wts = 0xa000, .order = 0xb000, .shout = 0x9000, .out = 0xc000, .rows = 16, .col0 = 256, .cols = 512, .dout_stride = 768, .shout_stride = 768, .out_stride = 512, .topk = 8 };
    const Bad = struct { field: []const u8, value: i64 };
    const bad = [_]Bad{
        .{ .field = "dout", .value = 0 },          .{ .field = "out", .value = 0 },
        .{ .field = "col0", .value = -1 },         .{ .field = "col0", .value = 257 },
        .{ .field = "dout_stride", .value = 767 }, .{ .field = "shout_stride", .value = 767 },
        .{ .field = "out_stride", .value = 511 },  .{ .field = "topk", .value = -1 },
    };
    for (bad) |b| {
        var mp = ok;
        inline for (@typeInfo(MoeCombineParams).@"struct".field_names) |name| if (std.mem.eql(u8, name, b.field)) {
            @field(mp, name) = @intCast(b.value);
        };
        Seen.reset(1, true);
        try t.expectError(error.InvalidShape, ch.moeCombineReduceScatter(null, mp));
        try t.expectEqual(@as(usize, 0), Seen.calls);
    }
    // A missing shared-expert tensor needs no stride; valid params launch byte-for-byte.
    var no_shout = ok;
    no_shout.shout = 0;
    no_shout.shout_stride = 0;
    for ([_]MoeCombineParams{ ok, no_shout }) |mp| {
        Seen.reset(1, true);
        try ch.moeCombineReduceScatter(null, mp);
        try t.expectEqual(@as(usize, 1), Seen.calls);
        try t.expect(std.mem.eql(u8, std.mem.asBytes(&mp), std.mem.asBytes(&Seen.combine)));
    }
}
