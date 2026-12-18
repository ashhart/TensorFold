//! Host device-state regressions for shadow-slot draft trees: fork failure, grammar isolation, and byte equality.
const std = @import("std");
const cuda = @import("cuda");
const kv = @import("kv");
const fwd = @import("forward.zig");
const slots = @import("slots.zig");
const kvs = @import("cuda_kv.zig");
const batch = @import("batch.zig");
const target_mod = @import("target.zig");
const batch_tree = @import("batch_tree.zig");
const gg = @import("grammar_gpu.zig");
const mock = @import("load_mock.zig");
const run = @import("run.zig");
const iface = @import("draft/iface.zig");

const ByteDriver = struct {
    var fail_on_copy: usize = 0;
    var copy_count: usize = 0;

    fn move(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        copy_count += 1;
        if (fail_on_copy != 0 and copy_count == fail_on_copy) return cuda.abi.error_not_ready;
        @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
        return 0;
    }
};

const DevMem = struct {
    kv_pages: [32][64]u8 align(16) = @splat(@splat(0)),
    rings: [4][128]u8 align(16) = @splat(@splat(0)),
    carries: [4][64]u8 align(16) = @splat(@splat(0)),
};

fn initFixture(a: std.mem.Allocator, n_pool_pages: u32, d: *cuda.Driver, runner: *run.Runner, cfg: *const @import("config.zig").Config, widths: *const @import("block.zig").Widths, f: *fwd.Forward, k: *kvs.Kv, poolslots: *[4]*kv.sessions.Slot, dev: *DevMem) !*slots.SlotSet {
    d.* = mock.init();
    ByteDriver.fail_on_copy = 0;
    ByteDriver.copy_count = 0;
    d.api.cuMemcpyDtoDAsync_v2 = ByteDriver.move;
    runner.* = .{ .gpa = a, .d = d, .stream = .{ .d = d, .handle = null }, .kernels = undefined, .triton = undefined, .weights = undefined };
    f.* = fwd.Forward.init(a, cfg, widths, .{}, runner, undefined);
    const fams = [_]kv.sessions.Family{.{ .name = "kv", .ratio = 1, .row_bytes = 4 }};
    k.* = undefined;
    k.pool = try kv.sessions.Pool.init(a, .{ .families = &fams, .page = 16 }, n_pool_pages * 16, 1, 0);
    for (poolslots) |*ps| ps.* = try k.pool.newSlot(256);
    k.slots = poolslots;
    k.dev = undefined;
    k.dev.pool = &k.pool;
    k.dev.slots = 4;
    k.dev.compute = runner.stream;
    k.dev.tensors = try a.alloc(cuda.DeviceBuffer, 1);
    k.dev.tensors[0] = .{ .d = d, .ptr = @intFromPtr(&dev.kv_pages), .len = @sizeOf(@TypeOf(dev.kv_pages)) };
    f.kv = k;
    const ss = try slots.SlotSet.init(a, f, 4);
    try ss.roles.put(a, "s.L0.swa.v", .{ .base = @intFromPtr(&dev.rings), .bytes = @sizeOf(@TypeOf(dev.rings[0])) });
    try ss.roles.put(a, "s.L0.carry", .{ .base = @intFromPtr(&dev.carries), .bytes = @sizeOf(@TypeOf(dev.carries[0])) });
    return ss;
}

fn makeBatch(a: std.mem.Allocator, f: *fwd.Forward, ss: *slots.SlotSet) !batch.Batch {
    var b: batch.Batch = undefined;
    b.gpa = a;
    b.f = f;
    b.ss = ss;
    b.cap = 64;
    b.pend = try a.alloc(@TypeOf(b.pend[0]), 4);
    @memset(b.pend, null);
    b.sess = null;
    b.stash = .empty;
    b.taps_stash = null;
    b.tree = .{};
    return b;
}

test "Shadow fork failure cleanup: PoolExhausted and D2D copy faults release pages and preserve source bytes" {
    const a = std.testing.allocator;
    var cfg: @import("config.zig").Config = .{};
    cfg.layers = 1;
    const widths: @import("block.zig").Widths = .{};
    var d: cuda.Driver = undefined;
    var runner: run.Runner = undefined;
    var f: fwd.Forward = undefined;
    var k: kvs.Kv = undefined;
    var poolslots: [4]*kv.sessions.Slot = undefined;
    var dev: DevMem align(16) = .{};

    // 3 pages total: slot 0 uses 2 (pos=20), leaving 1 free page so shadow 2 hits PoolExhausted after adopt.
    const ss = try initFixture(a, 3, &d, &runner, &cfg, &widths, &f, &k, &poolslots, &dev);
    defer {
        a.free(k.dev.tensors);
        ss.deinit();
        k.pool.deinit();
        f.transaction.deinit(a);
        f.arena.deinit();
        runner.deinit();
    }
    var b = try makeBatch(a, &f, ss);
    defer a.free(b.pend);

    try k.slots[0].ensure(20);
    ss.states[0].pos = 20;
    const p0 = k.slots[0].mapped()[0];
    const p1 = k.slots[0].mapped()[1];
    @memset(&dev.kv_pages[p0], 0xA1);
    @memset(&dev.kv_pages[p1], 0xB2);
    @memset(&dev.rings[0], 0xC3);
    @memset(&dev.carries[0], 0xD4);
    const free_before = k.pool.freePages();
    try std.testing.expectEqual(@as(u32, 1), free_before);

    // Shadow 1 succeeds, shadow 2 fails with PoolExhausted after adopt -> errdefer must unwind both cleanly.
    try batch_tree.forkShadowLocal(&b, 0, 1, 20);
    try std.testing.expectEqual(@as(u32, 0), k.pool.freePages());
    try std.testing.expectError(error.PoolExhausted, batch_tree.forkShadowLocal(&b, 0, 2, 20));
    try std.testing.expectEqual(@as(usize, 0), k.slots[2].len);
    try std.testing.expectEqual(@as(u64, 0), ss.states[2].pos);
    try std.testing.expectEqual(@as(u16, 2), k.pool.holders(p0)); // only slot 0 and shadow 1 hold p0
    try batch_tree.unforkShadowLocal(&b, 1);
    try std.testing.expectEqual(free_before, k.pool.freePages());
    try std.testing.expectEqual(@as(u16, 1), k.pool.holders(p0));

    // Inject D2D copy failure on the 2nd memcpy (copyStacked after partial KV page copy succeeded).
    ByteDriver.copy_count = 0;
    ByteDriver.fail_on_copy = 2;
    try std.testing.expectError(error.NotReady, batch_tree.forkShadowLocal(&b, 0, 1, 20));
    try std.testing.expectEqual(free_before, k.pool.freePages());
    try std.testing.expectEqual(@as(usize, 0), k.slots[1].len);
    try std.testing.expectEqual(@as(u64, 0), ss.states[1].pos);
    try std.testing.expectEqual(@as(u16, 1), k.pool.holders(p0));
    // Source slot device bytes remain untouched.
    const want_p0: [64]u8 = @splat(0xA1);
    const want_p1: [64]u8 = @splat(0xB2);
    const want_ring: [128]u8 = @splat(0xC3);
    const want_carry: [64]u8 = @splat(0xD4);
    try std.testing.expectEqualSlices(u8, &want_p0, &dev.kv_pages[p0]);
    try std.testing.expectEqualSlices(u8, &want_p1, &dev.kv_pages[p1]);
    try std.testing.expectEqualSlices(u8, &want_ring, &dev.rings[0]);
    try std.testing.expectEqualSlices(u8, &want_carry, &dev.carries[0]);
}

test "Grammar-state isolation: treeMaskedRows maps per-branch masks and clears stale Staged rows" {
    const a = std.testing.allocator;
    const parents = [_]i32{ -1, 0, 1, 0, 3 };
    const draws = [_]u64{ 10, 11, 12, 11, 12 };
    const parsed = try batch_tree.parseBranches(&parents, &draws);
    // 5 tree nodes, 1 mask word each: nodes 1, 3, and 4 narrow to bits 1, 3, and 4 respectively.
    const all = std.math.maxInt(u32);
    const masks = [_]u32{ all, 0x0000_0002, all, 0x0000_0008, 0x0000_0010 };
    const toks = [_]u32{ 10, 20, 21, 30, 31 };
    const sg_masked: iface.Segment = .{ .slot = 0, .start = 10, .tokens = &toks, .parents = &parents, .draws = &draws, .sampling = null, .masks = &masks };
    var out: [gg.max_rows]gg.Row = undefined;
    const rows = try batch_tree.treeMaskedRows(&out, sg_masked, parsed);
    // Flattened rows: branch 0 -> [0, 1, 2] (flat 0,1,2), branch 1 -> [0, 3, 4] (flat 3,4,5)
    try std.testing.expectEqual(@as(usize, 3), rows.len);
    try std.testing.expectEqual(@as(u32, 1), rows[0].row);
    try std.testing.expectEqual(@as(u32, 0x0000_0002), rows[0].bits[0]);
    try std.testing.expectEqual(@as(u32, 4), rows[1].row);
    try std.testing.expectEqual(@as(u32, 0x0000_0008), rows[1].bits[0]);
    try std.testing.expectEqual(@as(u32, 5), rows[2].row);
    try std.testing.expectEqual(@as(u32, 0x0000_0010), rows[2].bits[0]);

    // Stage masked rows on rank 0, decode on follower, then clear with unconstrained tree segment.
    var r0: gg.Staged = .{};
    defer r0.deinit(a);
    var r1: gg.Staged = .{};
    defer r1.deinit(a);
    var msg: std.ArrayList(i64) = .empty;
    defer msg.deinit(a);
    try r0.set(a, rows);
    try r0.encode(a, &msg);
    try r1.decode(a, msg.items);
    try std.testing.expectEqual(@as(usize, 3), r0.count());
    try std.testing.expectEqual(@as(usize, 3), r1.count());

    const sg_plain: iface.Segment = .{ .slot = 0, .start = 10, .tokens = &toks, .parents = &parents, .draws = &draws, .sampling = null, .masks = &.{} };
    const clear_rows = try batch_tree.treeMaskedRows(&out, sg_plain, parsed);
    try std.testing.expectEqual(@as(usize, 0), clear_rows.len);
    try r0.set(a, clear_rows);
    try r0.encode(a, &msg);
    try r1.decode(a, msg.items);
    try std.testing.expectEqual(@as(usize, 0), r0.count());
    try std.testing.expectEqual(@as(usize, 0), r1.count());
}

test "Shadow reservation: concurrent branched round excludes co-scheduled primary slots from shadows" {
    const a = std.testing.allocator;
    var cfg: @import("config.zig").Config = .{};
    cfg.layers = 1;
    const widths: @import("block.zig").Widths = .{};
    var d: cuda.Driver = undefined;
    var runner: run.Runner = undefined;
    var f: fwd.Forward = undefined;
    var k: kvs.Kv = undefined;
    var poolslots: [4]*kv.sessions.Slot = undefined;
    var dev: DevMem align(16) = .{};
    const ss = try initFixture(a, 16, &d, &runner, &cfg, &widths, &f, &k, &poolslots, &dev);
    defer {
        a.free(k.dev.tensors);
        ss.deinit();
        k.pool.deinit();
        f.transaction.deinit(a);
        f.arena.deinit();
        runner.deinit();
    }
    var b = try makeBatch(a, &f, ss);
    defer a.free(b.pend);

    // Slots 0 and 1 are both in the round (even if slot 1 is still at pos=0), so only slots 2 and 3 are free shadows.
    const reserved: u16 = (1 << 0) | (1 << 1);
    var free: [batch_tree.max_branches]u32 = undefined;
    const n_free = batch_tree.findFreeShadows(&b, 0, reserved, &free);
    try std.testing.expectEqual(@as(usize, 2), n_free);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, free[0..n_free]);

    // When all 4 slots are reserved in a 4-stream round, 0 shadow slots are returned (triggers Resolver fallback).
    try std.testing.expectEqual(@as(usize, 0), batch_tree.findFreeShadows(&b, 0, 0x000F, &free));
}

test "Tree geometry: two tokens under three parents are refused before any shadow fork, settle or index" {
    const a = std.testing.allocator;
    var cfg: @import("config.zig").Config = .{};
    cfg.layers = 1;
    const widths: @import("block.zig").Widths = .{};
    var d: cuda.Driver = undefined;
    var runner: run.Runner = undefined;
    var f: fwd.Forward = undefined;
    var k: kvs.Kv = undefined;
    var poolslots: [4]*kv.sessions.Slot = undefined;
    var dev: DevMem align(16) = .{};
    const ss = try initFixture(a, 16, &d, &runner, &cfg, &widths, &f, &k, &poolslots, &dev);
    defer {
        a.free(k.dev.tensors);
        ss.deinit();
        k.pool.deinit();
        f.transaction.deinit(a);
        f.arena.deinit();
        runner.deinit();
    }
    var b = try makeBatch(a, &f, ss);
    defer a.free(b.pend);

    // The witness: primary slot 0 at start 0, idle shadow slot 1, cap 64; branch [0,2] would read tokens[2].
    const parents = [_]i32{ -1, 0, 0 };
    const draws = [_]u64{ 1, 2, 2 };
    const sg: iface.Segment = .{ .slot = 0, .start = 0, .tokens = &.{ 7, 8 }, .parents = &parents, .draws = &draws, .sampling = null };
    try std.testing.expectEqual(@as(usize, 4), (try batch_tree.parseBranches(&parents, &draws)).total_rows);
    var free: [batch_tree.max_branches]u32 = undefined;
    try std.testing.expect(batch_tree.findFreeShadows(&b, 0, 1, &free) >= 1);
    const pages = k.pool.freePages();
    var choices: [3]u32 = @splat(0xBEEF);
    try std.testing.expectError(error.TreeWindow, batch_tree.targetTreeWindow(&b, sg, &choices, null, null, false, 1));
    var rows: [1][]u32 = .{&choices};
    try std.testing.expectError(error.TreeWindow, @import("batch_target.zig").targetWindow(&b, &.{sg}, &rows, null, null));

    // Refusal leaves every slot, shadow, page, choice and counter as it was.
    try std.testing.expectEqualSlices(u32, &.{ 0xBEEF, 0xBEEF, 0xBEEF }, &choices);
    try std.testing.expectEqual(pages, k.pool.freePages());
    for (0..4) |s| {
        try std.testing.expectEqual(@as(usize, 0), k.slots[s].len);
        try std.testing.expectEqual(@as(u64, 0), ss.states[s].pos);
        try std.testing.expect(b.pend[s] == null);
        try std.testing.expect(!b.tree.slots[s].active and !b.tree.isShadow(@intCast(s)));
    }
    try std.testing.expectEqual(@as(u64, 0), b.tree.stats.parallel + b.tree.stats.fallbacks);
    try std.testing.expectEqual(@as(usize, 0), ByteDriver.copy_count);
}

test "Tree geometry: draws, tokens and choice room must each match the parent rows" {
    const parents = [_]i32{ -1, 0, 0 };
    const draws = [_]u64{ 1, 2, 2 };
    var room: [3]u32 = undefined;
    const ok: iface.Segment = .{ .slot = 0, .start = 0, .tokens = &.{ 7, 8, 9 }, .parents = &parents, .draws = &draws, .sampling = null };
    try std.testing.expectEqual(@as(u8, 2), (try batch_tree.parseSegment(ok, &room)).n_branches);
    try std.testing.expectError(error.TreeWindow, batch_tree.parseSegment(ok, room[0..2]));
    var long = ok;
    long.tokens = &.{ 7, 8, 9, 10 };
    try std.testing.expectError(error.TreeWindow, batch_tree.parseSegment(long, &room));
    var short_draws = ok;
    short_draws.draws = draws[0..2];
    try std.testing.expectError(error.TreeWindow, batch_tree.parseSegment(short_draws, &room));
    var chain = ok;
    chain.parents = null;
    try std.testing.expectError(error.TreeWindow, batch_tree.parseSegment(chain, &room));
}
