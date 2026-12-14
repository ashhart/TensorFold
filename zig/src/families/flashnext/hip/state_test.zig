//! A stream's state on a runtime over host memory: restores failing part way, restores agreed over loopback, the pool.
const std = @import("std");
const hip = @import("hip");
const cache = @import("cache.zig");
const model = @import("model.zig");
const snapshot = @import("snapshot.zig");

const abi = hip.abi;
const eos: i64 = 99;
const ratio = 4;

/// HIP over host memory; each thread may fail its copies in after a count, its fills, or its syncs.
const Host = struct {
    /// Copies in that go through before one fails (null: none fails).
    threadlocal var copies: ?usize = null;
    threadlocal var fail_fill = false;
    threadlocal var fail_sync = false;
    threadlocal var frees: usize = 0;
    threadlocal var async_htod_calls: usize = 0;
    threadlocal var async_dtoh_calls: usize = 0;
    threadlocal var event_syncs: usize = 0;
    threadlocal var events_live: usize = 0;

    fn htod(dst: abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) abi.Result {
        if (copies) |*left| {
            if (left.* == 0) return 1;
            left.* -= 1;
        }
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], src[0..n]);
        return 0;
    }
    fn dtoh(dst: [*]u8, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        @memcpy(dst[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn htodAsync(dst: abi.DevicePtr, src: [*]const u8, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        async_htod_calls += 1;
        return htod(dst, src, n);
    }
    fn dtohAsync(dst: [*]u8, src: abi.DevicePtr, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        async_dtoh_calls += 1;
        return dtoh(dst, src, n);
    }
    fn eventCreate(ev: *abi.Event, _: c_uint) callconv(.c) abi.Result {
        events_live += 1;
        ev.* = @ptrFromInt(0x1000 + events_live * 8);
        return 0;
    }
    fn eventDestroy(_: abi.Event) callconv(.c) abi.Result {
        events_live -= 1;
        return 0;
    }
    fn eventRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn eventSync(_: abi.Event) callconv(.c) abi.Result {
        event_syncs += 1;
        return @intFromBool(fail_sync);
    }
    fn set(dst: abi.DevicePtr, value: c_int, n: usize) callconv(.c) abi.Result {
        if (fail_fill) return 1;
        @memset(@as([*]u8, @ptrCast(dst.?))[0..n], @intCast(value));
        return 0;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        return @intFromBool(fail_sync);
    }
    fn malloc(p: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        p.* = std.c.malloc(n) orelse return 1;
        return 0;
    }
    fn free(p: abi.DevicePtr) callconv(.c) abi.Result {
        frees += 1;
        std.c.free(p);
        return 0;
    }

    fn runtime() hip.runtime.Runtime {
        var r: hip.runtime.Runtime = undefined;
        r.api.hipMemcpyHtoD = htod;
        r.api.hipMemcpyDtoH = dtoh;
        r.api.hipMemcpyHtoDAsync = htodAsync;
        r.api.hipMemcpyDtoHAsync = dtohAsync;
        r.api.hipEventCreateWithFlags = eventCreate;
        r.api.hipEventDestroy = eventDestroy;
        r.api.hipEventRecord = eventRecord;
        r.api.hipEventSynchronize = eventSync;
        r.api.hipMemset = set;
        r.api.hipStreamSynchronize = sync;
        r.api.hipMalloc = malloc;
        r.api.hipFree = free;
        return r;
    }
};

/// Two sparse layers of two kv heads around one DeltaNet layer, small enough to check byte by byte.
fn dims() model.Dims {
    return .{
        .hidden = 8,
        .streams = 2,
        .low = 2,
        .vocab = 16,
        .layers = 3,
        .eps = 1e-6,
        .heads = 2,
        .kv_heads = 2,
        .head_dim = 4,
        .rotary = 2,
        .theta = 10000,
        .key_heads = 1,
        .value_heads = 1,
        .key_dim = 2,
        .value_dim = 2,
        .conv = 3,
        .index_heads = 1,
        .index_dim = 4,
        .index_ratio = ratio,
        .index_top = 2,
        .ple_dim = 8,
        .ple_taps = 2,
        .ngram = 2,
        .vocab_rows = 16,
        .gate = .sigmoid,
    };
}

const kinds = [_]bool{ false, true, false };
const cap = 128;
const at = 64;

fn caches(r: *const hip.runtime.Runtime) !cache.Caches {
    return cache.Caches.init(std.testing.allocator, r, dims(), &kinds, cap, .bf16, eos);
}

fn bytes(c: *const cache.Caches) []u8 {
    return @as([*]u8, @ptrCast(c.mem.ptr.?))[0..c.mem.len];
}

/// A stream's main caches and head with `at` positions of patterned state, and its copy.
const Saved = struct {
    main: cache.Caches,
    head: cache.Caches,
    copy: *snapshot.Saved,

    fn init(r: *const hip.runtime.Runtime, seed: u8) !Saved {
        var main = try caches(r);
        errdefer main.deinit(std.testing.allocator);
        var head = try caches(r);
        errdefer head.deinit(std.testing.allocator);
        for (bytes(&main), 0..) |*b, i| b.* = @truncate(i *% 7 +% seed);
        for (bytes(&head), 0..) |*b, i| b.* = @truncate(i *% 5 +% seed);
        main.len = at;
        main.pooled = at / ratio;
        main.history = .{ 5, 6 };
        head.len = at;
        const s: hip.Stream = .{ .r = r, .handle = null };
        const copy = try snapshot.save(std.testing.allocator, .{ .d = r }, s, &main, &head, at, ratio);
        return .{ .main = main, .head = head, .copy = copy };
    }

    fn deinit(s: *Saved) void {
        snapshot.drop(std.testing.allocator, s.copy);
        s.head.deinit(std.testing.allocator);
        s.main.deinit(std.testing.allocator);
    }
};

/// Caches are a new stream's: every byte zero, no positions, eos before any row.
fn expectFresh(c: *const cache.Caches) !void {
    for (bytes(c)) |b| try std.testing.expectEqual(@as(u8, 0), b);
    try std.testing.expectEqual(@as(usize, 0), c.len);
    try std.testing.expectEqual(@as(usize, 0), c.pooled);
    try std.testing.expectEqual([2]i64{ eos, eos }, c.history);
}

/// Caches resumed `from`'s state: its first `at` rows of every sparse layer and the rest whole, and its positions.
fn expectRestored(c: *const cache.Caches, from: *const cache.Caches) !void {
    const l = c.layout;
    const tail = l.sparse * (2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes);
    const rows = at * l.head_dim * l.act;
    try std.testing.expectEqualSlices(u8, bytes(from)[tail..], bytes(c)[tail..]);
    try std.testing.expectEqualSlices(u8, bytes(from)[0..rows], bytes(c)[0..rows]);
    try std.testing.expectEqual(@as(usize, at), c.len);
}

test "a lone rank's restore that fails at any copy or allocation leaves fresh caches: the prompt starts from zero" {
    var r = Host.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    var src = try Saved.init(&r, 3);
    defer src.deinit();
    var failures: usize = 0;
    var k: usize = 0;
    while (true) : (k += 1) {
        var main = try caches(&r);
        defer main.deinit(std.testing.allocator);
        var head = try caches(&r);
        defer head.deinit(std.testing.allocator);
        Host.copies = k;
        defer Host.copies = null;
        snapshot.restoreAgreed(std.testing.allocator, .{ .d = &r }, s, src.copy, &main, &head, ratio, eos, null) catch |err| {
            try std.testing.expectEqual(error.RestoreRefused, err);
            try expectFresh(&main);
            try expectFresh(&head);
            failures += 1;
            continue;
        };
        try expectRestored(&main, &src.main);
        try expectRestored(&head, &src.head);
        try std.testing.expectEqual([2]i64{ 5, 6 }, main.history);
        break;
    }
    // the head's copies come after the main state's: some of these failures left the main state restored
    try std.testing.expect(failures > 2);
    k = 0;
    while (true) : (k += 1) {
        var failing: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = k });
        var main = try caches(&r);
        defer main.deinit(std.testing.allocator);
        var head = try caches(&r);
        defer head.deinit(std.testing.allocator);
        const a = failing.allocator();
        snapshot.restoreAgreed(a, .{ .d = &r }, s, src.copy, &main, &head, ratio, eos, null) catch {
            try expectFresh(&main);
            try expectFresh(&head);
            continue;
        };
        try expectRestored(&main, &src.main);
        break;
    }
    try std.testing.expect(k > 1);
}

test "a lone rank whose caches cannot be made fresh after a failed restore stops" {
    var r = Host.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    var src = try Saved.init(&r, 3);
    defer src.deinit();
    var main = try caches(&r);
    defer main.deinit(std.testing.allocator);
    Host.copies = 1;
    Host.fail_fill = true;
    defer Host.fail_fill = false;
    defer Host.copies = null;
    const got = snapshot.restoreAgreed(std.testing.allocator, .{ .d = &r }, s, src.copy, &main, null, ratio, eos, null);
    try std.testing.expectError(error.GroupStopped, got);
}

/// Two ranks restoring one state: rank 0 with the head, rank 1 without; `fails` is how rank 1's restore goes wrong.
const Pair = struct {
    fails: enum { none, copy, missing, fill } = .none,
    got: [2]?anyerror = @splat(null),
    fresh: [2]bool = @splat(false),
    restored: [2]bool = @splat(false),

    fn rank(p: *Pair, i: usize, l: hip.collective.Link) void {
        p.run(i, l) catch |err| {
            p.got[i] = err;
        };
    }

    fn run(p: *Pair, i: usize, l: hip.collective.Link) !void {
        var r = Host.runtime();
        const s: hip.Stream = .{ .r = &r, .handle = null };
        var src = try Saved.init(&r, @intCast(i + 1));
        defer src.deinit();
        var main = try caches(&r);
        defer main.deinit(std.testing.allocator);
        var head = try caches(&r);
        defer head.deinit(std.testing.allocator);
        const mine = i == 1;
        if (mine and p.fails == .copy) Host.copies = 2;
        if (mine and p.fails == .fill) {
            Host.copies = 0;
            Host.fail_fill = true;
        }
        defer Host.copies = null;
        defer Host.fail_fill = false;
        const copy: ?*const snapshot.Saved = if (mine and p.fails == .missing) null else src.copy;
        const h: ?*cache.Caches = if (i == 0) &head else null;
        snapshot.restoreAgreed(std.testing.allocator, .{ .d = &r }, s, copy, &main, h, ratio, eos, l) catch |err| {
            p.got[i] = err;
            if (err == error.GroupStopped) return;
            expectFresh(&main) catch return;
            if (i == 0) expectFresh(&head) catch return;
            p.fresh[i] = true;
            return;
        };
        expectRestored(&main, &src.main) catch return;
        p.restored[i] = true;
    }
};

test "two ranks restore a state together: both resume, or both start the prompt over, or both stop" {
    var ok: Pair = .{};
    try hip.loopback.run(2, &ok, Pair.rank);
    try std.testing.expectEqual([2]bool{ true, true }, ok.restored);
    // rank 1 fails part way, or holds no copy: rank 0, which restored, starts over too
    for ([_]@TypeOf(ok.fails){ .copy, .missing }) |how| {
        var one: Pair = .{ .fails = how };
        try hip.loopback.run(2, &one, Pair.rank);
        try std.testing.expectEqual([2]?anyerror{ error.RestoreRefused, error.RestoreRefused }, one.got);
        try std.testing.expectEqual([2]bool{ true, true }, one.fresh);
    }
    var stuck: Pair = .{ .fails = .fill };
    try hip.loopback.run(2, &stuck, Pair.rank);
    try std.testing.expectEqual([2]?anyerror{ error.GroupStopped, error.GroupStopped }, stuck.got);
}

/// Makes a slot's caches, counting them; `fail` makes the next one fail.
const Maker = struct {
    r: *const hip.runtime.Runtime,
    made: usize = 0,
    fail: bool = false,

    pub fn caches(m: *Maker, n: usize) !cache.Caches {
        if (m.fail) return error.OutOfMemory;
        m.made += 1;
        return cache.Caches.init(std.testing.allocator, m.r, dims(), &kinds, n, .bf16, eos);
    }
};

test "a pooled slot whose reset fails keeps its buffers: the graphs that name them never see them freed" {
    var r = Host.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    var pool: cache.Pool = .{};
    defer pool.deinit(std.testing.allocator);
    var maker: Maker = .{ .r = &r };
    var c = try pool.lease(std.testing.allocator, 0, s, eos, cap, &maker);
    const first = c.mem.ptr;
    bytes(&c)[3] = 1;
    c.len = 9;
    pool.unlease(c);
    const freed = Host.frees;
    Host.fail_sync = true;
    try std.testing.expectError(error.HipFailed, pool.lease(std.testing.allocator, 0, s, eos, cap, &maker));
    Host.fail_sync = false;
    Host.fail_fill = true;
    try std.testing.expectError(error.HipFailed, pool.lease(std.testing.allocator, 0, s, eos, cap, &maker));
    Host.fail_fill = false;
    try std.testing.expectEqual(freed, Host.frees);
    c = try pool.lease(std.testing.allocator, 0, s, eos, cap, &maker);
    try std.testing.expectEqual(first, c.mem.ptr);
    try std.testing.expectEqual(@as(usize, 1), maker.made);
    try std.testing.expectEqual(@as(u32, 0), c.id);
    try expectFresh(&c);
    pool.unlease(c);
    maker.fail = true;
    try std.testing.expectError(error.OutOfMemory, pool.lease(std.testing.allocator, 1, s, eos, cap, &maker));
    try std.testing.expect(pool.slots.items[1] == null);
}

test "a round's graph is chosen for the pool's caches only: caches made elsewhere never replay a slot's graph" {
    const engine = @import("engine.zig");
    var r = Host.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    var e: engine.Engine = undefined;
    e.tail = null;
    e.anchor = null;
    e.o.capacity = cap;
    e.graphed = true;
    e.chosen = null;
    e.graphs = engine.Graphs.init(std.testing.allocator);
    defer e.graphs.deinit();
    e.pool = .{};
    defer e.pool.deinit(std.testing.allocator);
    var maker: Maker = .{ .r = &r };
    var c = try e.pool.lease(std.testing.allocator, 0, s, eos, cap, &maker);
    const step = [1]u32{7};
    try std.testing.expectEqual(engine.Pick.eager, try e.choose(&.{.{ .c = &c, .tokens = &step, .pos = 0 }}));
    e.pool.unlease(c);
    // a run's own caches, slot 0 at the capacity: the slot's graph names the pool's buffers, not these
    var other = try caches(&r);
    defer other.deinit(std.testing.allocator);
    try std.testing.expectError(error.CachesNotPooled, e.choose(&.{.{ .c = &other, .tokens = &step, .pos = 0 }}));
    c = try e.pool.lease(std.testing.allocator, 0, s, eos, cap, &maker);
    try std.testing.expectEqual(engine.Pick.capture, try e.choose(&.{.{ .c = &c, .tokens = &step, .pos = 0 }}));
    e.pool.unlease(c);
}

test "a state copied through a bounce buffer smaller than its spans is the direct copy's bytes, and restores alike" {
    var r = Host.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    var src = try Saved.init(&r, 9);
    defer src.deinit();
    var bounce: [1000]u8 = undefined; // no span a whole number of it
    const through: snapshot.Copy = .{ .d = &r, .bounce = &bounce };
    Host.async_dtoh_calls = 0;
    Host.async_htod_calls = 0;
    Host.event_syncs = 0;
    Host.events_live = 0;
    const copy = try snapshot.save(std.testing.allocator, through, s, &src.main, &src.head, at, ratio);
    defer snapshot.drop(std.testing.allocator, copy);
    try std.testing.expectEqual(@as(usize, 0), Host.events_live);
    try std.testing.expect(Host.async_dtoh_calls > 0);
    try std.testing.expectEqualSlices(u8, src.copy.main, copy.main);
    try std.testing.expectEqualSlices(u8, src.copy.head, copy.head);
    var main = try caches(&r);
    defer main.deinit(std.testing.allocator);
    var head = try caches(&r);
    defer head.deinit(std.testing.allocator);
    try snapshot.restoreAgreed(std.testing.allocator, through, s, copy, &main, &head, ratio, eos, null);
    try std.testing.expectEqual(@as(usize, 0), Host.events_live);
    try std.testing.expect(Host.async_htod_calls > 0);
    try expectRestored(&main, &src.main);
    try expectRestored(&head, &src.head);
    // Mid-transfer failure on pipelined async bounce drains and leaves zero leaked events and fresh caches.
    var main_fail = try caches(&r);
    defer main_fail.deinit(std.testing.allocator);
    Host.copies = 3;
    defer Host.copies = null;
    try std.testing.expectError(
        error.RestoreRefused,
        snapshot.restoreAgreed(std.testing.allocator, through, s, copy, &main_fail, null, ratio, eos, null),
    );
    try std.testing.expectEqual(@as(usize, 0), Host.events_live);
    try expectFresh(&main_fail);
}

test "lazy StreamBuf caps eager anchor VRAM at 8 slots and saves >1 GiB at --parallel 64" {
    const anchor = @import("anchor.zig");
    const gdn = @import("gdn_replay.zig");
    const qsa_batch = @import("qsa_batch.zig");
    const d: model.Dims = .{
        .hidden = 2048,
        .streams = 4,
        .low = 256,
        .vocab = 248320,
        .layers = 40,
        .eps = 1e-6,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 256,
        .rotary = 64,
        .theta = 1e6,
        .key_heads = 16,
        .value_heads = 48,
        .key_dim = 128,
        .value_dim = 128,
        .conv = 4,
        .index_heads = 4,
        .index_dim = 128,
        .index_ratio = 4,
        .index_top = 512,
        .ple_dim = 1024,
        .ple_taps = 4,
        .ngram = 4,
        .vocab_rows = 248320,
        .gate = .sigmoid,
    };
    var layer_kinds: [40]bool = undefined;
    for (&layer_kinds, 0..) |*k, i| k.* = (i % 4 != 3);
    try std.testing.expect(anchor.supported(d, 40));
    const b8 = anchor.State.bytes(d, &layer_kinds, 8);
    const b48 = anchor.State.bytes(d, &layer_kinds, 48);
    const b64 = anchor.State.bytes(d, &layer_kinds, 64);
    try std.testing.expectEqual(b8, b48);
    try std.testing.expectEqual(b8, b64);
    const legacy_64 = gdn.Slots.bytes(d, 64);
    try std.testing.expect(legacy_64 - b64 > (1 << 30));
    try std.testing.expect(b64 * 7 < legacy_64);
    // Adaptive QSA split-K parts across C=1..64 with kv_heads=2
    try std.testing.expectEqual(@as(usize, 16), qsa_batch.adaptiveParts(1, 2));
    try std.testing.expectEqual(@as(usize, 16), qsa_batch.adaptiveParts(2, 2));
    try std.testing.expectEqual(@as(usize, 8), qsa_batch.adaptiveParts(4, 2));
    try std.testing.expectEqual(@as(usize, 4), qsa_batch.adaptiveParts(8, 2));
    try std.testing.expectEqual(@as(usize, 2), qsa_batch.adaptiveParts(16, 2));
    try std.testing.expectEqual(@as(usize, 1), qsa_batch.adaptiveParts(32, 2));
    try std.testing.expectEqual(@as(usize, 1), qsa_batch.adaptiveParts(64, 2));
}

test "anchor keepWindows records pending chain/tree paths, toggles ping-pong, and clears on 1-row rounds" {
    const anchor = @import("anchor.zig");
    var slots_buf = [_]anchor.StreamBuf{.{ .last_rows = 4 }};
    var st: anchor.State = undefined;
    st.slots = &slots_buf;
    var c: cache.Caches = undefined;
    c.id = 0;
    c.len = 10;
    c.pooled = 2;
    c.history = .{ 1, 2 };
    const toks4 = [_]u32{ 11, 12, 13, 14 };
    try st.keepWindows(&.{.{ .caches = &c, .tokens = &toks4, .kept = 3 }}, 4);
    try std.testing.expectEqual(@as(usize, 3), slots_buf[0].pending_kept);
    try std.testing.expectEqual(@as(u1, 1), slots_buf[0].write_buf);
    try std.testing.expectEqual(@as(usize, 13), c.len);
    slots_buf[0].last_rows = 4;
    const path = [_]u32{ 0, 2 };
    try st.keepWindows(&.{.{ .caches = &c, .tokens = &toks4, .kept = 2, .path = &path }}, 4);
    try std.testing.expectEqual(@as(usize, 2), slots_buf[0].pending_kept);
    try std.testing.expectEqualSlices(u32, &path, slots_buf[0].pending_idx[0..2]);
    try std.testing.expectEqual(@as(u1, 0), slots_buf[0].write_buf);
    slots_buf[0].last_rows = 1;
    const toks1 = [_]u32{21};
    try st.keepWindows(&.{.{ .caches = &c, .tokens = &toks1, .kept = 1 }}, 4);
    try std.testing.expectEqual(@as(usize, 0), slots_buf[0].pending_kept);
    try std.testing.expectError(error.BadKeep, st.keepWindows(&.{.{ .caches = &c, .tokens = &toks1, .kept = 2 }}, 4));
}

test "QSA default: eligible batched shapes retain the receiving main fallback without taking scratch" {
    const qsa = @import("qsa_batch.zig");
    const fw = @import("forward.zig");
    const d = blk: {
        var value = dims();
        value.heads = 8;
        value.kv_heads = 1;
        value.head_dim = 256;
        value.index_heads = 4;
        value.index_dim = 128;
        value.rotary = 64;
        value.index_ratio = 4;
        value.index_top = 512;
        break :blk value;
    };
    var launcher: hip.launches.Launcher = undefined;
    launcher.fuse = true;
    launcher.dense.wmma12 = true;
    launcher.fnx_dec.flags = 1;
    var arena: hip.Arena = .{ .buf = null, .base = 4096, .len = 0 };
    const ops: hip.ops.Ops = .{ .l = &launcher, .bf16 = true, .stream = null, .arena = &arena, .window = true };
    var m: model.Model = undefined;
    m.act = .bf16;
    var states: [2]cache.Caches = undefined;
    for (&states) |*c| c.layout.cap = 64;
    const token = [_]u32{7};
    const segs = [_]fw.Seg{ .{ .c = &states[0], .tokens = &token, .pos = 0 }, .{ .c = &states[1], .tokens = &token, .pos = 0 } };
    const staged: @import("mixers.zig").Rows = .{ .ends = 0, .complete = 0, .bound = 1024, .sparse_slots = 1 };
    try std.testing.expect(qsa.canBatch(ops, &m, d, &segs, 2, staged));
    const x: hip.ops.Tensor = .{ .ptr = 4096, .kind = .bf16 };
    const got = try qsa.trySparse(ops, &m, d, undefined, &segs, 0, x, x, x, x, 2, 0, staged);
    try std.testing.expect(got == null);
    try std.testing.expectEqual(@as(usize, 0), arena.used);
    try std.testing.expectEqual(@as(usize, 0), arena.peak);
}

test "slotBucket collapses anchored multi-stream counts to 1/2/4/8 and preserves >8" {
    const anchor = @import("anchor.zig");
    try std.testing.expectEqual(@as(usize, 0), anchor.State.slotBucket(0));
    try std.testing.expectEqual(@as(usize, 1), anchor.State.slotBucket(1));
    try std.testing.expectEqual(@as(usize, 2), anchor.State.slotBucket(2));
    try std.testing.expectEqual(@as(usize, 4), anchor.State.slotBucket(3));
    try std.testing.expectEqual(@as(usize, 4), anchor.State.slotBucket(4));
    for ([_]usize{ 5, 6, 7, 8 }) |n| try std.testing.expectEqual(@as(usize, 8), anchor.State.slotBucket(n));
    try std.testing.expectEqual(@as(usize, 9), anchor.State.slotBucket(9));
    try std.testing.expectEqual(@as(usize, 48), anchor.State.slotBucket(48));
    try std.testing.expectEqual(@as(usize, 63), anchor.State.slotBucket(63));
}

test "graph_key collapses slot IDs, buckets anchored 3->4 and 5..7->8, tracks pending_kept for m8, and clears >8 allSingle" {
    const anchor = @import("anchor.zig");
    const gk = @import("graph_key.zig");
    const fw = @import("forward.zig");
    var layers: [4]model.Layer = undefined;
    var m: model.Model = undefined;
    m.dims = blk: {
        var v = dims();
        v.streams = 4;
        v.hidden = 256;
        v.heads = 16;
        v.kv_heads = 2;
        v.head_dim = 256;
        v.index_heads = 4;
        v.index_dim = 128;
        v.rotary = 64;
        v.index_ratio = 4;
        v.index_top = 512;
        v.ple_taps = 4;
        v.ngram = 4;
        break :blk v;
    };
    m.act = .bf16;
    m.layers = &layers;
    m.ple.layer = 1;
    var slots_buf: [12]anchor.StreamBuf = @splat(.{});
    var st: anchor.State = undefined;
    st.slots = &slots_buf;
    m.anchor = &st;

    var cs: [10]cache.Caches = undefined;
    for (&cs, 0..) |*c, i| {
        c.* = undefined;
        c.id = @intCast(i);
        c.layout = std.mem.zeroes(cache.Layout);
        c.layout.cap = 256;
        c.layout.tail_rows = 12;
        c.mem = .{ .r = undefined, .ptr = @ptrFromInt(4096 + i * 4096), .len = 4096 };
        c.cin = .{ .r = undefined, .ptr = @ptrFromInt(65536 + i * 4096), .len = 4096 };
    }
    const t1 = [_]u32{1};
    const t2 = [_]u32{ 1, 2 };
    const t3 = [_]u32{ 1, 2, 3 };
    const t5 = [_]u32{ 1, 2, 3, 4, 5 };

    // 3 anchored slots (2+2+2=6) and 4 slots on other IDs (1+1+1+3=6) share bucket=4, rows=6, m8=true.
    const seg3 = [_]fw.Seg{
        .{ .c = &cs[0], .tokens = &t2, .pos = 10 },
        .{ .c = &cs[1], .tokens = &t2, .pos = 20 },
        .{ .c = &cs[2], .tokens = &t2, .pos = 30 },
    };
    const seg4 = [_]fw.Seg{
        .{ .c = &cs[4], .tokens = &t1, .pos = 10 },
        .{ .c = &cs[5], .tokens = &t1, .pos = 20 },
        .{ .c = &cs[6], .tokens = &t1, .pos = 30 },
        .{ .c = &cs[7], .tokens = &t3, .pos = 40 },
    };
    const k3 = gk.build(&m, &st, &seg3, false);
    const k4 = gk.build(&m, &st, &seg4, false);
    try std.testing.expect(k3.slot_agnostic and k3.anchored and k3.m8);
    try std.testing.expectEqual(@as(u32, 4), k3.count);
    try std.testing.expectEqual(@as(u16, 6), k3.total_rows);
    try std.testing.expect(std.meta.eql(k3, k4));

    // Pending kept > 8 flips m8 to false so gdn_conv_anchor (16-step) never reuses m8 graph
    slots_buf[0].pending_kept = 9;
    const k3_wide = gk.build(&m, &st, &seg3, false);
    try std.testing.expect(!k3_wide.m8);

    // >8 allSingle streams with stale pending_kept stay non-anchored (Engine.round flushes pending first)
    var seg9: [9]fw.Seg = undefined;
    for (&seg9, 0..) |*s, i| s.* = .{ .c = &cs[i], .tokens = &t1, .pos = 10 };
    const k9 = gk.build(&m, &st, &seg9, false);
    try std.testing.expect(k9.slot_agnostic and !k9.anchored);
    try std.testing.expectEqual(@as(u32, 9), k9.count);

    // Tree and 1-stream rounds stay per-slot
    const k_tree = gk.build(&m, &st, &seg3, true);
    try std.testing.expect(!k_tree.slot_agnostic and k_tree.tree);
    const seg1 = [_]fw.Seg{.{ .c = &cs[3], .tokens = &t5, .pos = 10 }};
    const k1 = gk.build(&m, &st, &seg1, false);
    try std.testing.expect(!k1.slot_agnostic);
}
