//! Host regression tests for Muse Glimmer HIP error paths (drafter, snapshots, metadata H2D, KV grow).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const c = @import("muse_glimmer_config");
const eng = @import("engine.zig");
const kv = @import("kv.zig");
const snap = @import("snap.zig");
const mdraft = @import("draft.zig");
const Hip = @import("lanes.zig").Hip;

const Mock = struct {
    const State = struct {
        op_seq: usize = 0,
        next_dev: usize = 1,
        dev_allocs: usize = 0,
        dev_frees: usize = 0,
        dev_live: [256]bool = @splat(false),
        fail_dev_alloc_at: usize = 0,
        last_alloc_seq: usize = 0,
        first_free_seq: usize = 0,
        freed_old_dev: usize = 0,
        old_dev_cutoff: usize = 0,
        next_host: usize = 1,
        host_allocs: usize = 0,
        host_frees: usize = 0,
        host_live: [16]bool = @splat(false),
        host_ptrs: [16]?*anyopaque = @splat(null),
        d2h_calls: usize = 0,
        fail_d2h_at: usize = 0,
        h2d_calls: usize = 0,
        fail_h2d_at: usize = 0,
        h2d_sync_calls: usize = 0,
        fail_h2d_sync_at: usize = 0,
        launch_calls: usize = 0,
        fail_launch_at: usize = 0,
        ev_rec_calls: usize = 0,
        fail_ev_rec_at: usize = 0,
        fail_ev_rec_all: bool = false,
        ev_sync_calls: usize = 0,
        sync_calls: usize = 0,
        fail_sync_at: usize = 0,
        fail_sync_all: bool = false,
        in_flight: usize = 0,
        freed_while_in_flight: bool = false,
        double_free: bool = false,
        synced_before_dev_free: bool = false,
    };
    var s: State = .{};

    fn reset() void {
        s = .{};
    }

    fn devMalloc(out: *hip.abi.DevicePtr, _: usize) callconv(.c) hip.abi.Result {
        s.op_seq += 1;
        s.dev_allocs += 1;
        if (s.fail_dev_alloc_at != 0 and s.dev_allocs == s.fail_dev_alloc_at) return 2;
        const id = s.next_dev;
        s.next_dev += 1;
        s.dev_live[id] = true;
        s.last_alloc_seq = s.op_seq;
        out.* = @ptrFromInt(id * 0x10000);
        return 0;
    }

    fn devFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        s.op_seq += 1;
        const id = @intFromPtr(ptr) / 0x10000;
        if (id == 0 or id >= s.dev_live.len or !s.dev_live[id]) {
            s.double_free = true;
            return 1;
        }
        if (s.dev_frees == 0) s.synced_before_dev_free = s.sync_calls > 0;
        if (s.first_free_seq == 0) s.first_free_seq = s.op_seq;
        if (s.old_dev_cutoff != 0 and id < s.old_dev_cutoff) s.freed_old_dev += 1;
        s.dev_live[id] = false;
        s.dev_frees += 1;
        return 0;
    }

    fn hostMalloc(out: *hip.abi.DevicePtr, len: usize, _: c_uint) callconv(.c) hip.abi.Result {
        const id = s.next_host;
        s.next_host += 1;
        s.host_allocs += 1;
        const p = std.c.malloc(len) orelse return 2;
        s.host_live[id] = true;
        s.host_ptrs[id] = p;
        out.* = p;
        return 0;
    }

    fn hostFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        if (s.in_flight > 0) s.freed_while_in_flight = true;
        for (1..s.next_host) |id| {
            if (s.host_ptrs[id] == ptr) {
                if (!s.host_live[id]) {
                    s.double_free = true;
                    return 1;
                }
                s.host_live[id] = false;
                s.host_frees += 1;
                std.c.free(ptr);
                return 0;
            }
        }
        s.double_free = true;
        return 1;
    }

    fn d2h(_: [*]u8, _: hip.abi.DevicePtr, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.d2h_calls += 1;
        if (s.fail_d2h_at != 0 and s.d2h_calls == s.fail_d2h_at) return 1;
        s.in_flight += 1;
        return 0;
    }

    fn h2d(_: hip.abi.DevicePtr, _: [*]const u8, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.h2d_calls += 1;
        if (s.fail_h2d_at != 0 and s.h2d_calls == s.fail_h2d_at) return 1;
        s.in_flight += 1;
        return 0;
    }

    fn h2dSync(_: hip.abi.DevicePtr, _: [*]const u8, _: usize) callconv(.c) hip.abi.Result {
        s.h2d_sync_calls += 1;
        if (s.fail_h2d_sync_at != 0 and s.h2d_sync_calls == s.fail_h2d_sync_at) return 1;
        return 0;
    }

    fn launch(_: hip.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        s.launch_calls += 1;
        if (s.fail_launch_at != 0 and s.launch_calls == s.fail_launch_at) return 1;
        s.in_flight += 1;
        return 0;
    }

    fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.sync_calls += 1;
        if (s.fail_sync_all or (s.fail_sync_at != 0 and s.sync_calls == s.fail_sync_at)) return 1;
        s.in_flight = 0;
        return 0;
    }

    fn evRecord(_: hip.abi.Event, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.ev_rec_calls += 1;
        if (s.fail_ev_rec_all or (s.fail_ev_rec_at != 0 and s.ev_rec_calls == s.fail_ev_rec_at)) return 1;
        return 0;
    }

    fn evSync(_: hip.abi.Event) callconv(.c) hip.abi.Result {
        s.ev_sync_calls += 1;
        s.in_flight = 0;
        return 0;
    }

    fn setDevice(_: hip.abi.Device) callconv(.c) hip.abi.Result {
        return 0;
    }

    fn errName(_: hip.abi.Result) callconv(.c) ?[*:0]const u8 {
        return "mockError";
    }

    fn cleanupHosts() void {
        for (1..s.next_host) |id| if (s.host_live[id]) {
            s.host_live[id] = false;
            std.c.free(s.host_ptrs[id]);
        };
    }

    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipSetDevice = setDevice;
        r.api.hipMalloc = devMalloc;
        r.api.hipFree = devFree;
        r.api.hipHostMalloc = hostMalloc;
        r.api.hipHostFree = hostFree;
        r.api.hipMemcpyDtoHAsync = d2h;
        r.api.hipMemcpyHtoDAsync = h2d;
        r.api.hipMemcpyHtoD = h2dSync;
        r.api.hipModuleLaunchKernel = launch;
        r.api.hipStreamSynchronize = sync;
        r.api.hipEventRecord = evRecord;
        r.api.hipEventSynchronize = evSync;
        r.api.hipGetErrorName = errName;
        return r;
    }
};

fn mockKv(a: std.mem.Allocator, r: *const hip.Runtime, plan: kv.Plan) !kv.Kv {
    var k: kv.Kv = .{
        .plan = plan,
        .pools = undefined,
        .tables = .{ .r = r, .ptr = @ptrFromInt(0x1000), .len = plan.tableWords() * 4 },
        .owned = try a.alloc(u32, plan.tableWords()),
        .book = try core.kv_pool.Pool.init(a, plan.pages, kv.fullPageBytes()),
        .leases = try a.alloc(core.kv_pool.Lease, plan.streams),
    };
    @memset(k.leases, .{});
    kv.fillTables(plan, k.owned);
    for (&k.pools, 0..) |*b, li| {
        const id = Mock.s.next_dev;
        Mock.s.next_dev += 1;
        Mock.s.dev_live[id] = true;
        b.* = .{ .r = r, .ptr = @ptrFromInt(id * 0x10000), .len = @as(usize, plan.count(kv.kindOf(li))) * kv.page_bytes };
    }
    return k;
}

fn freeMockKv(a: std.mem.Allocator, k: *kv.Kv) void {
    for (k.leases) |*l| k.book.finish(l);
    a.free(k.leases);
    k.book.deinit();
    a.free(k.owned);
}

test "muse_glimmer hip draft: Taps.init error paths free every buffer once after stream sync" {
    const a = std.testing.allocator;
    const layers = [_]u32{ 1, 13, 25 };
    const Case = struct { fail_launch: usize = 0, fail_alloc: usize = 0, fail_upload: usize = 0, fail_sync: usize = 0, want_allocs: usize };
    const cases = [_]Case{
        // Launch failure after scale_buf is owned by t.buffers.
        .{ .fail_launch = 1, .want_allocs = 1 },
        // Second ring allocation failure after scale_buf + ring 0.
        .{ .fail_alloc = 3, .want_allocs = 2 },
        // Plan descriptor upload failure after scale_buf + 2 rings + pb.
        .{ .fail_upload = 1, .want_allocs = 4 },
        // Final stream synchronize failure: pb must not be double-freed.
        .{ .fail_sync = 1, .want_allocs = 4 },
    };

    for (cases) |tc| {
        Mock.reset();
        Mock.s.fail_launch_at = tc.fail_launch;
        Mock.s.fail_dev_alloc_at = tc.fail_alloc;
        Mock.s.fail_h2d_sync_at = tc.fail_upload;
        Mock.s.fail_sync_at = tc.fail_sync;

        const e = try a.create(eng.Engine);
        defer a.destroy(e);
        e.driver = Mock.runtime();
        e.stream = .{ .r = &e.driver, .handle = null };
        e.ops.e4m3_to_bf16_fn = .{ .r = &e.driver, .handle = @ptrFromInt(0x200) };
        e.w.embed = .{ .codes = 0x1000, .scales = 0x2000, .global = 1.0, .k = c.hidden };
        e.w.head = .{ .pack = 0x3000, .global = 1.0, .n = c.vocab, .k = c.hidden };
        e.kv.plan = kv.Plan.of(4096, 256, eng.round_rows, 2, 64);

        try std.testing.expectError(error.HipFailed, mdraft.Taps.init(a, std.testing.io, e, "", &layers));
        try std.testing.expect(!Mock.s.double_free);
        try std.testing.expect(Mock.s.synced_before_dev_free);
        try std.testing.expectEqual(tc.want_allocs, Mock.s.dev_frees);
    }
}

test "muse_glimmer hip snap: partial copy failure drains queued D2H/H2D before freeing pinned host memory" {
    const a = std.testing.allocator;
    const plan = kv.Plan.of(4096, 256, eng.round_rows, 2, 64);
    const ring: snap.TapRing = .{ .base = 0x9000000, .rows = 2080, .row = 64 };

    // 1-3. Direct save, chunked staged save, and bulk+tap staged save drain queued D2H before hipHostFree.
    for (0..3) |mode| {
        Mock.reset();
        var r = Mock.runtime();
        const stream: hip.Stream = .{ .r = &r, .handle = null };
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        try k.open(0, 64);
        var ops: @import("ops.zig").Ops = undefined;
        ops.snap_copy_fn = .{ .r = &r, .handle = @ptrFromInt(0x300) };
        var retained: snap.Retained = .{};
        Mock.s.fail_d2h_at = 2;
        const res = switch (mode) {
            0 => snap.save(a, &r, stream, &k, 0, .{}, 64, &retained),
            1 => snap.saveStaged(a, &r, &ops, 0x8000000, snap.plane_page, stream, &k, 0, .{}, 64, &retained),
            else => snap.saveStaged(a, &r, &ops, 0x8000000, 64 << 20, stream, &k, 0, ring, 64, &retained),
        };
        try std.testing.expectError(error.HipFailed, res);
        try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
        try std.testing.expectEqual(@as(usize, 0), retained.count);
        try std.testing.expectEqual(@as(usize, 1), Mock.s.host_frees);
        try std.testing.expect(Mock.s.sync_calls >= 1);
    }

    // 4. Direct restore and staged restore drain queued H2D on partial submission error.
    {
        Mock.reset();
        var r = Mock.runtime();
        const stream: hip.Stream = .{ .r = &r, .handle = null };
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        try k.open(0, 64);
        var retained: snap.Retained = .{};
        const saved = try snap.blank(a, &r, 64, 0);
        defer snap.drop(a, stream, &retained, saved);

        Mock.s.fail_h2d_at = 2;
        try std.testing.expectError(error.HipFailed, snap.restore(stream, &k, 0, .{}, saved));
        try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
        try std.testing.expect(Mock.s.sync_calls >= 1);

        var ops: @import("ops.zig").Ops = undefined;
        ops.snap_copy_fn = .{ .r = &r, .handle = @ptrFromInt(0x300) };
        Mock.s.fail_h2d_at = 0;
        Mock.s.fail_launch_at = 1;
        Mock.s.sync_calls = 0;
        try std.testing.expectError(error.HipFailed, snap.restoreStaged(&ops, 0x8000000, 64 << 20, stream, &k, 0, .{}, saved));
        try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
        try std.testing.expect(Mock.s.sync_calls >= 1);
    }
}

test "muse_glimmer hip snap: failed sync after partial enqueue retains snapshot until stream quiesces" {
    const a = std.testing.allocator;
    const plan = kv.Plan.of(4096, 256, eng.round_rows, 2, 64);
    const ring: snap.TapRing = .{ .base = 0x9000000, .rows = 2080, .row = 64 };

    // 1. Direct save + staged save (chunked and bulk+tap): partial enqueue + sync failure retains ownership.
    for (0..3) |mode| {
        Mock.reset();
        var r = Mock.runtime();
        const stream: hip.Stream = .{ .r = &r, .handle = null };
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        try k.open(0, 64);
        var ops: @import("ops.zig").Ops = undefined;
        ops.snap_copy_fn = .{ .r = &r, .handle = @ptrFromInt(0x300) };
        var retained: snap.Retained = .{};
        Mock.s.fail_d2h_at = 2;
        Mock.s.fail_sync_all = true;
        const res = switch (mode) {
            0 => snap.save(a, &r, stream, &k, 0, .{}, 64, &retained),
            1 => snap.saveStaged(a, &r, &ops, 0x8000000, snap.plane_page, stream, &k, 0, .{}, 64, &retained),
            else => snap.saveStaged(a, &r, &ops, 0x8000000, 64 << 20, stream, &k, 0, ring, 64, &retained),
        };
        try std.testing.expectError(error.HipFailed, res);
        try std.testing.expect(!Mock.s.freed_while_in_flight and Mock.s.host_frees == 0 and Mock.s.in_flight > 0);
        try std.testing.expectEqual(@as(usize, 1), retained.count);
        try std.testing.expect(!retained.drain(a, stream));
        try std.testing.expectEqual(@as(usize, 0), Mock.s.host_frees);
        Mock.s.fail_sync_all = false;
        try std.testing.expect(retained.drain(a, stream));
        try std.testing.expectEqual(@as(usize, 1), Mock.s.host_frees);
        try std.testing.expectEqual(@as(usize, 0), retained.count);
        try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    }

    // 2. Direct restore: partial H2D + sync failure keeps `in_flight`; drop retains until drain succeeds.
    {
        Mock.reset();
        var r = Mock.runtime();
        const stream: hip.Stream = .{ .r = &r, .handle = null };
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        try k.open(0, 64);
        var retained: snap.Retained = .{};
        const saved = try snap.blank(a, &r, 64, 0);
        Mock.s.fail_h2d_at = 2;
        Mock.s.fail_sync_all = true;
        try std.testing.expectError(error.HipFailed, snap.restore(stream, &k, 0, .{}, saved));
        try std.testing.expect(saved.in_flight and Mock.s.in_flight > 0);
        snap.drop(a, stream, &retained, saved);
        try std.testing.expect(!Mock.s.freed_while_in_flight and Mock.s.host_frees == 0);
        try std.testing.expectEqual(@as(usize, 1), retained.count);
        Mock.s.fail_sync_all = false;
        try std.testing.expect(retained.drain(a, stream));
        try std.testing.expectEqual(@as(usize, 1), Mock.s.host_frees);
        try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    }

    // 3. Hip staged restore + snapDrop + deinit: retains while sync fails (even at teardown), frees if quiesced.
    for ([_]bool{ true, false }) |quiesce_at_deinit| {
        Mock.reset();
        defer Mock.cleanupHosts();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ha = if (quiesce_at_deinit) a else arena.allocator();
        const e = try a.create(eng.Engine);
        defer a.destroy(e);
        e.driver = Mock.runtime();
        e.ctx = .{ .r = &e.driver, .device = 0, .handle = null };
        e.stream = .{ .r = &e.driver, .handle = null };
        e.ops.snap_copy_fn = .{ .r = &e.driver, .handle = @ptrFromInt(0x300) };
        e.chunk = 256;
        e.window = 4096;
        e.sized = true;
        e.scratch.h = 0x8000000;
        e.scratch.logits = 0x8000000 + (64 << 20);
        e.cache_bytes = 64 << 20;
        e.cache_slots = 0;
        e.kv = try mockKv(a, &e.driver, plan);
        defer freeMockKv(a, &e.kv);
        const h = try Hip.init(ha, e);
        const kept = h.kept();
        const saved = try snap.blank(ha, &e.driver, 64, 0);
        const prompt: [80]u32 = @splat(5);
        var s = try lanes.Stream.init(a, .{ .id = "r", .prompt = &prompt, .max_new = 4, .reuse = .{ .saved = @ptrCast(saved), .at = 64 } });
        defer s.deinit(a);
        Mock.s.fail_launch_at = 1;
        Mock.s.fail_sync_all = true;
        _ = try h.begin(&s);
        try std.testing.expect(s.reuse_failed and s.cached == 0 and saved.in_flight);
        kept.drop(kept.ctx, @ptrCast(saved));
        try std.testing.expect(!Mock.s.freed_while_in_flight and Mock.s.host_frees == 0);
        try std.testing.expectEqual(@as(usize, 1), h.retained.count);
        if (quiesce_at_deinit) Mock.s.fail_sync_all = false;
        h.deinit();
        try std.testing.expectEqual(@as(usize, if (quiesce_at_deinit) 1 else 0), Mock.s.host_frees);
        try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    }
}

test "muse_glimmer hip engine: uploadMeta drains or retains slot ownership on partial H2D failure" {
    const a = std.testing.allocator;
    const toks = [_]u32{ 11, 22 };
    const seg = [_]eng.Segment{.{ .slot = 0, .tokens = &toks, .p0 = 0 }};
    const alt = [_]u32{ 77, 88 };
    const alt_seg = [_]eng.Segment{.{ .slot = 0, .tokens = &alt, .p0 = 0 }};

    const e = try a.create(eng.Engine);
    defer a.destroy(e);
    e.chunk = 256;
    e.window = 4096;
    e.scratch = undefined;
    e.scratch.ids = 0x1000;
    e.scratch.pos = 0x2000;
    e.scratch.slot = 0x3000;
    e.scratch.meta = 0x4000;
    e.scratch.rmeta = 0x5000;
    e.scratch.groups = 0x6000;
    const words_n = @max(256 * 28, @import("plan.zig").Scratch.round_meta_bytes) / 8;
    const host0 = try a.alloc(u64, words_n);
    defer a.free(host0);
    const host1 = try a.alloc(u64, words_n);
    defer a.free(host1);
    const b0 = std.mem.sliceAsBytes(host0);
    const b1 = std.mem.sliceAsBytes(host1);

    // 1. Prompt H2D fails on copy #2 -> stream sync drains copy #1, meta_state stays .free.
    Mock.reset();
    e.driver = Mock.runtime();
    e.stream = .{ .r = &e.driver, .handle = null };
    e.meta_idx = 0;
    e.meta_state = .{ .free, .free };
    e.meta_done = .{ @ptrFromInt(0x10), @ptrFromInt(0x20) };
    e.meta = .{ .{ .r = &e.driver, .bytes = b0 }, .{ .r = &e.driver, .bytes = b1 } };
    Mock.s.fail_h2d_at = 2;
    try std.testing.expectError(error.HipFailed, e.uploadMeta(&seg, toks.len, true, false));
    try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.sync_calls);
    try std.testing.expectEqual(eng.Engine.MetaState.free, e.meta_state[0]);

    // 2. Prompt H2D fails on copy #2 AND stream sync fails -> fallback hipEventRecord marks slot .recorded.
    Mock.reset();
    e.meta_idx = 0;
    e.meta_state = .{ .free, .free };
    Mock.s.fail_h2d_at = 2;
    Mock.s.fail_sync_at = 1;
    try std.testing.expectError(error.HipFailed, e.uploadMeta(&seg, toks.len, true, false));
    try std.testing.expectEqual(eng.Engine.MetaState.recorded, e.meta_state[0]);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.ev_rec_calls);

    // 3. Prompt H2D fails on copy #2 AND both stream sync and fallback event record fail -> slot stays .unverified.
    Mock.reset();
    e.meta_idx = 0;
    e.meta_state = .{ .free, .free };
    Mock.s.fail_h2d_at = 2;
    Mock.s.fail_sync_all = true;
    Mock.s.fail_ev_rec_all = true;
    try std.testing.expectError(error.HipFailed, e.uploadMeta(&seg, toks.len, true, false));
    try std.testing.expectEqual(eng.Engine.MetaState.unverified, e.meta_state[0]);
    try std.testing.expect(Mock.s.in_flight > 0);
    // Slot 1 is still free and can run while slot 0 remains untouched.
    Mock.s.fail_h2d_at = 0;
    Mock.s.fail_ev_rec_all = false;
    try e.uploadMeta(&alt_seg, alt.len, true, false);
    try std.testing.expectEqual(eng.Engine.MetaState.unverified, e.meta_state[0]);
    try std.testing.expectEqual(eng.Engine.MetaState.recorded, e.meta_state[1]);
    // Returning to slot 0 while sync still fails must refuse reuse without overwriting slot 0 or trusting event sync.
    const slot0_ids: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, b0[0..8]));
    try std.testing.expectEqual(@as(i32, 11), slot0_ids[0]);
    const h2d_before = Mock.s.h2d_calls;
    try std.testing.expectError(error.HipFailed, e.uploadMeta(&alt_seg, alt.len, true, false));
    try std.testing.expectEqual(@as(usize, 0), Mock.s.ev_sync_calls);
    try std.testing.expectEqual(h2d_before, Mock.s.h2d_calls);
    try std.testing.expectEqual(@as(i32, 11), slot0_ids[0]);
    try std.testing.expectEqual(eng.Engine.MetaState.unverified, e.meta_state[0]);
    // Once stream sync succeeds, slot 0 drains and becomes reusable.
    Mock.s.fail_sync_all = false;
    try e.uploadMeta(&alt_seg, alt.len, true, false);
    try std.testing.expectEqual(@as(i32, 77), slot0_ids[0]);
    try std.testing.expectEqual(eng.Engine.MetaState.recorded, e.meta_state[0]);
    try std.testing.expectEqual(eng.Engine.MetaState.free, e.meta_state[1]);

    // 4. Decode H2D succeeds then hipEventRecord fails: drains if sync succeeds, else marks .unverified.
    Mock.reset();
    e.meta_idx = 0;
    e.meta_state = .{ .free, .free };
    Mock.s.fail_ev_rec_at = 1;
    try std.testing.expectError(error.HipFailed, e.uploadMeta(&seg, toks.len, false, false));
    try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.sync_calls);
    try std.testing.expectEqual(eng.Engine.MetaState.free, e.meta_state[0]);

    Mock.reset();
    e.meta_idx = 0;
    e.meta_state = .{ .free, .free };
    Mock.s.fail_sync_all = true;
    Mock.s.fail_ev_rec_all = true;
    try std.testing.expectError(error.HipFailed, e.uploadMeta(&seg, toks.len, false, false));
    try std.testing.expectEqual(eng.Engine.MetaState.unverified, e.meta_state[0]);
    try std.testing.expect(Mock.s.in_flight > 0);
}

test "muse_glimmer hip kv: grow allocates before freeing and leaves the admitted pool intact on failure" {
    const a = std.testing.allocator;
    const plan = kv.Plan.of(4096, 256, eng.round_rows, 2, 64);

    // 1. Mid-way allocation failure (5th of 13 full layers): no old buffers freed, 4 new buffers freed, pool unchanged.
    {
        Mock.reset();
        var r = Mock.runtime();
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        var before: [c.layers]u64 = undefined;
        for (k.pools, 0..) |b, li| before[li] = b.base();
        Mock.s.old_dev_cutoff = Mock.s.next_dev;
        Mock.s.fail_dev_alloc_at = 5;

        try std.testing.expectError(error.HipFailed, k.grow(a, &r, 128));
        try std.testing.expect(!Mock.s.double_free);
        try std.testing.expectEqual(@as(usize, 0), Mock.s.freed_old_dev);
        try std.testing.expectEqual(@as(usize, 4), Mock.s.dev_frees);
        try std.testing.expectEqual(@as(u32, 64), k.plan.pages);
        try std.testing.expectEqual(@as(usize, 64), k.total());
        for (k.pools, 0..) |b, li| try std.testing.expectEqual(before[li], b.base());
    }

    // 2. Success: all 13 new buffers allocated strictly before the first old buffer is freed; sliding layers untouched.
    {
        Mock.reset();
        var r = Mock.runtime();
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        var before: [c.layers]u64 = undefined;
        for (k.pools, 0..) |b, li| before[li] = b.base();
        Mock.s.old_dev_cutoff = Mock.s.next_dev;

        try k.grow(a, &r, 128);
        try std.testing.expect(!Mock.s.double_free);
        try std.testing.expectEqual(@as(usize, c.fullLayers()), Mock.s.dev_allocs);
        try std.testing.expectEqual(@as(usize, c.fullLayers()), Mock.s.freed_old_dev);
        try std.testing.expect(Mock.s.first_free_seq > Mock.s.last_alloc_seq);
        try std.testing.expectEqual(@as(u32, 128), k.plan.pages);
        try std.testing.expectEqual(@as(usize, 128), k.total());
        for (k.pools, 0..) |b, li| {
            if (kv.kindOf(li) == .full) {
                try std.testing.expect(b.base() != before[li]);
            } else {
                try std.testing.expectEqual(before[li], b.base());
            }
        }
    }

    // 3. Active lease blocks grow without touching allocations.
    {
        Mock.reset();
        var r = Mock.runtime();
        var k = try mockKv(a, &r, plan);
        defer freeMockKv(a, &k);
        try k.open(0, 64);
        try std.testing.expectError(error.SlotLeased, k.grow(a, &r, 128));
        try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_allocs);
        try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_frees);
    }
}
