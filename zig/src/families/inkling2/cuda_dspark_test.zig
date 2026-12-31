//! Host invariants for Inkling 2 Mini's CUDA DSpark drafter: reserve growth, scratch clears and unwind drains.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("loop_engine.zig");
const dspark = @import("dspark.zig");
const dsp = @import("dspark_ops.zig");
const ops = @import("ops.zig");

const Drafter = @import("cuda_dspark.zig").Drafter;

test "Drafter.reserve sizes the partials the server's stream count asks for, with rollback" {
    const Sync = struct {
        const abi = cuda.abi;
        const Cleared = struct { ptr: abi.DevicePtr, bytes: usize, stream: usize };
        var calls: usize = 0;
        var ctx_calls: usize = 0;
        var fail_stream = false;
        var fail_clear_after: usize = std.math.maxInt(usize);
        var clear_calls: usize = 0;
        var cleared: std.ArrayList(Cleared) = .empty;
        fn clear(p: abi.DevicePtr, _: u8, bytes: usize, s: abi.Stream) callconv(.c) abi.Result {
            clear_calls += 1;
            if (clear_calls > fail_clear_after) return abi.error_not_ready;
            cleared.append(std.testing.allocator, .{ .ptr = p, .bytes = bytes, .stream = if (s) |h| @intFromPtr(h) else 0 }) catch return abi.error_not_ready;
            return abi.success;
        }
        fn covers(b: cuda.DeviceBuffer, stream: usize) bool {
            for (cleared.items) |m|
                if (m.ptr == b.ptr and m.bytes >= b.len and m.stream == stream) return true;
            return false;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            calls += 1;
            return if (fail_stream) abi.error_not_ready else abi.success;
        }
        fn ctxSync() callconv(.c) abi.Result {
            ctx_calls += 1;
            return abi.success;
        }
        fn name(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
            out.* = "mock";
            return 0;
        }
    };
    const Hook = struct {
        allocs: usize = 0,
        frees: usize = 0,
        bytes: usize = 0,
        live: i64 = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.allocs += 1;
            h.bytes += len;
            h.live += 1;
            const p = h.next;
            h.next += std.mem.alignForward(u64, len, 512);
            return p;
        }
        fn free(ctx: *anyopaque, _: u64) bool {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            h.frees += 1;
            h.live -= 1;
            return true;
        }
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuStreamSynchronize = Sync.sync;
    driver.api.cuCtxSynchronize = Sync.ctxSync;
    driver.api.cuMemsetD8Async = Sync.clear;
    driver.api.cuGetErrorName = Sync.name;
    driver.api.cuGetErrorString = Sync.name;
    const w_proj: dspark.Proj = .{
        .qkv = cuda.modelopt.bf16Weight(0, dspark.query + 2 * dspark.kv, dspark.hidden),
        .ctx_kv = cuda.modelopt.bf16Weight(0, 2 * dspark.kv, dspark.hidden),
        .o = cuda.modelopt.bf16Weight(0, dspark.hidden, dspark.query),
        .gu = cuda.modelopt.bf16Weight(0, 2 * dspark.inter, dspark.hidden),
        .down = cuda.modelopt.bf16Weight(0, dspark.hidden, dspark.inter),
    };
    const w: dspark.Weights = .{
        .proj = .{ w_proj, w_proj, w_proj },
        .norms = undefined,
        .alpha = 0,
        .dflare = 0,
        .mask = 0,
        .norm = 0,
        .hidden_w = 0,
        .hidden_b = 0,
        .markov = 0,
        .rnn = 0,
        .rnn_b = 0,
        .unembed = cuda.modelopt.bf16Weight(0, 200_058, dspark.hidden),
    };
    var tw: @import("loop_weights.zig").Weights = undefined;
    const config = @import("config.zig");
    const plan = @import("plan.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    tw.c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var precisions: [24]plan.Precision = @splat(.nvfp4);
    tw.p = try plan.build(&tw.c.text, &precisions);
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false;
    const drv: *const cuda.Driver = @ptrFromInt(0x1000);
    const dk: *const dsp.Kernels = @ptrFromInt(0x2000);
    const glue: *const ops.Kernels = @ptrFromInt(0x3000);
    const target: dspark.Target = .{ .w = &tw, .lane = &lane, .unembed = w.unembed };
    var rec: Hook = .{};
    const prev = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Hook.alloc, .free = Hook.free });
    defer cuda.memory.setHook(prev);
    {
        var kernels: engine.Kernels = undefined;
        var model: engine.Model = .{
            .gpa = std.testing.allocator,
            .d = &driver,
            .w = &tw,
            .context = 8192,
            .layout = try @import("loop.zig").CacheLayout.init(&tw.c.text, &tw.p, 8192),
            .n_slots = 4,
        };
        model.caches = try cuda.DeviceBuffer.alloc(&driver, model.stride() * model.n_slots);
        defer model.caches.free();
        var d: Drafter = .{
            .gpa = std.testing.allocator,
            .io = std.testing.io,
            .d = &driver,
            .s = .{ .d = &driver, .handle = @ptrFromInt(16) },
            .kernels = &kernels,
            .target = &model,
            .context = 8192,
            .lane = lane,
            .weights = w,
            .head = try dspark.Head.init(std.testing.allocator, drv, &w, dk, glue, target, 8192),
            .n_shared = 1, // Isolate partials growth from pricing until the fault checks below.
        };
        var head_live = true;
        defer {
            if (head_live) d.head.deinit(std.testing.allocator);
            d.entries.deinit(d.gpa);
            Sync.cleared.deinit(std.testing.allocator);
        }
        try std.testing.expectEqual(@as(usize, 1), d.head.po_streams);
        const partials = dspark.Head.partialsPerStream(8192);
        const one = Drafter.streamBytes(8192);
        try std.testing.expectEqual(partials, one - (one - partials));
        // The first grow past the reserved stream synchronizes the stream, then replaces the buffers.
        const bytes_before = rec.bytes;
        const frees_before = rec.frees;
        try d.reserve(4);
        try std.testing.expectEqual(@as(usize, 1), Sync.calls);
        try std.testing.expectEqual(@as(usize, 4), d.head.po_streams);
        try std.testing.expectEqual(4 * partials, rec.bytes - bytes_before);
        try std.testing.expectEqual(frees_before + 2, rec.frees);
        // A re-reserve at or below the count is a no-op; a stream count past the cap is refused by name.
        const allocs_after = rec.allocs;
        try d.reserve(1);
        try d.reserve(4);
        try std.testing.expectEqual(allocs_after, rec.allocs);
        try std.testing.expectError(error.Inkling2TooManyStreams, d.reserve(engine.max_slots + 1));
        // A failed growth rolls back: the prior buffers stay, and no allocation leaks.
        const live_before = rec.live;
        const used_before = cuda.memory.usage(false).device;
        const maxc = d.head.cap / dsp.chunk + 2;
        const grow_bytes: u64 = @as(u64, engine.max_slots) * maxc * dspark.rows * 24 * dsp.head_dim * 4;
        const prev_lim = try cuda.memory.setAllocationLimit(used_before + grow_bytes);
        defer _ = cuda.memory.setAllocationLimit(prev_lim) catch {};
        try std.testing.expectError(error.OutOfDeviceMemory, d.reserve(engine.max_slots));
        try std.testing.expectEqual(@as(usize, 4), d.head.po_streams);
        try std.testing.expectEqual(live_before, rec.live);
        _ = try cuda.memory.setAllocationLimit(prev_lim);
        // The cap itself fits, so the whole server range reserves.
        try d.reserve(engine.max_slots);
        try std.testing.expectEqual(@as(usize, engine.max_slots), d.head.po_streams);

        d.n_shared = 0;
        Sync.fail_clear_after = Sync.clear_calls;
        try std.testing.expectError(error.NotReady, d.reserve(4));
        try std.testing.expectEqual(@as(usize, 0), d.n_shared);
        Sync.fail_clear_after = std.math.maxInt(usize);
        const live = rec.live;
        const syncs = Sync.calls;
        const on: usize = if (d.s.handle) |h| @intFromPtr(h) else 0;
        for (1..dspark.rows + 1) |context| {
            d.context = @intCast(context);
            Sync.cleared.clearRetainingCapacity();
            var ctx = try d.scratch(dspark.absorb_rows);
            defer ctx.deinit();
            try std.testing.expect(ctx.end > ctx.from and ctx.end + dspark.rows <= ctx.rings[1]);
            // draftMany attends each ring's slots and newest: a skipped clear leaves them uncovered.
            for (ctx.k, ctx.v) |k, v| {
                try std.testing.expect(Sync.covers(k, on));
                try std.testing.expect(Sync.covers(v, on));
            }
            try std.testing.expect(Sync.covers(ctx.newest, on));
        }
        // A failed clear unwinds through the stream drain; a failed stream sync falls back to the context.
        Sync.fail_clear_after = Sync.clear_calls;
        try std.testing.expectError(error.NotReady, d.holdMs(1, 1));
        try std.testing.expectEqual(live, rec.live);
        try std.testing.expect(Sync.calls > syncs);
        Sync.fail_stream = true;
        var ctx_syncs = Sync.ctx_calls;
        try std.testing.expectError(error.NotReady, d.holdMs(1, 1));
        try std.testing.expectEqual(live, rec.live);
        try std.testing.expect(Sync.ctx_calls > ctx_syncs);
        // A late init failure (a dead warm pass with the head up) drains, then frees the head.
        try std.testing.expectError(error.NotReady, d.warm());
        const frees_at_unwind = rec.frees;
        ctx_syncs = Sync.ctx_calls;
        d.unwindInit();
        head_live = false;
        try std.testing.expect(rec.frees > frees_at_unwind);
        try std.testing.expect(Sync.ctx_calls > ctx_syncs);
    }
    try std.testing.expectEqual(rec.allocs, rec.frees);
}
