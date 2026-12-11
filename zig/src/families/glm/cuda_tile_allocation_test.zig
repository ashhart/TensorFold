//! Exercise the real tiler at the CUDA allocator boundary against the frozen main production implementation.
const std = @import("std");
const cuda = @import("cuda");
const actual = @import("cuda_tile.zig");
const baseline = @import("cuda_tile_main_test.zig");
const mm = @import("cuda_mm.zig");
const ranks = @import("cuda_ranks.zig");
const Weights = @import("cuda_weights.zig").Weights;
const t = std.testing;
const recording = @import("cuda_tile_record_test.zig");
const Record = recording.Record;
const Trace = recording.Trace;
fn run(comptime Tiler: type, n: usize, hidden: usize, settings: ranks.Settings) !Trace {
    Record.begin(.none);
    var d = Record.driver();
    defer Record.cleanup(&d);
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    var kernels: mm.Kernels = undefined;
    kernels.tile = .{ .d = &d, .handle = @ptrFromInt(1) };
    kernels.tile12 = .{ .d = &d, .handle = @ptrFromInt(2) };
    kernels.pdl = false;
    var w: Weights = .{ .gpa = t.allocator, .config = undefined, .share = undefined };
    w.config.hidden = @intCast(hidden);
    w.share.vocab = .{ .lo = 0, .hi = n };
    w.head = .{ .bf16 = if (n == 0) 0 else 0x1000 };
    var packs: mm.Packed = .{};
    defer t.allocator.free(packs.ptrs);
    defer t.allocator.free(packs.bits);
    const tiler: Tiler = .{ .gpa = t.allocator, .mk = &kernels, .s = .{ .d = &d, .handle = null }, .d = &d, .enabled = settings.tiled, .dense = settings.dense_bits, .head = settings.head_bits, .packs = &packs };
    try tiler.apply(&w);
    return Record.trace;
}
fn same(a: Trace, b: Trace) !void {
    if (a.count != b.count) std.debug.print("main allocation trace: {any}\ncurrent allocation trace: {any}\n", .{ a.events[0..a.count], b.events[0..b.count] });
    try t.expectEqual(a.count, b.count);
    for (a.events[0..a.count], b.events[0..b.count]) |x, y| try t.expectEqualDeep(x, y);
    try t.expectEqual(a.launches, b.launches);
}
test "GLM tiler allocations: unset widths match main's exact allocation and free order" {
    const Env = struct {
        fn get(_: [:0]const u8) ?[]const u8 {
            return null;
        }
    };
    var problem: []const u8 = "";
    const settings = try ranks.Settings.read(&Env.get, &problem);
    try t.expectEqual(@as(u8, 16), settings.dense_bits);
    try t.expectEqual(@as(u8, 16), settings.head_bits);
    for ([_]usize{ 64, 128, 256, 0 }) |n| for ([_]usize{ 64, 128 }) |hidden| {
        const main = try run(baseline.Tiler, n, hidden, settings);
        const current = try run(actual.Tiler, n, hidden, settings);
        try same(main, current);
        try t.expectEqual(@as(usize, if (n == 0) 0 else 2), main.count);
        if (n != 0) {
            try t.expectEqual(n * hidden * 2, main.events[0].bytes);
            try t.expectEqual(@as(usize, 1), main.launches);
        }
    };
}
test "GLM tiler allocations: only an eligible width12 linear obtains the raw counter" {
    const settings: ranks.Settings = .{ .head_bits = 12 };
    const selected = try run(actual.Tiler, 128, 128, settings);
    try t.expectEqual(@as(usize, 4), selected.count);
    try t.expect(selected.events[0].kind == .alloc);
    try t.expectEqual(@as(usize, 128 * 128 * 2), selected.events[0].bytes);
    try t.expectEqual(@as(usize, 4), selected.events[1].bytes);
    try t.expect(selected.events[2].kind == .free);
    try t.expectEqual(@as(usize, 4), selected.events[2].bytes);
    const empty = try run(actual.Tiler, 0, 128, settings);
    try t.expectEqual(@as(usize, 0), empty.count);
}
test "GLM tiler allocations: a dense12 setting without a dense linear adds no counter" {
    const main = try run(baseline.Tiler, 128, 128, .{});
    const current = try run(actual.Tiler, 128, 128, .{ .dense_bits = 12 });
    try same(main, current);
}

const Shape = struct { ptr: u64, n: usize, codes: usize, slots: usize, room: usize, grid16: u32 };
const shapes = [_]Shape{
    .{ .ptr = 0x1000, .n = 128, .codes = 12288, .slots = 256, .room = 30, .grid16 = 2 },
    .{ .ptr = 0x2000, .n = 64, .codes = 6144, .slots = 128, .room = 15, .grid16 = 1 },
    .{ .ptr = 0x3000, .n = 128, .codes = 12288, .slots = 256, .room = 30, .grid16 = 2 },
    .{ .ptr = 0x4000, .n = 64, .codes = 6144, .slots = 128, .room = 15, .grid16 = 1 },
    .{ .ptr = 0x5000, .n = 96, .codes = 9216, .slots = 192, .room = 22, .grid16 = 2 },
};
fn mixed(dense: u8, head: u8, failure: recording.Failure) !recording.Snapshot {
    Record.begin(failure);
    var d = Record.driver();
    defer Record.cleanup(&d);
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    var kernels: mm.Kernels = undefined;
    kernels.tile = .{ .d = &d, .handle = @ptrFromInt(1) };
    kernels.tile12 = .{ .d = &d, .handle = @ptrFromInt(2) };
    kernels.pdl = false;
    var layers: [2]@import("cuda_weights.zig").Layer = undefined;
    for (&layers, 0..) |*l, i| {
        var mla: @import("cuda_dsa_block.zig").Layer = undefined;
        mla.proj = .{ .bf16 = 0 };
        mla.proj_columns = null;
        mla.q_b = .{ .bf16 = 0 };
        mla.o = .{ .bf16 = 0 };
        mla.dims = 64;
        mla.q_lora = 64;
        mla.lw = 64;
        mla.qk = 64;
        mla.dv = 64;
        mla.heads = 1;
        mla.rope = 0;
        mla.index.kw = .{ .bf16 = 0 };
        mla.index.qb = .{ .bf16 = 0 };
        mla.index.qb_columns = null;
        mla.index.d = 64;
        mla.index.heads = 1;
        l.mixer = .{ .mla = mla };
        l.ffn = .{ .dense = .{ .w = .{ .bf16 = .{ .gu = shapes[2 * i].ptr, .down = shapes[2 * i + 1].ptr } }, .width = 64, .dims = 64, .limit = 0 } };
    }
    var w: Weights = .{ .gpa = t.allocator, .config = undefined, .share = undefined, .layers = &layers };
    w.config.hidden = 64;
    w.share.vocab = .{ .lo = 0, .hi = 96 };
    w.head = .{ .bf16 = shapes[4].ptr };
    var packs: mm.Packed = .{};
    defer t.allocator.free(packs.ptrs);
    defer t.allocator.free(packs.bits);
    const tiler: actual.Tiler = .{ .gpa = t.allocator, .mk = &kernels, .s = .{ .d = &d, .handle = @ptrFromInt(0x55) }, .d = &d, .enabled = true, .dense = dense, .head = head, .packs = &packs };
    var err: ?anyerror = null;
    tiler.apply(&w) catch |e| {
        err = e;
    };
    var out = Record.snapshot();
    out.err = err;
    out.packed_count = packs.ptrs.len;
    return out;
}
fn clean(s: recording.Snapshot) !void {
    try t.expectEqual(@as(usize, 0), s.live);
    try t.expectEqual(@as(usize, 0), s.bad_frees);
    try t.expectEqual(@as(usize, 0), s.unsafe_frees);
}
fn isTwelve(dense: u8, head: u8, i: usize) bool {
    return (if (i == 4) head else dense) == 12;
}
test "GLM tiler allocations: the allocator refuses duplicate and unowned frees" {
    Record.begin(.none);
    var ptr: u64 = 0;
    try t.expectEqual(@as(c_int, 0), Record.alloc(&ptr, 4));
    try t.expectEqual(@as(usize, 1), Record.liveCount());
    try t.expectEqual(@as(c_int, 0), Record.free(ptr));
    try t.expectEqual(@as(usize, 0), Record.liveCount());
    try t.expectEqual(cuda.abi.error_not_ready, Record.free(ptr));
    try t.expectEqual(cuda.abi.error_not_ready, Record.free(0x76543210));
    try t.expectEqual(@as(usize, 2), Record.snapshot().bad_frees);
}
test "GLM tiler allocations: mixed linears retain reset, launch and copy arguments" {
    for ([_]u8{ 12, 16 }) |dense| for ([_]u8{ 16, 12 }) |head| {
        const s = try mixed(dense, head, .none);
        try t.expect(s.err == null);
        try clean(s);
        var counter: u64 = 0;
        var linear: usize = 0;
        var copies: usize = 0;
        var resets: usize = 0;
        var downloads: usize = 0;
        for (s.calls[0..s.count]) |c| switch (c.kind) {
            .alloc => {
                if (c.bytes == 4) counter = c.ptr else try t.expectEqual(@as(usize, 16384), c.bytes);
            },
            .reset => {
                resets += 1;
                try t.expectEqual(counter, c.ptr);
                try t.expectEqual(@as(u8, 0), c.value);
                try t.expectEqual(@as(usize, 4), c.bytes);
                try t.expectEqual(@as(usize, 0x55), c.stream);
            },
            .launch => {
                try t.expect(linear < shapes.len);
                const sh = shapes[linear];
                const twelve = isTwelve(dense, head, linear);
                try t.expectEqual(@as(usize, if (twelve) 2 else 1), c.function);
                const args: [8]u64 = if (twelve) .{ sh.ptr, 0x10000000, 0x10000000 + sh.codes, 0x10000000 + sh.codes + sh.slots, counter, sh.n, 64, sh.room } else .{ sh.ptr, 0x10000000, sh.n, 64, 0, 0, 0, 0 };
                try t.expectEqualDeep(args, c.args);
                try t.expectEqualDeep([3]u32{ if (twelve) 1 else sh.grid16, 1, 1 }, c.grid);
                try t.expectEqualDeep([3]u32{ 256, 1, 1 }, c.block);
                try t.expectEqual(@as(u32, 0), c.shared);
                try t.expectEqual(@as(usize, 0x55), c.stream);
                try t.expect(c.extra_none);
                linear += 1;
            },
            .copy => {
                try t.expect(linear > 0);
                const sh = shapes[linear - 1];
                try t.expectEqual(sh.ptr, c.ptr);
                try t.expectEqual(@as(u64, 0x10000000), c.src);
                try t.expectEqual(if (isTwelve(dense, head, linear - 1)) sh.codes + sh.slots else sh.n * 64 * 2, c.bytes);
                try t.expectEqual(@as(usize, 0x55), c.stream);
                copies += 1;
            },
            .download => {
                try t.expectEqual(counter, c.ptr);
                try t.expectEqual(@as(usize, 4), c.bytes);
                try t.expect(c.host != 0);
                downloads += 1;
            },
            .sync => try t.expectEqual(@as(usize, 0x55), c.stream),
            .context_sync => return error.UnexpectedContextWait,
            .free => {},
        };
        const packed_count: usize = (if (dense == 12) @as(usize, 4) else 0) + @intFromBool(head == 12);
        try t.expectEqual(@as(usize, 5), linear);
        try t.expectEqual(@as(usize, 5), copies);
        try t.expectEqual(packed_count, resets);
        try t.expectEqual(packed_count, downloads);
        try t.expectEqual(packed_count, s.packed_count);
    };
}
test "GLM tiler allocations: one lazy counter is reused and drained" {
    for ([_]u8{ 12, 16 }) |dense| for ([_]u8{ 16, 12 }) |head| {
        const s = try mixed(dense, head, .none);
        try t.expect(s.err == null);
        try clean(s);
        var counter: u64 = 0;
        var allocated: usize = 0;
        var launches: usize = 0;
        var resets: usize = 0;
        var consumed: usize = 0;
        var first_free: ?usize = null;
        for (s.calls[0..s.count], 0..) |c, i| switch (c.kind) {
            .alloc => if (c.bytes == 4) {
                allocated += 1;
                counter = c.ptr;
                try t.expectEqual(@as(usize, if (dense == 12) 0 else 4), launches);
            },
            .reset => {
                try t.expectEqual(counter, c.ptr);
                resets += 1;
            },
            .launch => {
                launches += 1;
                if (c.function == 2) {
                    consumed += 1;
                    try t.expectEqual(consumed, resets);
                    try t.expectEqual(counter, c.args[4]);
                    try t.expect(i > 0 and s.calls[i - 1].kind == .reset);
                }
            },
            .download => try t.expect(i > 0 and s.calls[i - 1].kind == .sync and s.calls[i - 1].result == 0),
            .free => {
                if (first_free == null) first_free = i;
            },
            else => {},
        };
        const any = dense == 12 or head == 12;
        try t.expectEqual(@as(usize, @intFromBool(any)), allocated);
        const f = first_free orelse return error.MissingFree;
        try t.expect(f > 0 and s.calls[f - 1].kind == .sync and s.calls[f - 1].result == 0);
        try t.expectEqual(@as(usize, if (any) 2 else 1), s.count - f);
        if (any) try t.expectEqual(counter, s.calls[f].ptr);
        try t.expectEqual(@as(u64, 0x10000000), s.calls[s.count - 1].ptr);
    };
}
fn failedAndRetry(failure: recording.Failure) !void {
    const s = try mixed(12, 16, failure);
    try t.expectEqual(@as(?anyerror, error.NotReady), s.err);
    try clean(s);
    try t.expectEqual(@as(usize, if (failure == .drain_wait) 2 else 1), s.failure_hits);
    var failed: ?usize = null;
    var drained: ?usize = null;
    var frees: usize = 0;
    var contexts: usize = 0;
    var launches: usize = 0;
    for (s.calls[0..s.count], 0..) |c, i| {
        if (c.result != 0 and failed == null) failed = i;
        if (c.kind == .launch and c.function == 2) launches += 1;
        if (failed != null and (c.kind == .sync or c.kind == .context_sync) and c.result == 0) drained = i;
        if (c.kind == .context_sync) contexts += 1;
        if (c.kind == .free) {
            try t.expect(failed != null and drained != null and drained.? > failed.? and i > drained.?);
            frees += 1;
        }
    }
    try t.expect(failed != null);
    try t.expectEqual(@as(usize, if (failure == .counter_alloc) 1 else 2), frees);
    try t.expectEqual(@as(usize, @intFromBool(failure == .drain_wait)), contexts);
    if (failure == .later_launch) try t.expectEqual(@as(usize, 2), launches);
    const retry = try mixed(12, 16, .none);
    try t.expect(retry.err == null);
    try clean(retry);
    try t.expectEqual(@as(usize, 4), retry.packed_count);
    try t.expectEqual(@as(usize, 0), retry.failure_hits);
}
test "GLM tiler allocations: injected enqueue failures drain scratch and permit a retry" {
    for ([_]recording.Failure{ .counter_alloc, .reset, .launch, .later_launch }) |failure| try failedAndRetry(failure);
}
test "GLM tiler allocations: failed wait or download drains before free and permits a retry" {
    for ([_]recording.Failure{ .wait, .download, .drain_wait }) |failure| try failedAndRetry(failure);
}
