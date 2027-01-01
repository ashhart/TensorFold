//! A drafter's wide query groups on a device that records what each launch and copy reads and writes.
const std = @import("std");
const cuda = @import("cuda");
const df = @import("dflash");
const dense = @import("dflash2_ops.zig");
const attention = @import("dflash2_attention.zig");
const t = std.testing;

/// 32 query heads over 2 key heads: a group of 16, twice what one attention launch takes.
const wide: df.config.Config = .{ .variant = .dflash2, .hidden = 256, .intermediate = 512, .layers = 1, .vocab = 1024, .heads = 32, .kv_heads = 2, .head_dim = 128, .target_layers = 4, .block = 8, .mask = 1023, .window = 64, .rank = 16, .topk = 2, .taps = .{ 0, 1, 0, 0, 0, 0, 0, 0 }, .tap_count = 2 };

const Device = struct {
    const Run = struct { q: u64, out: u64, kept: i32, block_x: c_uint };
    var gathers: [8][2]u64 = undefined; // each head-major gather's source and destination
    var gathered: usize = 0;
    var runs: [4]Run = undefined;
    var ran: usize = 0;
    var planes: [8]cuda.abi.Memcpy2D = undefined;
    var copied: usize = 0;
    var small: u64 = 0;
    var kept: i32 = -1;
    const heads: cuda.abi.Function = @ptrFromInt(16);
    const attend: cuda.abi.Function = @ptrFromInt(32);

    fn host(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = std.c.malloc(len) orelse return cuda.abi.error_not_ready;
        return 0;
    }
    fn hostFree(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        std.c.free(p);
        return 0;
    }
    fn up(to: u64, from: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (to == small + dense.at_lens and len == 4) kept = @as(*const i32, @ptrCast(@alignCast(from.?))).*;
        return 0;
    }
    fn copy(m: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        planes[copied] = m.*;
        copied += 1;
        return 0;
    }
    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, x: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        if (f == heads) {
            gathers[gathered] = .{ word(params, 0), word(params, 2) };
            gathered += 1;
        } else {
            runs[ran] = .{ .q = word(params, 0), .out = word(params, 5), .kept = kept, .block_x = x };
            ran += 1;
        }
        return 0;
    }
    fn word(params: ?[*]?*anyopaque, i: usize) u64 {
        return std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(params.?[i].?))[0..8]);
    }
    fn ok(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn event(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(8);
        return 0;
    }
    fn record(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn done(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

test "32 query heads over 2 key heads run as two launches, each over its own half of the queries and of every row" {
    const c = wide;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    inline for (.{ .{ "cuMemHostAlloc", "host" }, .{ "cuMemFreeHost", "hostFree" }, .{ "cuMemcpyHtoDAsync_v2", "up" }, .{ "cuMemcpy2DAsync_v2", "copy" }, .{ "cuLaunchKernel", "launch" }, .{ "cuStreamSynchronize", "ok" }, .{ "cuEventCreate", "event" }, .{ "cuEventRecord", "record" }, .{ "cuEventQuery", "done" }, .{ "cuEventDestroy_v2", "done" } }) |x| @field(d.api, x[0]) = @field(Device, x[1]);
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x1800) };
    defer {
        s.synchronize() catch unreachable;
        cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
    }
    const at = struct {
        fn buffer(on: *const cuda.Driver, ptr: u64, len: usize) cuda.DeviceBuffer {
            return .{ .d = on, .ptr = ptr, .len = len };
        }
    }.buffer;
    const Cache = @typeInfo(@FieldType(dense.Ops, "caches")).pointer.child;
    var keys = [1]cuda.DeviceBuffer{at(&d, 0x10000, 1 << 20)};
    var values = [1]cuda.DeviceBuffer{at(&d, 0x20000, 1 << 20)};
    var caches = [1]Cache{.{ .keys = &keys, .values = &values, .end = 5, .open = true }};
    var o: dense.Ops = .{ .a = t.allocator, .t = undefined, .c = c, .caches = &caches, .cap = dense.ringRows(c) };
    o.t.d = &d;
    o.t.s = s;
    o.scratch = at(&d, 0x1000000, 64 << 20);
    o.small = at(&d, 0x30000, 1 << 16);
    o.gather = at(&d, 0x40000, 1 << 20);
    o.heads_fn = .{ .d = &d, .handle = Device.heads };
    o.attention = .{ .mod = undefined, .fn_ = .{ .d = &d, .handle = Device.attend } };
    Device.small = o.small.ptr;

    const y: u64 = 0x9000000;
    try attention.attend(&o, &.{.{ .cache = 1, .begin = 0, .end = 5 }}, 0, c.block, 0x5000, 0x6000, 0x7000, y);

    try t.expectEqual(@as(usize, 5), Device.gathered); // the block's q, k and v, then the kept keys and values
    for ([_]u64{ 0x5000, 0x6000, 0x7000, keys[0].ptr, values[0].ptr }, Device.gathers[0..5]) |from, g| try t.expectEqual(from, g[0]);
    try t.expectEqual(@as(usize, 2), Device.ran);
    try t.expectEqual(@as(usize, 4), Device.copied);
    const cell: u64 = 8 * c.head_dim * 2; // one launch's eight queries of a key head, in one row
    for (Device.runs[0..2], 0..) |run, part| {
        try t.expectEqual(@as(i32, 5), run.kept);
        try t.expectEqual(@as(c_uint, 8 * 32), run.block_x);
        const in = Device.planes[2 * part];
        const back = Device.planes[2 * part + 1];
        try t.expectEqual(run.q, in.dst);
        try t.expectEqual(run.out, back.src);
        try t.expectEqual(Device.gathers[0][1] + part * c.block * cell, in.src); // head-major: a head's rows together
        try t.expectEqual(y + part * cell, back.dst); // row-major: a row's heads together
        for ([_]cuda.abi.Memcpy2D{ in, back }) |m| try t.expectEqual(c.block * c.kv_heads * cell, m.width * m.height);
        try t.expectEqual([2]usize{ 2 * c.block * cell, 2 * cell }, .{ in.src_pitch, back.dst_pitch });
    }
}

test "a drafter whose query heads no launches of eight share evenly is refused before its modules load" {
    var g: df.weights.Graph = undefined;
    g.config = wide;
    g.config.heads = 9;
    g.config.kv_heads = 1;
    var on: dense.Target = undefined;
    on.hidden = wide.hidden;
    on.vocab = wide.vocab;
    on.head = cuda.modelopt.bf16Weight(4096, wide.vocab, wide.hidden);
    try t.expectError(error.DraftOperatorShape, dense.Ops.init(t.allocator, on, &g, 1, .bf16_reference));
}

test "a drafter copies a bf16 head where its family asks for it, and drafts on the copy it made" {
    var on: dense.Target = undefined;
    on.head = cuda.modelopt.bf16Weight(4096, wide.vocab, wide.hidden);
    on.round_head = false;
    try t.expectEqual(null, on.copied());
    on.round_head = true;
    try t.expectEqual(on.head, on.copied().?);
    var caches: [0]@typeInfo(@FieldType(dense.Ops, "caches")).pointer.child = .{};
    var o: dense.Ops = .{ .a = t.allocator, .t = on, .c = wide, .caches = &caches, .cap = 0 };
    try t.expectEqual(on.head, o.draftHead());
    const made = cuda.nvfp4.weight(0x9000, 0xa000, 1, wide.vocab, wide.hidden);
    o.head_copy = made;
    try t.expectEqual(made, o.draftHead());
    on.head = made;
    try t.expectEqual(null, on.copied());
}

test "every matrix of a drafter rounds in its upload buffer, down to one tap and up to a wide selector" {
    var c = wide;
    for ([_][5]u32{ .{ 2688, 7168, 1, 256, 32 }, .{ 2688, 7168, 5, 256, 32 }, .{ 2560, 64, 1, 256, 32 }, .{ 2688, 1344, 1, 4096, 16 }, .{ 512, 64, 1, 256, 4 } }) |s| {
        c.hidden, c.intermediate, c.tap_count, c.rank, c.heads = s;
        for ([_]u32{ 2 * c.intermediate, c.tapWidth(), c.qWidth(), c.kvWidth(), c.dynamicWidth(), c.rank, 1024 }) |other| {
            try t.expect(@import("nvfp4_draft.zig").stageBytes(c.hidden, other) <= dense.stageBytes(c));
        }
    }
}
