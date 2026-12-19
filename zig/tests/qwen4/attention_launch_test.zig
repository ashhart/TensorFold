//! Geometry and real launch ABI are recorded for Q24/KV4; no attention arithmetic or device is executed here.
const std = @import("std");
const cuda = @import("cuda");
const family = @import("qwen4").family;
const qsa = family.cuda_attention;
const K = qsa.Kernels(cuda);
const T = std.testing;
const Trace = struct {
    var live: usize = 0;
    var calls: usize = 0;
    var fail_at: ?usize = null;
    var fail_drain = false;
    var seen: [K.names.len]bool = @splat(false);
    var stride: c_int = 525;
    var chunks: c_int = 5;
    var sparse: c_int = 1;
    var compact = false;
    var expected_rows: c_uint = 3;
    var expected_pool_blocks: c_uint = 0;
    var expected_delta: c_int = 0;
    var expected_pre_tail: usize = 0;
    var expected_src_ptr: u64 = 0;
    var expected_stage_ptr: u64 = 0;
    var expected_pooled_ptr: u64 = 0;
    var expected_pos_ptr: u64 = 0;
    fn load(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        live += 1;
        out.* = @ptrFromInt(0x100 + live);
        return 0;
    }
    fn unload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        live -= 1;
        return 0;
    }
    fn function(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
        for (K.names, 0..) |n, i| if (std.mem.eql(u8, n, std.mem.span(name))) {
            out.* = @ptrFromInt(i + 1);
            return 0;
        };
        return cuda.abi.error_not_found;
    }
    fn attribute(out: *c_int, _: cuda.abi.FunctionAttribute, f: cuda.abi.Function) callconv(.c) cuda.abi.Result {
        out.* = if (fail_at == @intFromPtr(f) - 1) 64 else 1024;
        return 0;
    }
    fn setAttribute(_: cuda.abi.Function, _: cuda.abi.FunctionAttribute, value: c_int) callconv(.c) cuda.abi.Result {
        std.debug.assert(value == 26624);
        return 0;
    }
    fn drain(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return if (fail_drain) cuda.abi.error_not_ready else 0;
    }
    fn arg(comptime V: type, args: ?[*]?*anyopaque, i: usize) V {
        return @as(*const V, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn integer(args: ?[*]?*anyopaque, i: usize, want: c_int) void {
        std.debug.assert(arg(c_int, args, i) == want);
    }
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const i = @intFromPtr(f) - 1;
        seen[i] = true;
        calls += 1;
        std.debug.assert(by == 1 and bz == 1 and gx > 0 and gy > 0 and gz > 0);
        switch (i) {
            0 => {
                const want_gy: c_uint = if (compact) 32 else 33;
                std.debug.assert(gx == expected_rows and gy == want_gy and bx == 256);
                integer(args, 12, 14976);
                integer(args, 13, 24);
                integer(args, 14, 4);
                integer(args, 15, 4);
                integer(args, 16, 128);
                integer(args, 17, 32);
            },
            1 => {
                std.debug.assert(!compact and gx == 2 and bx == 128);
                integer(args, 6, 3);
                integer(args, 7, 128);
                integer(args, 8, 32);
                integer(args, 9, 4);
            },
            2 => {
                std.debug.assert(gx == expected_rows and gy == @as(c_uint, @intCast(@divTrunc(stride + 63, 64))) and bx == 256);
                integer(args, 4, stride);
                integer(args, 5, 4);
                integer(args, 6, 4);
                integer(args, 7, 512);
            },
            3 => {
                std.debug.assert(gx == expected_rows and bx == 1024);
                integer(args, 5, stride);
                integer(args, 6, 2052);
                integer(args, 7, 512);
                integer(args, 8, 4);
            },
            4 => {
                std.debug.assert(gx == expected_rows and gy == 4 and gz == @as(c_uint, @intCast(chunks)) and bx == 128 and shared == 26624);
                integer(args, 10, 24);
                integer(args, 11, 4);
                integer(args, 12, 6);
                integer(args, 14, chunks);
                integer(args, 16, 2052);
                integer(args, 17, sparse);
            },
            5 => {
                std.debug.assert(gx == expected_rows and gy == 24 and bx == 256);
                integer(args, 7, 24);
                integer(args, 8, 4);
                integer(args, 9, 6);
                integer(args, 11, chunks);
                integer(args, 12, sparse);
            },
            6 => {
                std.debug.assert(gx == expected_rows and gy == 24 and bx == 256);
                integer(args, 4, 14976);
                integer(args, 5, 24);
            },
            7 => {
                std.debug.assert(compact and gx == expected_pool_blocks and gy == 1 and bx == 128);
                std.debug.assert(arg(u64, args, 0) == expected_stage_ptr);
                std.debug.assert(arg(u64, args, 1) == expected_pooled_ptr);
                std.debug.assert(arg(u64, args, 2) == expected_pos_ptr + 4);
                integer(args, 6, @intCast(expected_rows));
                integer(args, 7, 128);
                integer(args, 8, 32);
                integer(args, 9, 4);
                std.debug.assert(arg(u64, args, 10) == expected_pos_ptr + 4);
                integer(args, 11, 0);
                integer(args, 12, expected_delta);
            },
            8 => {
                std.debug.assert(compact and gx == 1 and gy == expected_rows and bx == 256);
                std.debug.assert(arg(u64, args, 0) == expected_src_ptr + (14976 - 128) * 2);
                std.debug.assert(arg(c_longlong, args, 1) == 14976);
                std.debug.assert(arg(u64, args, 2) == expected_stage_ptr + expected_pre_tail * 128 * 2);
                std.debug.assert(arg(c_longlong, args, 3) == 128);
                integer(args, 4, 128);
            },
            else => unreachable,
        }
        if (i != 4) std.debug.assert(shared == 0);
        return 0;
    }
};
fn driver() cuda.Driver {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleLoadData = Trace.load;
    d.api.cuModuleUnload = Trace.unload;
    d.api.cuModuleGetFunction = Trace.function;
    d.api.cuFuncGetAttribute = Trace.attribute;
    d.api.cuFuncSetAttribute = Trace.setAttribute;
    d.api.cuStreamSynchronize = Trace.drain;
    d.api.cuLaunchKernel = Trace.launch;
    return d;
}
test "Qwen4 QSA launch: native Q24 KV4 geometry and seven real launch ABIs; all refusals precede writes" {
    const mock_ctx: cuda.abi.Context = @ptrFromInt(0x4100);
    const prior_ctx = cuda.launch.currentContext();
    try cuda.launch.retainSharedOptin(mock_ctx, 98_304);
    defer _ = cuda.launch.releaseSharedOptin(mock_ctx);
    cuda.launch.setCurrentContext(mock_ctx);
    defer cuda.launch.setCurrentContext(prior_ctx);
    var d = driver();
    const s = cuda.Stream.borrowed(&d, null);
    const image: [8]u8 align(8) = @splat(1);
    var k = try K.load(&d, &image, &image);
    const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
    const p: qsa.Call = .{ .rows = 3, .start = 2100, .capacity = 4096, .eps = 1e-6 };
    const z = try qsa.sizes(g, p);
    var buffers: [23]cuda.DeviceBuffer = undefined;
    var views: [23]K.View = undefined;
    for (&buffers, &views, z.bytes, 0..) |*buffer, *v, n, i| {
        buffer.* = .{ .d = &d, .ptr = (i + 1) * 0x1000000, .len = n };
        v.* = .{ .buffer = buffer, .len = n };
    }
    try k.encode(s, g, p, views);
    for (Trace.seen[0..7]) |seen| try T.expect(seen);
    try T.expect(!Trace.seen[7] and !Trace.seen[8]);
    const cases = [_]struct { live: usize, stride: c_int, chunks: c_int, sparse: bool }{
        .{ .live = 3, .stride = 1, .chunks = 1, .sparse = false },
        .{ .live = 2051, .stride = 512, .chunks = 5, .sparse = false },
        .{ .live = 2052, .stride = 513, .chunks = 5, .sparse = true },
        .{ .live = 4096, .stride = 1024, .chunks = 5, .sparse = true },
    };
    for (cases) |case| {
        var live_call = p;
        live_call.start = case.live - p.rows;
        const live_sizes = try qsa.sizes(g, live_call);
        try T.expectEqual(@as(usize, @intCast(case.stride)), live_sizes.score_stride);
        try T.expectEqual(@as(usize, @intCast(case.chunks)), live_sizes.chunks);
        try T.expectEqual(case.sparse, live_sizes.sparse);
        if (!case.sparse) for (13..17) |i| try T.expectEqual(@as(usize, 4), live_sizes.bytes[i]);
        Trace.stride = case.stride;
        Trace.chunks = case.chunks;
        Trace.sparse = @intFromBool(case.sparse);
        Trace.seen = @splat(false);
        const before = Trace.calls;
        for (&buffers, &views, live_sizes.bytes, 0..) |*buffer, *v, n, i| {
            buffer.* = .{ .d = &d, .ptr = (i + 1) * 0x1000000, .len = n };
            v.* = .{ .buffer = buffer, .len = n };
        }
        try k.encode(s, g, live_call, views);
        try T.expectEqual(before + @as(usize, if (case.sparse) 7 else 5), Trace.calls);
        try T.expectEqual(case.sparse, Trace.seen[2]);
        try T.expectEqual(case.sparse, Trace.seen[3]);
    }
    const compact_cases = [_]struct { rows: usize, start: usize, blocks: c_uint }{
        .{ .rows = 1, .start = 2100, .blocks = 0 },
        .{ .rows = 2, .start = 2101, .blocks = 0 },
        .{ .rows = 3, .start = 2101, .blocks = 1 },
        .{ .rows = 7, .start = 2102, .blocks = 2 },
    };
    Trace.compact = true;
    for (compact_cases) |cc| {
        const cp: qsa.Call = .{ .rows = cc.rows, .start = cc.start, .capacity = 4096, .eps = 1e-6, .compact_index = true };
        const cz = try qsa.sizes(g, cp);
        try T.expectEqual(@as(usize, 8), cz.bytes[1]);
        try T.expectEqual((g.ratio - 1 + cc.rows) * g.index_dim * 2, cz.bytes[11]);
        for (&buffers, &views, cz.bytes, 0..) |*buffer, *v, n, i| {
            buffer.* = .{ .d = &d, .ptr = (i + 1) * 0x1000000, .len = n };
            v.* = .{ .buffer = buffer, .len = n };
        }
        Trace.expected_rows = @intCast(cc.rows);
        Trace.expected_pool_blocks = cc.blocks;
        Trace.expected_pre_tail = cc.start % g.ratio;
        Trace.expected_delta = @intCast((cc.start / g.ratio) * g.ratio);
        Trace.expected_src_ptr = buffers[0].ptr;
        Trace.expected_pos_ptr = buffers[1].ptr;
        Trace.expected_stage_ptr = buffers[11].ptr;
        Trace.expected_pooled_ptr = buffers[12].ptr + (cc.start / g.ratio) * g.index_dim * 2;
        Trace.stride = @intCast(cz.score_stride);
        Trace.chunks = @intCast(cz.chunks);
        Trace.sparse = @intFromBool(cz.sparse);
        Trace.seen = @splat(false);
        const before = Trace.calls;
        try k.encode(s, g, cp, views);
        const expected_calls: usize = 7 + @as(usize, if (cc.blocks > 0) 1 else 0);
        try T.expectEqual(before + expected_calls, Trace.calls);
        try T.expect(!Trace.seen[1] and Trace.seen[8] and Trace.seen[7] == (cc.blocks > 0));
    }
    Trace.compact = false;
    Trace.expected_rows = 3;
    for (&buffers, &views, z.bytes, 0..) |*buffer, *v, n, i| {
        buffer.* = .{ .d = &d, .ptr = (i + 1) * 0x1000000, .len = n };
        v.* = .{ .buffer = buffer, .len = n };
    }
    const count = Trace.calls;
    var invalid = views;
    invalid[21] = views[20];
    try T.expectError(error.Qwen4AttentionAlias, k.encode(s, g, p, invalid));
    invalid = views;
    invalid[17].offset = 4;
    invalid[17].len -= 4;
    try T.expectError(error.Qwen4AttentionBuffer, k.encode(s, g, p, invalid));
    var foreign = d;
    try T.expectError(error.Qwen4AttentionContext, k.encode(cuda.Stream.borrowed(&foreign, null), g, p, views));
    var wrong = p;
    wrong.start = 4095;
    try T.expectError(error.Qwen4AttentionShape, k.encode(s, g, wrong, views));
    try T.expectEqual(count, Trace.calls);
    Trace.fail_drain = true;
    try T.expectError(error.NotReady, k.close(s));
    try T.expectEqual(@as(usize, 2), Trace.live);
    Trace.fail_drain = false;
    try k.close(s);
    try T.expectEqual(@as(usize, 0), Trace.live);
    for (0..K.names.len) |i| {
        Trace.fail_at = i;
        try T.expectError(error.Qwen4AttentionThreads, K.load(&d, &image, &image));
        try T.expectEqual(@as(usize, 0), Trace.live);
    }
    Trace.fail_at = null;
}
