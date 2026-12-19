//! Host-fake CUDA regression for H3 Qwen3-VL vision splice and DeepStack scatter-add across mixed/empty vision.
const std = @import("std");
const cuda = @import("cuda");
const bf = @import("bf16_round");
const rules = @import("picture_prompt.zig");

const abi = cuda.abi;
const R = abi.Result;

const FakeState = struct {
    alloc: std.mem.Allocator = undefined,
    dev_bufs: std.AutoHashMapUnmanaged(u64, []align(256) u8) = .empty,
    host_bufs: std.AutoHashMapUnmanaged(usize, []align(16) u8) = .empty,
    next_ev: usize = 1,
    dev_alloc_calls: usize = 0,
    total_launches: usize = 0,
    embed_calls: usize = 0,
    splice_calls: usize = 0,
    scatter_calls: usize = 0,
    last_splice_rows: u32 = 0,
    scatter_rows: [8]u32 = @splat(0),
    id_embed: usize = 0,
    id_splice: usize = 0,
    id_scatter: usize = 0,
    id_linear: usize = 0,
    id_add: usize = 0,
};

var state: FakeState = .{};

fn initState(a: std.mem.Allocator, comptime kernel_names: anytype) void {
    state = .{
        .alloc = a,
        .id_embed = kernelId(kernel_names, "h3p_embed"),
        .id_splice = kernelId(kernel_names, "h3p_splice"),
        .id_scatter = kernelId(kernel_names, "h3p_scatter_add"),
        .id_linear = kernelId(kernel_names, "h3p_linear"),
        .id_add = kernelId(kernel_names, "h3p_add"),
    };
}

fn deinitState() !void {
    const leaked_dev = state.dev_bufs.count();
    const leaked_host = state.host_bufs.count();
    var dit = state.dev_bufs.valueIterator();
    while (dit.next()) |s| state.alloc.free(s.*);
    state.dev_bufs.deinit(state.alloc);
    var hit = state.host_bufs.valueIterator();
    while (hit.next()) |s| state.alloc.free(s.*);
    state.host_bufs.deinit(state.alloc);
    try std.testing.expectEqual(@as(u32, 0), leaked_dev);
    try std.testing.expectEqual(@as(u32, 0), leaked_host);
}

fn resetCounters() void {
    state.dev_alloc_calls = 0;
    state.total_launches = 0;
    state.embed_calls = 0;
    state.splice_calls = 0;
    state.scatter_calls = 0;
    state.last_splice_rows = 0;
    state.scatter_rows = @splat(0);
}

fn kernelId(comptime names: anytype, comptime want: []const u8) usize {
    inline for (names, 0..) |name, i| if (comptime std.mem.eql(u8, name, want)) return i + 1;
    @compileError("missing kernel " ++ want);
}

fn memAlloc(out: *abi.DevicePtr, len: usize) callconv(.c) R {
    const buf = state.alloc.alignedAlloc(u8, .fromByteUnits(256), @max(len, 1)) catch return 2;
    @memset(buf, 0);
    const p: u64 = @intCast(@intFromPtr(buf.ptr));
    state.dev_bufs.put(state.alloc, p, buf) catch {
        state.alloc.free(buf);
        return 2;
    };
    state.dev_alloc_calls += 1;
    out.* = p;
    return abi.success;
}

fn memFree(p: abi.DevicePtr) callconv(.c) R {
    if (state.dev_bufs.fetchRemove(p)) |kv| state.alloc.free(kv.value);
    return abi.success;
}

fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) R {
    const buf = state.alloc.alignedAlloc(u8, .@"16", @max(len, 1)) catch return 2;
    @memset(buf, 0);
    const key = @intFromPtr(buf.ptr);
    state.host_bufs.put(state.alloc, key, buf) catch {
        state.alloc.free(buf);
        return 2;
    };
    out.* = @ptrCast(buf.ptr);
    return abi.success;
}

fn hostFree(p: ?*anyopaque) callconv(.c) R {
    const key = @intFromPtr(p orelse return abi.success);
    if (state.host_bufs.fetchRemove(key)) |kv| state.alloc.free(kv.value);
    return abi.success;
}

fn copyHtoDAsync(dst: abi.DevicePtr, src: ?*const anyopaque, len: usize, _: abi.Stream) callconv(.c) R {
    if (len == 0) return abi.success;
    @memcpy(@as([*]u8, @ptrFromInt(dst))[0..len], @as([*]const u8, @ptrCast(src.?))[0..len]);
    return abi.success;
}

fn copyDtoH(dst: ?*anyopaque, src: abi.DevicePtr, len: usize) callconv(.c) R {
    if (len == 0) return abi.success;
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], @as([*]const u8, @ptrFromInt(src))[0..len]);
    return abi.success;
}

fn streamSync(_: abi.Stream) callconv(.c) R {
    return abi.success;
}

fn ctxSync() callconv(.c) R {
    return abi.success;
}

fn ctxGetDev(out: *abi.Device) callconv(.c) R {
    out.* = 0;
    return abi.success;
}

fn devAttr(out: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) R {
    out.* = 0;
    return abi.success;
}

fn evCreate(out: *abi.Event, _: c_uint) callconv(.c) R {
    out.* = @ptrFromInt(state.next_ev);
    state.next_ev += 1;
    return abi.success;
}

fn evDestroy(_: abi.Event) callconv(.c) R {
    return abi.success;
}

fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) R {
    return abi.success;
}

fn evSync(_: abi.Event) callconv(.c) R {
    return abi.success;
}

fn evElapsed(ms: *f32, _: abi.Event, _: abi.Event) callconv(.c) R {
    ms.* = 1.0;
    return abi.success;
}

fn errText(_: R, out: *?[*:0]const u8) callconv(.c) R {
    out.* = null;
    return abi.success;
}

fn argU64(params: [*]?*anyopaque, idx: usize) u64 {
    return @as(*const u64, @ptrCast(@alignCast(params[idx].?))).*;
}

fn argInt(params: [*]?*anyopaque, idx: usize) usize {
    return @intCast(@as(*const c_int, @ptrCast(@alignCast(params[idx].?))).*);
}

fn launchKernel(
    func: abi.Function,
    _: c_uint,
    gy: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: abi.Stream,
    params_opt: ?[*]?*anyopaque,
    _: ?[*]?*anyopaque,
) callconv(.c) R {
    state.total_launches += 1;
    const id = @intFromPtr(func.?);
    const params = params_opt orelse return abi.success;
    if (id == state.id_embed) {
        state.embed_calls += 1;
        const table: [*]const u16 = @ptrFromInt(argU64(params, 0));
        const ids: [*]const u32 = @ptrFromInt(argU64(params, 1));
        const x: [*]u16 = @ptrFromInt(argU64(params, 2));
        const w = argInt(params, 3);
        for (0..gy) |row| {
            @memcpy(x[row * w ..][0..w], table[@as(usize, ids[row]) * w ..][0..w]);
        }
    } else if (id == state.id_splice) {
        state.splice_calls += 1;
        state.last_splice_rows = gy;
        const x: [*]u16 = @ptrFromInt(argU64(params, 0));
        const rows: [*]const u16 = @ptrFromInt(argU64(params, 1));
        const pads: [*]const u32 = @ptrFromInt(argU64(params, 2));
        const w = argInt(params, 3);
        for (0..gy) |i| {
            @memcpy(x[@as(usize, pads[i]) * w ..][0..w], rows[i * w ..][0..w]);
        }
    } else if (id == state.id_scatter) {
        if (state.scatter_calls < state.scatter_rows.len) state.scatter_rows[state.scatter_calls] = gy;
        state.scatter_calls += 1;
        const x: [*]u16 = @ptrFromInt(argU64(params, 0));
        const deep: [*]const u16 = @ptrFromInt(argU64(params, 1));
        const pads: [*]const u32 = @ptrFromInt(argU64(params, 2));
        const w = argInt(params, 3);
        for (0..gy) |i| {
            const dst = x[@as(usize, pads[i]) * w ..][0..w];
            const src = deep[i * w ..][0..w];
            for (dst, src) |*o, v| o.* = bf.bits(bf.value(o.*) + bf.value(v));
        }
    } else if (id == state.id_linear) {
        // Zero linear projections so residual adds preserve exact embed, splice and DeepStack stream values.
        const y: [*]f32 = @ptrFromInt(argU64(params, 2));
        const rows = argInt(params, 3);
        const n = argInt(params, 4);
        @memset(y[0 .. rows * n], 0);
    } else if (id == state.id_add) {
        const x: [*]u16 = @ptrFromInt(argU64(params, 0));
        const y: [*]const f32 = @ptrFromInt(argU64(params, 1));
        const n = argInt(params, 2);
        for (0..n) |i| x[i] = bf.bits(bf.value(x[i]) + bf.value(bf.bits(y[i])));
    }
    return abi.success;
}

fn fakeApi() abi.Api {
    var api: abi.Api = undefined;
    api.cuMemAlloc_v2 = memAlloc;
    api.cuMemFree_v2 = memFree;
    api.cuMemHostAlloc = hostAlloc;
    api.cuMemFreeHost = hostFree;
    api.cuMemcpyHtoDAsync_v2 = copyHtoDAsync;
    api.cuMemcpyDtoH_v2 = copyDtoH;
    api.cuStreamSynchronize = streamSync;
    api.cuCtxSynchronize = ctxSync;
    api.cuCtxGetDevice = ctxGetDev;
    api.cuDeviceGetAttribute = devAttr;
    api.cuEventCreate = evCreate;
    api.cuEventDestroy_v2 = evDestroy;
    api.cuEventRecord = evRecord;
    api.cuEventSynchronize = evSync;
    api.cuEventElapsedTime = evElapsed;
    api.cuLaunchKernel = launchKernel;
    api.cuGetErrorName = errText;
    api.cuGetErrorString = errText;
    return api;
}

fn bfPattern(seed: usize, col: usize) u16 {
    const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((seed * 17 + col * 5) % 41)) - 20)) * 0.125;
    return bf.bits(v);
}

pub fn check(comptime Runner: type, comptime Vision: type, comptime LayerSet: type, comptime kernel_names: anytype) !void {
    const a = std.testing.allocator;
    initState(a, kernel_names);
    defer deinitState() catch @panic("fake CUDA allocator leaked device or host buffers");

    var r: Runner = .{
        .gpa = a,
        .driver = .{ .lib = undefined, .api = fakeApi() },
        .ctx = undefined,
        .module = undefined,
        .functions = undefined,
        .stream = .{ .d = undefined, .handle = @ptrFromInt(0x100) },
        .products = undefined,
    };
    r.stream.d = &r.driver;
    inline for (0..kernel_names.len) |i| {
        r.functions[i] = .{ .d = &r.driver, .handle = @ptrFromInt(i + 1) };
    }
    defer {
        for (&r.stages) |*stage| stage.deinit();
        cuda.download_stage.closeDriver(&r.driver);
    }

    const g: rules.Text = .{ .hidden = 16, .heads = 2, .kv_heads = 1, .ffn = 32, .vocab = 24, .layers = 4, .eps = 1e-6, .theta = 1e4, .sections = .{ 24, 20, 20 } };
    const H = g.hidden;
    const embed_u16 = try a.alloc(u16, g.vocab * H);
    defer a.free(embed_u16);
    for (0..g.vocab) |tok| for (0..H) |c| {
        embed_u16[tok * H + c] = bfPattern(tok + 1, c);
    };
    const embed_bytes = std.mem.sliceAsBytes(embed_u16);

    const LayerCtx = struct {
        set: LayerSet,
        fn get(ctx: *anyopaque, _: usize) anyerror!LayerSet {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.set;
        }
    };
    const zero_h = try a.alloc(u8, H * 2);
    defer a.free(zero_h);
    @memset(zero_h, 0);
    const zero_d = try a.alloc(u8, rules.head_dim * 2);
    defer a.free(zero_d);
    @memset(zero_d, 0);
    const zero_qh = try a.alloc(u8, g.heads * rules.head_dim * H * 2);
    defer a.free(zero_qh);
    @memset(zero_qh, 0);
    const zero_kvh = try a.alloc(u8, g.kv_heads * rules.head_dim * H * 2);
    defer a.free(zero_kvh);
    @memset(zero_kvh, 0);
    const zero_ffn = try a.alloc(u8, g.ffn * H * 2);
    defer a.free(zero_ffn);
    @memset(zero_ffn, 0);
    var layer_ctx: LayerCtx = .{ .set = .{
        .norm1 = zero_h,
        .norm2 = zero_h,
        .q = zero_qh,
        .k = zero_kvh,
        .v = zero_kvh,
        .o = zero_qh,
        .q_norm = zero_d,
        .k_norm = zero_d,
        .gate = zero_ffn,
        .up = zero_ffn,
        .down = zero_ffn,
    } };

    // Case 1: empty Vision (n == 0) must skip splice/DeepStack and match vision == null bit-for-bit.
    const text_ids = [_]u32{ 1, 5, 9, 13, 17 };
    var text_pos: [text_ids.len][3]i32 = undefined;
    for (&text_pos, 0..) |*p, i| p.* = @splat(@intCast(i));
    var out_null: [text_ids.len * H]u16 = @splat(0);
    var out_empty: [text_ids.len * H]u16 = @splat(0);
    const empty_vision: Vision = .{ .pads = &.{}, .rows = &.{}, .deepstack = .{ &.{}, &.{}, &.{} } };

    resetCounters();
    try r.encode(a, g, embed_bytes, &text_ids, &text_pos, null, LayerCtx.get, &layer_ctx, &out_null);
    try std.testing.expectEqual(@as(usize, 1), state.embed_calls);
    try std.testing.expectEqual(@as(usize, 0), state.splice_calls);
    try std.testing.expectEqual(@as(usize, 0), state.scatter_calls);

    resetCounters();
    try r.encode(a, g, embed_bytes, &text_ids, &text_pos, empty_vision, LayerCtx.get, &layer_ctx, &out_empty);
    try std.testing.expectEqual(@as(usize, 1), state.embed_calls);
    try std.testing.expectEqual(@as(usize, 0), state.splice_calls);
    try std.testing.expectEqual(@as(usize, 0), state.scatter_calls);
    try std.testing.expectEqualSlices(u16, &out_null, &out_empty);

    // Case 2: mixed multi-image prompt (4x6 -> 6 pads, text, 2x4 -> 2 pads, text) across 4 layers.
    const mix_ids = [_]u32{ 2, 3, 20, 21, 21, 21, 21, 21, 21, 22, 4, 5, 20, 21, 21, 22, 6 };
    const mix_pads = [_]u32{ 3, 4, 5, 6, 7, 8, 13, 14 };
    var mix_pos: [mix_ids.len][3]i32 = undefined;
    for (&mix_pos, 0..) |*p, i| p.* = @splat(@intCast(i));
    var vis_rows: [mix_pads.len * H]u16 = undefined;
    var ds0: [mix_pads.len * H]u16 = undefined;
    var ds1: [mix_pads.len * H]u16 = undefined;
    var ds2: [mix_pads.len * H]u16 = undefined;
    for (0..mix_pads.len) |i| for (0..H) |c| {
        vis_rows[i * H + c] = bfPattern(40 + i, c);
        ds0[i * H + c] = bfPattern(60 + i, c);
        ds1[i * H + c] = bfPattern(80 + i, c);
        ds2[i * H + c] = bfPattern(100 + i, c);
    };
    const mix_vision: Vision = .{ .pads = &mix_pads, .rows = &vis_rows, .deepstack = .{ &ds0, &ds1, &ds2 } };
    var out_mix: [mix_ids.len * H]u16 = @splat(0);

    resetCounters();
    try r.encode(a, g, embed_bytes, &mix_ids, &mix_pos, mix_vision, LayerCtx.get, &layer_ctx, &out_mix);
    try std.testing.expectEqual(@as(usize, 1), state.embed_calls);
    try std.testing.expectEqual(@as(usize, 1), state.splice_calls);
    try std.testing.expectEqual(@as(u32, mix_pads.len), state.last_splice_rows);
    try std.testing.expectEqual(@as(usize, 3), state.scatter_calls);
    try std.testing.expectEqualSlices(u32, &.{ mix_pads.len, mix_pads.len, mix_pads.len }, state.scatter_rows[0..3]);

    for (mix_ids, 0..) |tok, row| {
        if (std.mem.indexOfScalar(u32, &mix_pads, @intCast(row))) |pi| {
            for (0..H) |c| {
                var acc = vis_rows[pi * H + c];
                acc = bf.bits(bf.value(acc) + bf.value(ds0[pi * H + c]));
                acc = bf.bits(bf.value(acc) + bf.value(ds1[pi * H + c]));
                acc = bf.bits(bf.value(acc) + bf.value(ds2[pi * H + c]));
                try std.testing.expectEqual(acc, out_mix[row * H + c]);
            }
        } else {
            try std.testing.expectEqualSlices(u16, embed_u16[@as(usize, tok) * H ..][0..H], out_mix[row * H ..][0..H]);
        }
    }

    // Subsequent text-only prompt on the reused runner must not carry stale vision rows or DeepStack adds.
    var out_after: [text_ids.len * H]u16 = @splat(0);
    resetCounters();
    try r.encode(a, g, embed_bytes, &text_ids, &text_pos, empty_vision, LayerCtx.get, &layer_ctx, &out_after);
    try std.testing.expectEqual(@as(usize, 0), state.splice_calls);
    try std.testing.expectEqual(@as(usize, 0), state.scatter_calls);
    try std.testing.expectEqualSlices(u16, &out_null, &out_after);

    // Case 3: malformed Vision shapes fail closed before any CUDA allocation or launch.
    const bad_cases = [_]Vision{
        .{ .pads = &.{ 2, 2 }, .rows = vis_rows[0 .. 2 * H], .deepstack = .{ ds0[0 .. 2 * H], ds1[0 .. 2 * H], ds2[0 .. 2 * H] } },
        .{ .pads = &.{ 3, 1 }, .rows = vis_rows[0 .. 2 * H], .deepstack = .{ ds0[0 .. 2 * H], ds1[0 .. 2 * H], ds2[0 .. 2 * H] } },
        .{ .pads = &.{text_ids.len}, .rows = vis_rows[0..H], .deepstack = .{ ds0[0..H], ds1[0..H], ds2[0..H] } },
        .{ .pads = &.{1}, .rows = vis_rows[0 .. 2 * H], .deepstack = .{ ds0[0..H], ds1[0..H], ds2[0..H] } },
        .{ .pads = &.{1}, .rows = vis_rows[0..H], .deepstack = .{ ds0[0..H], ds1[0 .. 2 * H], ds2[0..H] } },
    };
    for (bad_cases) |bad| {
        resetCounters();
        try std.testing.expectError(error.H3BadVisionRows, r.encode(a, g, embed_bytes, &text_ids, &text_pos, bad, LayerCtx.get, &layer_ctx, &out_after));
        try std.testing.expectEqual(@as(usize, 0), state.dev_alloc_calls);
        try std.testing.expectEqual(@as(usize, 0), state.total_launches);
    }
}
