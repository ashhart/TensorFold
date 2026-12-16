//! Opt-in wide Qwen4 CUDA prompt chunks (TF_QWEN4_CUDA_WIDE_PREFILL): policy, prompt rows, last-row launches.
const std = @import("std");
const cuda = @import("cuda");
const family = @import("qwen4").family;
const wide = family.cuda_wide_prefill;
const rows_ = family.prompt_rows;
const admission = family.native_admission;
const gdn = family.cuda_gdn;
const wo = @import("core").weight_only;
const T = std.testing;

/// The issue's RTX 5090 open: --context 36864 --parallel 4 --prompt-cache-gib 0 (TF_QWEN4_Q8_BACKBONE is Metal's).
fn rtx5090(prefill_window: usize) admission.Options {
    return .{ .capacity = 36864, .prefill_window = prefill_window, .streams = 4, .budget = 30 << 30 };
}

/// The engine fields prompt_rows reads, around a real or stand-in GPU type.
fn Engine(comptime G: type) type {
    return struct {
        gpu: G = undefined,
        o: admission.Options,
        trace: ?u8 = null,
        loop4hc: ?u8 = null,
        hc_cascade: ?struct { phase_gated: bool } = null,
    };
}
const CudaEngine = Engine(family.cuda_gpu.Gpu(cuda));
const MetalGpu = struct {
    pub const kind: admission.Backend = .metal;
    pub fn supportsLastStateOnly(_: *const @This()) bool {
        return true;
    }
};

test "Qwen4 CUDA wide prefill: off keeps the 16-row serving window; on tries 128, 64, 32, then 16" {
    try T.expectEqualStrings("TF_QWEN4_CUDA_WIDE_PREFILL", wide.name);
    try T.expectEqualSlices(usize, &.{0}, wide.candidates(false, false));
    try T.expectEqualSlices(usize, &.{ 128, 64, 32, 0 }, wide.candidates(true, false));
    try T.expectEqualSlices(usize, &.{0}, wide.candidates(true, true)); // loops keep every row's state
    try T.expectEqual(@as(usize, 16), admission.serving_window);
    try T.expectEqual(@as(usize, 16), admission.prefillWindow(rtx5090(0)));
    for (wide.candidates(true, false)) |pw| {
        const o = rtx5090(pw);
        try T.expectEqual(if (pw == 0) @as(usize, 16) else pw, admission.prefillWindow(o));
        try T.expectEqual(admission.prefillWindow(o), wide.rows(pw, o.capacity));
        // every candidate stays inside PLE's 128 rows and the projections' 128-row slices
        try T.expect(try admission.maxBatchRows(o) <= 128);
    }
    try T.expectEqual(@as(usize, 100), wide.rows(128, 100)); // a short context takes the context
}

test "Qwen4 CUDA wide prefill: the switch reads only 0 or 1" {
    const env = @import("sys").environment;
    try T.expectEqual(false, try env.value(bool, wide.name, null, false));
    try T.expectEqual(false, try env.value(bool, wide.name, "0", false));
    try T.expectEqual(true, try env.value(bool, wide.name, "1", false));
    for ([_][]const u8{ "", " ", "2", "on", "1 " }) |raw| try T.expectError(error.InvalidEnvironment, env.value(bool, wide.name, raw, false));
}

test "Qwen4 CUDA wide prefill: an RTX 5090 open steps 128-row prompt chunks that keep their last row" {
    const on: CudaEngine = .{ .o = rtx5090(128) };
    try T.expect(rows_.lastOnly(on, true));
    try T.expectEqual(@as(usize, 128), rows_.rows(on));
    try T.expect(rows_.lastOnlyRows(on, true, 128));
    try T.expect(rows_.lastOnlyRows(on, true, 17));
    // a chunk inside the 16 kept frames, and every verify window, keeps every row as before
    try T.expect(!rows_.lastOnlyRows(on, true, 16));
    try T.expect(!rows_.lastOnlyRows(on, false, 16));
    try T.expect(!rows_.lastOnlyRows(on, true, 1));
    // a 36,000-token prompt takes 282 forwards and drains, not 2,250
    try T.expectEqual(@as(usize, 282), try std.math.divCeil(usize, 36000, rows_.rows(on)));
    for ([_]usize{ 64, 32 }) |pw| try T.expectEqual(pw, rows_.rows(CudaEngine{ .o = rtx5090(pw) }));
}

test "Qwen4 CUDA wide prefill: unset, the RTX 5090 open keeps 16-row chunks on every row's frames" {
    const off: CudaEngine = .{ .o = rtx5090(0) };
    try T.expectEqual(@as(usize, 16), rows_.rows(off));
    for ([_]usize{ 1, 15, 16 }) |n| try T.expect(!rows_.lastOnlyRows(off, true, n));
    try T.expectEqual(@as(usize, 2250), try std.math.divCeil(usize, 36000, rows_.rows(off)));
    // traced or looped engines keep every row's state, so they step at the serving window
    var traced: CudaEngine = .{ .o = rtx5090(128), .trace = 1 };
    try T.expectEqual(@as(usize, 16), rows_.rows(traced));
    try T.expect(!rows_.lastOnlyRows(traced, true, 128));
    traced.trace = null;
    traced.loop4hc = 1;
    try T.expectEqual(@as(usize, 16), rows_.rows(traced));
    traced.loop4hc = null;
    traced.hc_cascade = .{ .phase_gated = true };
    try T.expect(!rows_.lastOnlyRows(traced, true, 128));
    // Metal keeps its last-only rule at any height
    const metal: Engine(MetalGpu) = .{ .o = rtx5090(128) };
    try T.expect(rows_.lastOnlyRows(metal, true, 16));
    try T.expectEqual(@as(usize, 128), rows_.rows(metal));
}

test "Qwen4 CUDA wide prefill: a 128-row batch needs the last-row mode; without it the window refuses" {
    const S = struct {
        pub fn canBeginMode(_: *const @This(), n: usize, last_only: bool) !void {
            if (!last_only and n > 16) return error.Qwen4StateCapacity;
        }
    };
    var s: S = .{};
    const tokens: [128]u32 = @splat(1);
    const B = family.batch_state.Batch(S);
    const items = [_]B.Segment{.{ .state = &s, .tokens = &tokens }};
    const wide_batch: B = .{ .items = &items, .last_only = true };
    try T.expectEqual(@as(usize, 128), try wide_batch.count());
    // planted fault: the same chunk on the per-row frames is refused before any launch
    const per_row: B = .{ .items = &items, .last_only = false };
    try T.expectError(error.Qwen4BatchWindow, per_row.count());
}

const Copy = struct { dest: usize, source_buffer: usize, source: usize, len: usize };
const Recorder = struct {
    copies: [512]Copy = undefined,
    n: usize = 0,
    stream: cuda.Stream = undefined,
    pub fn copy(r: *Recorder, dest: anytype, dest_offset: usize, source: anytype, source_offset: usize, len: usize) !void {
        _ = dest;
        const id: usize = if (@TypeOf(source) == usize) source else @intCast(source.ptr);
        r.copies[r.n] = .{ .dest = dest_offset, .source_buffer = id, .source = source_offset, .len = len };
        r.n += 1;
    }
};
const Span = struct { buffer: usize, offset: usize, len: usize };

test "Qwen4 CUDA wide prefill: the last-row conv save writes the same taps the per-row save gives its last row" {
    for ([_]usize{ 1, 2, 3, 5, 17, 128 }) |rows| {
        var p: gdn.Params = .{ .rows = rows, .keys = 1, .values = 2, .eps = 1e-6 };
        const z = try gdn.sizes(p);
        p.row_stride = std.mem.alignForward(usize, @max(z.state, z.conv_state), 16);
        const width = z.conv_state / 3;
        const projection: Span = .{ .buffer = 2, .offset = 0, .len = z.projection };
        const prior: Span = .{ .buffer = 3, .offset = 0, .len = z.conv_state };
        var every: Recorder = .{};
        try gdn.saveConv(&every, p, Span{ .buffer = 1, .offset = 0, .len = try gdn.extent(p, z.conv_state) }, projection, prior);
        try T.expectEqual(rows * 3, every.n);
        var last = p;
        last.last_only = true;
        try T.expectEqual(z.conv_state, try gdn.extent(last, z.conv_state));
        var one: Recorder = .{};
        try gdn.saveConv(&one, last, Span{ .buffer = 1, .offset = 0, .len = z.conv_state }, projection, prior);
        try T.expectEqual(@as(usize, 3), one.n);
        for (one.copies[0..3], every.copies[(rows - 1) * 3 ..][0..3], 0..) |a, b, tap| {
            try T.expectEqual(tap * width, a.dest);
            try T.expectEqual(b.dest - (rows - 1) * p.row_stride, a.dest);
            try T.expectEqual(b.source_buffer, a.source_buffer);
            try T.expectEqual(b.source, a.source);
            try T.expectEqual(b.len, a.len);
        }
        // planted fault: the per-row save into one frame's room is refused, never written past it
        var small: Recorder = .{};
        if (rows > 1) try T.expectError(error.Qwen4GdnBuffer, gdn.saveConv(&small, p, Span{ .buffer = 1, .offset = 0, .len = z.conv_state }, projection, prior));
        try T.expectEqual(@as(usize, 0), small.n);
    }
}

const Launch = struct {
    var stride: u64 = 0;
    var launches: usize = 0;
    var stride_arg: usize = 16;
    fn load(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(0x100);
        return 0;
    }
    fn unload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn function(out: *cuda.abi.Function, _: cuda.abi.Module, _: [*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(0x200);
        return 0;
    }
    fn attr(out: *c_int, _: cuda.abi.FunctionAttribute, _: cuda.abi.Function) callconv(.c) cuda.abi.Result {
        out.* = 1024;
        return 0;
    }
    fn drain(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        if (stride_arg < 64) stride = @as(*const u64, @ptrCast(@alignCast(args.?[stride_arg].?))).*;
        launches += 1;
        return 0;
    }
    fn driver() cuda.Driver {
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuModuleLoadData = load;
        d.api.cuModuleUnload = unload;
        d.api.cuModuleGetFunction = function;
        d.api.cuFuncGetAttribute = attr;
        d.api.cuStreamSynchronize = drain;
        d.api.cuLaunchKernel = launch;
        return d;
    }
};

test "Qwen4 CUDA wide prefill: the recurrence keeps one frame at stride 0; per-row frames keep their stride" {
    Launch.stride_arg = 16;
    var d = Launch.driver();
    const stream = cuda.Stream.borrowed(&d, null);
    const image: [8]u8 align(8) = @splat(1);
    var kernels = try gdn.Kernels(cuda).load(&d, &image);
    var p: gdn.Params = .{ .rows = 128, .keys = 1, .values = 2, .eps = 1e-6 };
    const z0 = try gdn.sizes(p);
    p.row_stride = std.mem.alignForward(usize, @max(z0.state, z0.conv_state), 16);
    var ranges: [10]wo.Range = undefined;
    var last = p;
    last.last_only = true;
    const z = try gdn.sizes(last);
    try T.expectEqual(z.state, z.snapshots);
    const needs = [_]usize{ z.projection, z.conv_state, z.conv_weight, z.state, z.scalar, z.scalar, z.norm, z.output, z.sums, z.snapshots };
    for (&ranges, needs, 0..) |*r, n, i| r.* = .{ .address = (i + 1) * 0x1000000, .len = n };
    try kernels.encode(stream, last, ranges);
    try T.expectEqual(@as(u64, 0), Launch.stride);
    // planted fault: per-row frames in one frame's room are refused before the launch
    const before = Launch.launches;
    try T.expectError(error.Qwen4GdnBuffer, kernels.encode(stream, p, ranges));
    try T.expectEqual(before, Launch.launches);
    ranges[9].len = (try gdn.sizes(p)).snapshots;
    try kernels.encode(stream, p, ranges);
    try T.expectEqual(@as(u64, p.row_stride / 4), Launch.stride);
    try kernels.close(stream);
}

test "Qwen4 CUDA wide prefill: PLE keeps the last row's tail in one frame; per-row frames keep each row's" {
    Launch.stride_arg = 64;
    var d = Launch.driver();
    const P = family.cuda_ple.Kernels(cuda);
    var c: family.config.Config = undefined;
    c.hidden = 256;
    c.streams = 2;
    c.ple_conv = 4;
    c.ngram = 3;
    c.eps = 1e-6;
    const image: [8]u8 align(8) = @splat(1);
    var k = try P.load(&d, &image, &c);
    var b: Recorder = .{ .stream = cuda.Stream.borrowed(&d, null) };
    const rows: usize = 128;
    const w = c.wide();
    const tail = (c.ple_conv - 1) * c.ngram * w * 2;
    const stride = std.mem.alignForward(usize, tail, 16);
    var buffers: [12]cuda.DeviceBuffer = undefined;
    for (&buffers, 0..) |*x, i| x.* = .{ .d = &d, .ptr = (i + 1) << 32, .len = 1 << 30, .borrowed = true };
    var v: [12]P.View = undefined;
    for (&v, &buffers) |*x, *buf| x.* = .{ .buffer = buf, .len = 1 << 30 };
    v[11].len = tail;
    try k.encode(&b, rows, v, 0);
    try T.expectEqual(@as(usize, 3), b.n);
    try T.expectEqual(Copy{ .dest = 0, .source_buffer = @intCast(buffers[10].ptr), .source = rows * w * 2, .len = tail }, b.copies[2]);
    // planted fault: per-row tails in one frame's room are refused before any launch or copy
    const before = Launch.launches;
    var refused: Recorder = .{ .stream = b.stream };
    try T.expectError(error.Qwen4PleBuffer, k.encode(&refused, rows, v, stride));
    try T.expectEqual(before, Launch.launches);
    try T.expectEqual(@as(usize, 0), refused.n);
    v[11].len = (rows - 1) * stride + tail;
    var every: Recorder = .{ .stream = b.stream };
    try k.encode(&every, rows, v, stride);
    try T.expectEqual(2 + rows, every.n);
    const kept = every.copies[2 + rows - 1];
    try T.expectEqual((rows - 1) * stride, kept.dest);
    try T.expectEqual(b.copies[2].source, kept.source);
    try k.close(b.stream);
}

test "Qwen4 CUDA wide prefill: the DFlash2 tap rings a 128-row window adds are the rows past the serving window's" {
    const E = family.engine.Engine(family.cuda_gpu.Gpu(cuda));
    const serving = E.ringRows(admission.serving_window, 0);
    try T.expectEqual(@as(usize, 32), serving);
    try T.expectEqual(@as(usize, 256), E.ringRows(wide.rows(128, 36864), 0));
    try T.expectEqual(serving, E.ringRows(wide.rows(0, 36864), 0)); // the default charges nothing new
    try T.expectEqual(@as(usize, 64), E.ringRows(wide.rows(32, 36864), 0));
}
