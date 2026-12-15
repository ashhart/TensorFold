//! Opt-in wide Qwen4 CUDA prompt chunks (TF_QWEN4_CUDA_WIDE_PREFILL): policy, admission and last-row state launches.
const std = @import("std");
const cuda = @import("cuda");
const family = @import("qwen4").family;
const wide = family.cuda_wide_prefill;
const admission = family.native_admission;
const gdn = family.cuda_gdn;
const wo = @import("core").weight_only;
const T = std.testing;

test "Qwen4 CUDA wide prefill: off keeps the 16-row serving window; on tries 128, 64, 32, then 16" {
    try T.expectEqualStrings("TF_QWEN4_CUDA_WIDE_PREFILL", wide.env_name);
    try T.expectEqualSlices(usize, &.{0}, wide.candidates(false, false, false));
    try T.expectEqualSlices(usize, &.{ 128, 64, 32, 0 }, wide.candidates(true, false, false));
    // loops and cascades keep every row's state: they stay on the default's chunks
    try T.expectEqualSlices(usize, &.{0}, wide.candidates(true, true, false));
    try T.expectEqualSlices(usize, &.{0}, wide.candidates(true, false, true));
    const base: admission.Options = .{ .capacity = 262144, .budget = 1 << 40 };
    try T.expectEqual(@as(usize, 16), admission.prefillWindow(base));
    try T.expectEqual(@as(usize, 16), admission.serving_window);
    for (wide.candidates(true, false, false)) |pw| {
        var o = base;
        o.prefill_window = pw;
        const rows = admission.prefillWindow(o);
        try T.expectEqual(if (pw == 0) @as(usize, 16) else pw, rows);
        // every candidate stays inside PLE's 128 rows and the projections' 128-row slices
        try T.expect(rows <= 128 and try admission.maxBatchRows(o) <= 128);
    }
    // a context shorter than a candidate takes the context, never more rows than it holds
    var short = base;
    short.capacity = 100;
    short.prefill_window = 128;
    try T.expectEqual(@as(usize, 100), admission.prefillWindow(short));
}

test "Qwen4 CUDA wide prefill: only one stream's chunk past the kept frames keeps its last row alone" {
    try T.expect(!wide.lastOnly(1, 16, 16)); // the default's widest chunk keeps every row, as before
    try T.expect(wide.lastOnly(1, 17, 16));
    try T.expect(wide.lastOnly(1, 128, 16));
    // shared rounds and verify windows keep every row's state for their keeps
    try T.expect(!wide.lastOnly(2, 32, 16));
    try T.expect(!wide.lastOnly(1, 1, 16));
    // engines that keep every row's state step at the serving window whatever the open chose
    try T.expectEqual(@as(usize, 16), wide.rows(128, 16, true));
    try T.expectEqual(@as(usize, 128), wide.rows(128, 16, false));
    try T.expectEqual(@as(usize, 16), wide.rows(16, 16, false));
}

test "Qwen4 CUDA wide prefill: a 128-row batch needs the last-row mode; without it the window refuses" {
    const S = struct {
        rows: usize = 0,
        last: bool = false,
        pub fn canBeginMode(s: *const @This(), n: usize, last_only: bool) !void {
            _ = s;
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
    copies: [64]Copy = undefined,
    n: usize = 0,
    pub fn copy(r: *Recorder, dest: usize, dest_offset: usize, source: usize, source_offset: usize, len: usize) !void {
        _ = dest;
        r.copies[r.n] = .{ .dest = dest_offset, .source_buffer = source, .source = source_offset, .len = len };
        r.n += 1;
    }
};
const Span = struct { buffer: usize, offset: usize, len: usize };

test "Qwen4 CUDA wide prefill: the last-row conv save writes the same taps the per-row save gives its last row" {
    for (1..6) |rows| {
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
        // one frame holds the kept state: a per-row extent would be refused for its length, a single frame is not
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
        stride = @as(*const u64, @ptrCast(@alignCast(args.?[16].?))).*;
        launches += 1;
        return 0;
    }
};

test "Qwen4 CUDA wide prefill: the recurrence keeps one frame at stride 0; per-row frames keep their stride" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleLoadData = Launch.load;
    d.api.cuModuleUnload = Launch.unload;
    d.api.cuModuleGetFunction = Launch.function;
    d.api.cuFuncGetAttribute = Launch.attr;
    d.api.cuStreamSynchronize = Launch.drain;
    d.api.cuLaunchKernel = Launch.launch;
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
