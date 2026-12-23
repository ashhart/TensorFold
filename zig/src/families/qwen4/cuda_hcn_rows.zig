//! CUDA hyper-connection projection kernels (paired row-fused and scalar fallback).
const admission = @import("native_admission.zig");

pub fn Functions(comptime C: type) type {
    return [2][5][2]C.Function;
}

pub fn Pair(comptime C: type) type {
    return struct { down: C.Function, up: C.Function, qmmf: bool = false };
}

pub fn load(comptime C: type, m: *const C.Module) ?Functions(C) {
    var fns: Functions(C) = undefined;
    inline for (.{ "bf16", "f16" }, 0..) |format, f| inline for (.{ "1", "2", "4", "8", "16" }, 0..) |rm, i| {
        fns[f][i][0] = m.function("tf_qwen4_hcn_downinj_" ++ format ++ "_m" ++ rm) catch return null;
        fns[f][i][1] = m.function("tf_qwen4_hcn_upmix_" ++ format ++ "_m" ++ rm) catch return null;
    };
    return fns;
}

fn isUtq(w: anytype) bool {
    const T = if (@typeInfo(@TypeOf(w)) == .pointer) @TypeOf(w.*) else @TypeOf(w);
    return if (@hasDecl(T, "isUtq")) w.isUtq() else false;
}

fn rowFormat(w: anytype, k: usize, n: usize) ?usize {
    const p = w.params;
    if (w.isFitq() or isUtq(w) or p.k != k or p.n != n or p.group != 64 or w.exl3_halves != 0 or w.weight.ptr & 15 != 0) return null;
    return switch (p.format) {
        .bf16 => 0,
        .f16 => 1,
        else => null,
    };
}

/// Select both stages before normalization so a rejected pair uses the original graph from the start.
pub fn select(comptime C: type, fns: Functions(C), w: anytype, h: anytype, scratch: anytype, inject: bool) ?Pair(C) {
    if (h.rows == 0 or h.rows > admission.serving_window or h.kind != .bf16 or h.width != 8192) return null;
    if (scratch.alignment < 16 or scratch.buffer.ptr & 15 != 0) return null;
    const down = rowFormat(&w.down, 8192, 256) orelse return null;
    const up = rowFormat(&w.up, 256, 8192) orelse return null;
    if (inject and (w.inject == null or rowFormat(&w.inject.?, 8192, 4) != down)) return null;
    const i: usize = if (h.rows == 1) 0 else if (h.rows == 2) 1 else if (h.rows <= 4) 2 else if (h.rows <= 8) 3 else 4;
    return .{ .down = fns[down][i][0], .up = fns[up][i][1] };
}

pub fn launchPair(comptime C: type, stream: C.Stream, pair: Pair(C), w: anytype, normed: anytype, low: anytype, gates: anytype, mixed: anytype) !void {
    var d: C.Args = .{};
    d.add(normed.buffer.ptr + normed.offset);
    d.add(w.down.weight.ptr);
    d.add(low.buffer.ptr + low.offset);
    d.add(if (gates != null) w.inject.?.weight.ptr else w.down.weight.ptr);
    d.add(if (gates) |t| t.buffer.ptr + t.offset else low.buffer.ptr + low.offset);
    d.add(@as(c_int, @intCast(normed.rows)));
    try C.launch.launch(pair.down, .{ .grid = .{ .x = if (gates != null) 260 else 256 }, .block = .{ .x = 32 } }, stream, &d);
    var u: C.Args = .{};
    u.add(low.buffer.ptr + low.offset);
    u.add(w.up.weight.ptr);
    u.add(normed.buffer.ptr + normed.offset);
    u.add(mixed.buffer.ptr + mixed.offset);
    u.add(@as(c_int, @intCast(low.rows)));
    try C.launch.launch(pair.up, .{ .grid = .{ .x = 1024 }, .block = .{ .x = 128 } }, stream, &u);
}

fn scalarWeight(w: anytype) bool {
    const p = w.params;
    return !w.isFitq() and !isUtq(w) and w.exl3_halves == 0 and p.group == 64 and (p.format == .bf16 or (p.format == .mlx8 and p.scale_kind == .bf16));
}

pub fn canDownAct(has_fn: bool, max_rows: usize, w: anytype, normed: anytype, streams: usize) bool {
    return has_fn and streams == 4 and normed.rows > 0 and normed.rows <= max_rows and
        normed.kind == .bf16 and normed.width == 8192 and w.params.n == 256 and w.params.k == 8192 and scalarWeight(w);
}

pub fn launchDownAct(comptime C: type, f: C.Function, stream: C.Stream, w: anytype, normed: anytype, low: anytype) !void {
    var args: C.Args = .{};
    args.add(normed.buffer.ptr + normed.offset);
    for ([_]C.DeviceBuffer{ w.weight, w.scales, w.biases }) |buf| args.add(buf.ptr);
    args.add(low.buffer.ptr + low.offset);
    args.add(@as(c_int, @intFromBool(w.params.format == .mlx8)));
    try C.launch.launch(f, .{ .grid = .{ .x = 256, .y = @intCast(low.rows) }, .block = .{ .x = 256 } }, stream, &args);
}

pub fn canDownInject(has_fn: bool, max_rows: usize, w_down: anytype, w_inj: anytype, normed: anytype, streams: usize) bool {
    return has_fn and streams == 4 and normed.rows > 0 and normed.rows <= max_rows and
        normed.kind == .bf16 and normed.width == 8192 and w_down.params.n == 256 and w_down.params.k == 8192 and
        w_inj.params.n == 4 and w_inj.params.k == 8192 and scalarWeight(w_down) and scalarWeight(w_inj);
}

pub fn launchDownInject(comptime C: type, f: C.Function, stream: C.Stream, w_down: anytype, w_inj: anytype, normed: anytype, low: anytype, inj: anytype) !void {
    var args: C.Args = .{};
    args.add(normed.buffer.ptr + normed.offset);
    for ([_]C.DeviceBuffer{ w_down.weight, w_down.scales, w_down.biases }) |buf| args.add(buf.ptr);
    for ([_]C.DeviceBuffer{ w_inj.weight, w_inj.scales, w_inj.biases }) |buf| args.add(buf.ptr);
    args.add(low.buffer.ptr + low.offset);
    args.add(inj.buffer.ptr + inj.offset);
    args.add(@as(c_int, @intFromBool(w_down.params.format == .mlx8)));
    args.add(@as(c_int, @intFromBool(w_inj.params.format == .mlx8)));
    try C.launch.launch(f, .{ .grid = .{ .x = 260, .y = @intCast(low.rows) }, .block = .{ .x = 256 } }, stream, &args);
}

pub fn canUpMix(has_fn: bool, max_rows: usize, w: anytype, low: anytype, normed: anytype, streams: usize) bool {
    return has_fn and streams == 4 and low.rows > 0 and low.rows <= max_rows and
        low.kind == .bf16 and low.width == 256 and normed.kind == .bf16 and normed.rows == low.rows and normed.width == 8192 and
        w.params.k == 256 and w.params.n == 8192 and scalarWeight(w);
}

pub fn launchUpMix(comptime C: type, f: C.Function, stream: C.Stream, w: anytype, low: anytype, normed: anytype, mixed: anytype) !void {
    var args: C.Args = .{};
    args.add(low.buffer.ptr + low.offset);
    for ([_]C.DeviceBuffer{ w.weight, w.scales, w.biases }) |buf| args.add(buf.ptr);
    args.add(normed.buffer.ptr + normed.offset);
    args.add(mixed.buffer.ptr + mixed.offset);
    args.add(@as(c_int, @intFromBool(w.params.format == .mlx8)));
    try C.launch.launch(f, .{ .grid = .{ .x = 1024, .y = @intCast(low.rows) }, .block = .{ .x = 256 } }, stream, &args);
}
