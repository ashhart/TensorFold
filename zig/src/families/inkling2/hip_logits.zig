//! Inkling 2's logits on HIP (zig/kernels/hip/inkling2/logits.hip): the softcapped unembed, the greedy pick, bf16 rows.
const std = @import("std");
const hip = @import("hip");
const dense = @import("inkling2_dense_hip");
const config = dense.config;

/// Most rows a call takes: the CUDA engine's 128-row shared round (loop_engine.zig's round_rows).
pub const max_rows = 128;
/// The unembed's blocks, as inkling2_dense lays HIP-DOT-Q4's quads: 64 logit columns and 16 rows a block of 256.
pub const threads = dense.threads;
pub const block_columns = dense.block_columns;
pub const group_rows = dense.group_rows;
/// The greedy pick's block, one a row, and the bf16 rows' block, one value a thread.
pub const pick_threads = 1024;
pub const bf16_threads = 256;

/// A checkpoint's logits as the launches serve them: the unembed's depth, real columns and cap, from its config.
pub const Geometry = struct { hidden: u32, vocab: u32, unpadded: u32, cap: f32 };

/// A checkpoint's logits geometry from its parsed text config, refusing by name, `why` set, what the kernels lack.
pub fn geometry(t: *const config.Text, why: *config.Why) error{ UnsupportedDenseDepth, UnsupportedLogitsCap }!Geometry {
    _ = try dense.geometry(t, why); // the unembed's depth is hidden_size, which HIP-DOT-Q4 takes in whole rounds
    if (!capServed(t.logit_cap)) {
        why.set("final_logit_softcapping {d} is not a positive finite number: HIP-SOFTCAP-Z divides each logit by it", .{t.logit_cap});
        return error.UnsupportedLogitsCap;
    }
    return .{ .hidden = t.hidden, .vocab = t.vocab, .unpadded = t.unpadded_vocab, .cap = t.logit_cap };
}

fn capServed(cap: f32) bool {
    return std.math.isFinite(cap) and cap > 0;
}

/// The unembed's launch: the served kernel, or a control (device tanhf, cap before the round, x * (1 / cap), W32).
pub const Plant = enum { served, tanhf, cap_first, recip, w32 };
/// The greedy pick's launch: HIP-TOP1, or a control (ties to the higher id, NaN never first).
pub const PickPlant = enum { served, high_id, nan_last };
/// The bf16 rows' launch: round to nearest even, or the control that truncates.
pub const RowsPlant = enum { served, truncate };

const names = [_][:0]const u8{
    "tf_ink2_logits", "tf_ink2_logits_ctl_tanhf", "tf_ink2_logits_ctl_cap_first", "tf_ink2_logits_ctl_recip", "tf_ink2_logits_ctl_w32",
    "tf_ink2_top1",   "tf_ink2_top1_ctl_high_id", "tf_ink2_top1_ctl_nan_last",    "tf_ink2_tobf",             "tf_ink2_tobf_ctl_truncate",
};
const pick_first = @typeInfo(Plant).@"enum".field_names.len;
const rows_first = pick_first + @typeInfo(PickPlant).@"enum".field_names.len;

/// The inkling2_logits image's launches (hip.kernels.Group.inkling2_logits): each kernel, then its controls.
pub const Kernels = struct {
    mod: hip.Module,
    fns: [names.len]hip.Function,

    pub fn load(r: *const hip.Runtime, image: []align(8) const u8) !Kernels {
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try hip.Module.load(r, image);
        errdefer mod.unload();
        var k: Kernels = .{ .mod = mod, .fns = undefined };
        inline for (&k.fns, names) |*f, name| f.* = try mod.function(name);
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

/// One unembed: x bf16 [head0 + rows][k], w bf16 [n][k], out f32 [rows][n]; logit (r, c) caps x[head0 + r] . w[c].
pub const Call = struct { x: u64, head0: u32 = 0, rows: u32, w: u64, n: u32, k: u32, cap: f32, out: u64 };

/// Each row's logits under HIP-DOT-Q4 and HIP-SOFTCAP-Z: ztanh(bf16(dot) / cap) * cap, stored in f32.
pub fn logits(k: *const Kernels, s: hip.Stream, c: Call) !void {
    return logitsAs(k, s, .served, c);
}

/// `logits` through a contract control's kernel (or the served one).
pub fn logitsAs(k: *const Kernels, s: hip.Stream, which: Plant, c: Call) !void {
    if (c.k == 0 or c.k % dense.depth_step != 0 or c.k > std.math.maxInt(c_int)) return error.UnsupportedDenseDepth;
    if (!capServed(c.cap)) return error.UnsupportedLogitsCap;
    if (c.rows == 0 or c.rows > max_rows or c.n == 0 or c.n > std.math.maxInt(c_int)) return error.Inkling2LogitsShape;
    if (c.x % 16 != 0 or c.w % 16 != 0 or c.out % 4 != 0) return error.Inkling2LogitsAlign; // x and w load 16 bytes at a time
    var a: hip.launch.Args = .{};
    try a.add(c.x + @as(u64, c.head0) * c.k * 2);
    try a.add(c.w);
    try a.add(c.out);
    try a.add(@as(c_int, @intCast(c.n)));
    try a.add(@as(c_int, @intCast(c.rows)));
    try a.add(@as(c_int, @intCast(c.k)));
    try a.add(c.cap);
    const grid: hip.launch.Dim3 = .{ .x = std.math.divCeil(u32, c.n, block_columns) catch unreachable, .y = std.math.divCeil(u32, c.rows, group_rows) catch unreachable };
    try hip.launch.launch(k.fns[@backingInt(which)], .{ .grid = grid, .block = .{ .x = threads } }, s, &a);
}

/// A greedy pick a row of x f32 [rows][stride], over its first n columns: id i32 gets base + pick, val f32 its logit.
pub const Pick = struct { x: u64, stride: u32, n: u32, rows: u32, base: u32 = 0, val: u64, id: u64 };

/// Each row's HIP-TOP1 pick: a NaN first, then the larger value, then the lower id.
pub fn top1(k: *const Kernels, s: hip.Stream, p: Pick) !void {
    return top1As(k, s, .served, p);
}

/// `top1` through a contract control's kernel (or the served one).
pub fn top1As(k: *const Kernels, s: hip.Stream, which: PickPlant, p: Pick) !void {
    if (p.rows == 0 or p.rows > max_rows or p.n == 0 or p.n > p.stride or p.stride > std.math.maxInt(c_int)) return error.Inkling2LogitsShape;
    if (@as(u64, p.base) + p.n - 1 > std.math.maxInt(c_int)) return error.Inkling2LogitsShape; // the last column's id
    if (p.x % 4 != 0 or p.val % 4 != 0 or p.id % 4 != 0) return error.Inkling2LogitsAlign;
    var a: hip.launch.Args = .{};
    try a.add(p.x);
    try a.add(@as(c_int, @intCast(p.stride)));
    try a.add(@as(c_int, @intCast(p.n)));
    try a.add(@as(c_int, @intCast(p.base)));
    try a.add(p.val);
    try a.add(p.id);
    try hip.launch.launch(k.fns[pick_first + @backingInt(which)], .{ .grid = .{ .x = p.rows }, .block = .{ .x = pick_threads } }, s, &a);
}

/// fp32 logits rows as the drawer's bf16 rows: x f32 [rows][stride] to out [rows][out_stride] from col0, width columns.
pub const Bf16Rows = struct { x: u64, stride: u32, n: u32, rows: u32, out: u64, out_stride: u32, col0: u32 = 0, width: u32 };

/// Each row's first n logits rounded to nearest even (NaN to 0x7fc0), the rest of its width -inf.
pub fn tobf(k: *const Kernels, s: hip.Stream, r: Bf16Rows) !void {
    return tobfAs(k, s, .served, r);
}

/// `tobf` through a contract control's kernel (or the served one).
pub fn tobfAs(k: *const Kernels, s: hip.Stream, which: RowsPlant, r: Bf16Rows) !void {
    const end = @as(u64, r.col0) + r.width;
    if (r.rows == 0 or r.rows > max_rows or r.width == 0 or r.n > r.width or r.n > r.stride or end > r.out_stride) return error.Inkling2LogitsShape;
    if (r.stride > std.math.maxInt(c_int) or r.out_stride > std.math.maxInt(c_int)) return error.Inkling2LogitsShape;
    if (r.x % 4 != 0 or r.out % 2 != 0) return error.Inkling2LogitsAlign;
    var a: hip.launch.Args = .{};
    try a.add(r.x);
    try a.add(@as(c_int, @intCast(r.stride)));
    try a.add(@as(c_int, @intCast(r.n)));
    try a.add(r.out);
    try a.add(@as(c_int, @intCast(r.out_stride)));
    try a.add(@as(c_int, @intCast(r.col0)));
    try a.add(@as(c_int, @intCast(r.width)));
    const grid: hip.launch.Dim3 = .{ .x = std.math.divCeil(u32, r.width, bf16_threads) catch unreachable, .y = r.rows };
    try hip.launch.launch(k.fns[rows_first + @backingInt(which)], .{ .grid = grid, .block = .{ .x = bf16_threads } }, s, &a);
}

test {
    _ = @import("hip_logits_test.zig");
}
