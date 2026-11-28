//! Inkling 2's dense bf16 projections on HIP (zig/kernels/hip/inkling2/dense.hip): shapes, checks and launches.
const std = @import("std");
const hip = @import("hip");
pub const config = @import("inkling2_family").config;

/// HIP-DOT-Q4's chains an output and the contiguous inputs each chain takes a step: input e goes to (e / 32) % 4.
pub const chains = 4;
pub const group = 32;
/// A depth the kernel takes: a whole number of rounds, so every chain sums the same count of groups.
pub const depth_step = chains * group;
/// Most rows a call takes: the CUDA engine's 2,048-row prompt chunk.
pub const max_rows = 2048;
/// Most segments a call takes: q, k, v, rel, gate, sink and a global layer's k and v taps.
pub const max_segments = 8;
/// Rows a weight read serves: each lane keeps one sum a row.
pub const group_rows = 16;
/// Threads a block, and the output columns it takes: one a quad of lanes, each lane one chain.
pub const threads = 256;
pub const block_columns = threads / chains;

/// A checkpoint's dense projections as the launches serve them: the widths and depths from its text config.
pub const Geometry = struct {
    hidden: u32,
    local: config.Heads,
    global: config.Heads,
    d_rel: u32,
    experts: u32,

    /// One layer's attention projections' widths (outputs a row); the taps are a global layer's alone.
    pub const Attention = struct { q: u32, kv: u32, rel: u32, sink: u32, taps: u32 };

    pub fn attention(g: Geometry, global: bool) Attention {
        const h = if (global) g.global else g.local;
        return .{ .q = h.q * h.dim, .kv = h.kv * h.dim, .rel = h.q * g.d_rel, .sink = h.q, .taps = if (global) h.kv * config.conv_taps else 0 };
    }

    /// wo's depth on a layer: its query heads times head_dim.
    pub fn woDepth(g: Geometry, global: bool) u32 {
        const h = if (global) g.global else g.local;
        return h.q * h.dim;
    }
};

/// A checkpoint's dense geometry from its parsed text config, refusing by name, `why` set, a depth the kernel lacks.
pub fn geometry(t: *const config.Text, why: *config.Why) error{UnsupportedDenseDepth}!Geometry {
    if (t.hidden % depth_step != 0) {
        why.set("hidden_size {d} is not a multiple of {d}: HIP-DOT-Q4's four chains take whole 32-input chunks", .{ t.hidden, depth_step });
        return error.UnsupportedDenseDepth;
    }
    for ([_]config.Heads{ t.local, t.global }, [_][]const u8{ "swa_", "" }) |h, prefix| if (h.q * h.dim % depth_step != 0) {
        const say = "{s}num_attention_heads {d} x head_dim {d} = {d}, wo's depth, is not a multiple of {d}: HIP-DOT-Q4's four chains take whole 32-input chunks";
        why.set(say, .{ prefix, h.q, h.dim, h.q * h.dim, depth_step });
        return error.UnsupportedDenseDepth;
    };
    return .{ .hidden = t.hidden, .local = t.local, .global = t.global, .d_rel = t.d_rel, .experts = t.experts };
}

/// A launch: the served kernel, or a contract control (another order, products rounded, x a row late, outputs swapped).
pub const Plant = enum { served, w32, serial, quarters, seq_join, unfused, row_late, neighbour };

const names = [_][:0]const u8{
    "tf_ink2_dense",              "tf_ink2_dense_ctl_w32",     "tf_ink2_dense_ctl_serial",   "tf_ink2_dense_ctl_quarters",
    "tf_ink2_dense_ctl_seq_join", "tf_ink2_dense_ctl_unfused", "tf_ink2_dense_ctl_row_late", "tf_ink2_dense_ctl_neighbour",
};

/// The inkling2_dense image's launches (hip.kernels.Group.inkling2_dense): the served kernel, then the controls.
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

/// How a segment's outputs are stored: rounded once to bf16, or the f32 sum.
pub const Out = enum(u32) { bf16, f32 };

/// One segment of a call (dense.hip's Seg): x bf16 [rows][k], w bf16 [n][k], out [rows][n] as `out`.
pub const Segment = extern struct {
    x: u64,
    w: u64,
    out: u64,
    n: u32,
    out_f32: u32,

    pub fn of(x: u64, w: u64, out: u64, n: u32, as: Out) Segment {
        return .{ .x = x, .w = w, .out = out, .n = n, .out_f32 = @backingInt(as) };
    }
};

/// One launch's segments, all of depth k over the same rows.
pub const Call = struct { segments: []const Segment, rows: u32, k: u32 };

/// Each segment's rows times its weight rows under HIP-DOT-Q4, in one launch.
pub fn dense(k: *const Kernels, s: hip.Stream, c: Call) !void {
    return denseAs(k, s, .served, c);
}

/// `dense` through a contract control's kernel (or the served one).
pub fn denseAs(k: *const Kernels, s: hip.Stream, which: Plant, c: Call) !void {
    if (c.k == 0 or c.k % depth_step != 0 or c.k > std.math.maxInt(c_int)) return error.UnsupportedDenseDepth;
    if (c.rows == 0 or c.rows > max_rows or c.segments.len == 0 or c.segments.len > max_segments) return error.Inkling2DenseShape;
    var all: [max_segments]Segment = @splat(std.mem.zeroes(Segment));
    var columns: u64 = 0;
    for (c.segments, 0..) |x, i| {
        if (x.n == 0) return error.Inkling2DenseShape;
        for ([_]u64{ x.x, x.w, x.out }) |p| if (p % 16 != 0) return error.Inkling2DenseAlign;
        columns += x.n;
        all[i] = x;
    }
    if (columns > std.math.maxInt(c_int)) return error.Inkling2DenseShape;
    var a: hip.launch.Args = .{};
    try a.add(all);
    try a.add(@as(c_int, @intCast(c.segments.len)));
    try a.add(@as(c_int, @intCast(c.rows)));
    try a.add(@as(c_int, @intCast(c.k)));
    const grid: hip.launch.Dim3 = .{ .x = @intCast(std.math.divCeil(u64, columns, block_columns) catch unreachable), .y = std.math.divCeil(u32, c.rows, group_rows) catch unreachable };
    try hip.launch.launch(k.fns[@backingInt(which)], .{ .grid = grid, .block = .{ .x = threads } }, s, &a);
}

test {
    _ = @import("hip_dense_test.zig");
}
