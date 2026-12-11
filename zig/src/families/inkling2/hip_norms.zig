//! Inkling 2's embedding norm and attention-residual mixes on HIP (zig/kernels/hip/inkling2/norms.hip).
const std = @import("std");
const hip = @import("hip");
const config = @import("inkling2_family").config;

/// Most rows a call takes: the CUDA engine's 2,048-row prompt chunk.
pub const max_rows = 2048;
/// Most completed blocks a residual call reads, and its sources with the partial.
pub const max_blocks = config.max_blocks;
pub const max_sources = max_blocks + 1;
/// Most queries a residual call takes: a global layer's q, k and v.
pub const max_queries = 3;
/// A row's elements a W32 round takes, 8 to each of 32 lanes: hidden sizes are whole rounds.
pub const width_step = 256;
/// Threads a block, which takes one row.
pub const threads = 256;

/// A checkpoint's norms and residual mixes as the launches serve them, from its text config.
pub const Geometry = struct {
    hidden: u32,
    eps: f32,
    /// Most sources a mix reads: the completed blocks of the last layer, then the partial.
    sources: u32,
};

/// Refusals of a config the kernels cannot serve, each named for what it lacks.
pub const Refusal = error{ UnsupportedNormsHidden, UnsupportedNormsSources };

/// A checkpoint's geometry from its text config, refusing by name (`why` set) a width or block count the kernels lack.
pub fn geometry(t: *const config.Text, why: *config.Why) Refusal!Geometry {
    if (t.hidden % width_step != 0) {
        why.set("hidden_size {d} is not a multiple of {d}: HIP-RMS-W32 gives each of 32 lanes whole chunks of 8", .{ t.hidden, width_step });
        return error.UnsupportedNormsHidden;
    }
    const blocks = std.math.divCeil(u32, t.layers, t.block) catch {
        why.set("block size {d} must be at least 1 to bound residual sources", .{t.block});
        return error.UnsupportedNormsSources;
    };
    if (blocks > max_blocks) {
        why.set("{d} completed blocks exceed the {d} blocks HIP-AR-SHARES holds", .{ blocks, max_blocks });
        return error.UnsupportedNormsSources;
    }
    return .{ .hidden = t.hidden, .eps = t.eps, .sources = blocks + 1 };
}

/// binary32(1 / sqrt(hidden)), rounded once from the float64 quotient: Mini's 1/48, the tiny checkpoint's 1/16.
pub fn queryScale(hidden: usize) f32 {
    return @floatCast(1 / @sqrt(@as(f64, @floatFromInt(hidden))));
}

/// A launch's arithmetic: the named baselines, or a contract control.
pub const Plant = enum { served, rsqrt, serial_rho, serial_dot, butterfly_desc, unfused_sq, fused_shares, sources_desc, expf, norm_bf16, h_bf16, skip_source, no_norm, eps_fixed };

/// The group's kernels: the embedding norm, the raw f32 residual and the normed residual mix.
pub const Kernel = enum { embed, ar, mix };

/// Each kernel's served launch, then the controls it is built with (norms.hip's instantiations).
pub fn plants(kernel: Kernel) []const Plant {
    return switch (kernel) {
        .embed => &.{ .served, .serial_rho, .norm_bf16, .eps_fixed },
        .ar => &.{ .served, .rsqrt, .serial_rho, .serial_dot, .butterfly_desc, .unfused_sq, .fused_shares, .sources_desc, .expf, .eps_fixed },
        .mix => &.{ .served, .serial_rho, .butterfly_desc, .h_bf16, .skip_source, .norm_bf16, .no_norm, .eps_fixed },
    };
}

const kernel_count = blk: {
    var n: usize = 0;
    for (std.enums.values(Kernel)) |kernel| n += plants(kernel).len;
    break :blk n;
};

/// Every launch's symbol, in the order `plants` lists them: tf_ink2_<kernel>, then tf_ink2_<kernel>_ctl_<plant>.
pub const names = blk: {
    var out: [kernel_count][:0]const u8 = undefined;
    var i: usize = 0;
    for (std.enums.values(Kernel)) |kernel| for (plants(kernel)) |p| {
        out[i] = if (p == .served) "tf_ink2_" ++ @tagName(kernel) else "tf_ink2_" ++ @tagName(kernel) ++ "_ctl_" ++ @tagName(p);
        i += 1;
    };
    break :blk out;
};

/// The launch of `kernel` with `p`, or null where that kernel is not built with that control.
pub fn index(kernel: Kernel, p: Plant) ?usize {
    var at: usize = 0;
    for (std.enums.values(Kernel)) |kk| {
        for (plants(kk), 0..) |q, i| if (kk == kernel and q == p) return at + i;
        at += plants(kk).len;
    }
    return null;
}

/// The inkling2_norms image's launches (hip.kernels.Group.inkling2_norms), in `names` order.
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

/// An embedding call: each row's token (int32 on the device) through its table row and embed_norm into out.
pub const Embed = struct {
    /// int32 [rows], each a row of the table: the engine checks the tokens before any launch.
    ids: u64,
    /// bf16 [vocab][hidden].
    table: u64,
    /// bf16 [hidden], embed_norm.weight.
    weight: u64,
    /// bf16 [rows][hidden].
    out: u64,
    rows: u32,
    hidden: u32,
    eps: f32,
};

/// Each row's embedding under HIP-RMS-W32 and HIP-NORM-W.
pub fn embed(k: *const Kernels, s: hip.Stream, e: Embed) !void {
    return embedAs(k, s, .served, e);
}

/// `embed` through a contract control's kernel (or the served one).
pub fn embedAs(k: *const Kernels, s: hip.Stream, which: Plant, e: Embed) !void {
    const f = index(.embed, which) orelse return error.Inkling2NormsControl;
    try checkHidden(e.hidden);
    if (e.rows == 0 or e.rows > max_rows or e.ids == 0 or e.table == 0 or e.weight == 0 or e.out == 0) return error.Inkling2NormsShape;
    if (e.ids % 4 != 0) return error.Inkling2NormsAlign;
    for ([_]u64{ e.table, e.weight, e.out }) |p| if (p % 16 != 0) return error.Inkling2NormsAlign;
    var a: hip.launch.Args = .{};
    for ([_]u64{ e.ids, e.table, e.weight, e.out }) |v| try a.add(v);
    try a.add(@as(c_int, @intCast(e.hidden)));
    try a.add(e.eps);
    try hip.launch.launch(k.fns[f], .{ .grid = .{ .x = e.rows }, .block = .{ .x = threads } }, s, &a);
}

/// A width the kernels take: whole W32 rounds, and an int on the device.
fn checkHidden(hidden: u32) !void {
    if (hidden == 0 or hidden % width_step != 0 or hidden > std.math.maxInt(c_int)) return error.UnsupportedNormsHidden;
}

/// A residual call: up to eight completed blocks and the partial, against nq queries, for each row.
pub const Mix = struct {
    /// bf16 [rows][hidden] each, the completed blocks in order.
    blocks: []const u64 = &.{},
    /// [rows][hidden], bf16 or f32: always the last source.
    partial: u64,
    partial_bf16: bool,
    /// f32 [nq][hidden]; 0 (`mix` only, one query, no blocks): no residual, the partial alone normed.
    query: u64,
    /// `mix`: each query's bf16 [hidden] RMSNorm weight after its residual.
    norms: [max_queries]u64 = @splat(0),
    /// `ar`: f32 [nq][rows][hidden]; `mix`: bf16 [nq][rows][hidden].
    out: u64,
    nq: u32,
    rows: u32,
    hidden: u32,
    eps: f32,
};

/// The device's view of a residual call (norms.hip's Mix), field for field.
pub const Args = extern struct {
    blocks: [max_blocks]u64,
    partial: u64,
    query: u64,
    norms: [max_queries]u64,
    out: u64,
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    hidden: i32,
    eps: f32,
    scale: f32,
    pad: i32 = 0,
};

/// Each row's f32 residual for each query under HIP-RMS-W32, HIP-RETRIEVE-W32 and HIP-AR-SHARES, unrounded.
pub fn ar(k: *const Kernels, s: hip.Stream, m: Mix) !void {
    return arAs(k, s, .served, m);
}

/// `ar` through a contract control's kernel (or the served one).
pub fn arAs(k: *const Kernels, s: hip.Stream, which: Plant, m: Mix) !void {
    const f = index(.ar, which) orelse return error.Inkling2NormsControl;
    if (m.query == 0) return error.Inkling2NormsShape;
    try go(k, s, f, try args(m, false));
}

/// Each row's residual for each query, then its HIP-RMS-W32 and HIP-NORM-W, in bf16; query 0 norms the partial alone.
pub fn mix(k: *const Kernels, s: hip.Stream, m: Mix) !void {
    return mixAs(k, s, .served, m);
}

/// `mix` through a contract control's kernel (or the served one).
pub fn mixAs(k: *const Kernels, s: hip.Stream, which: Plant, m: Mix) !void {
    const f = index(.mix, which) orelse return error.Inkling2NormsControl;
    if (m.query == 0 and (m.blocks.len != 0 or m.nq != 1)) return error.Inkling2NormsShape;
    try go(k, s, f, try args(m, true));
}

/// A residual call's device arguments, refusing what the kernels cannot serve; `normed` reads a norm a query.
fn args(m: Mix, normed: bool) !Args {
    if (m.blocks.len > max_blocks) return error.UnsupportedNormsSources;
    if (m.nq == 0 or m.nq > max_queries) return error.UnsupportedNormsQueries;
    try checkHidden(m.hidden);
    if (m.rows == 0 or m.rows > max_rows or m.partial == 0 or m.out == 0) return error.Inkling2NormsShape;
    var a: Args = .{ .blocks = @splat(0), .partial = m.partial, .query = m.query, .norms = @splat(0), .out = m.out, .n_blocks = @intCast(m.blocks.len), .partial_bf16 = @intFromBool(m.partial_bf16), .nq = @intCast(m.nq), .rows = @intCast(m.rows), .hidden = @intCast(m.hidden), .eps = m.eps, .scale = queryScale(m.hidden) };
    for (m.blocks, 0..) |b, i| {
        if (b == 0) return error.Inkling2NormsShape;
        a.blocks[i] = b;
    }
    if (normed) for (m.norms[0..m.nq], 0..) |n, i| {
        if (n == 0) return error.Inkling2NormsShape;
        a.norms[i] = n;
    };
    for (a.blocks ++ [_]u64{ a.partial, a.query, a.out } ++ a.norms) |p| if (p % 16 != 0) return error.Inkling2NormsAlign;
    return a;
}

fn go(k: *const Kernels, s: hip.Stream, f: usize, a: Args) !void {
    var la: hip.launch.Args = .{};
    try la.add(a);
    try hip.launch.launch(k.fns[f], .{ .grid = .{ .x = @intCast(a.rows) }, .block = .{ .x = threads } }, s, &la);
}

test {
    _ = @import("hip_norms_test.zig");
}
