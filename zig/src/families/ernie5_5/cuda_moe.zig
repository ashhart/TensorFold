//! ERNIE 5.5's MoE kernels (ernie5_5/moe.cu): the router's picks and weights, a range's slots, a rank's partial.
const cuda = @import("cuda");
pub const route = @import("route.zig");

pub const threads = 64;

pub const Moe = struct {
    mod: cuda.Module,
    route_fn: cuda.Function,
    own_fn: cuda.Function,
    combine_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Moe {
        var mod = try cuda.Module.load(d, cuda.kernels.ernie5_5_moe);
        errdefer mod.unload();
        return .{ .mod = mod, .route_fn = try mod.function("tf_ernie55_route"), .own_fn = try mod.function("tf_ernie55_moe_own"), .combine_fn = try mod.function("tf_ernie55_moe_combine") };
    }

    pub fn unload(x: *Moe) void {
        x.mod.unload();
    }

    /// fp32 logits [rows][2 x 512] (ls apart), f32 bias and scale [512] into int32 ids and fp32 weights [rows][k].
    pub fn picks(x: *const Moe, s: cuda.Stream, logits: u64, bias: u64, scale: u64, ids: u64, wts: u64, sh: route.Shape) !void {
        try launch(x.route_fn, s, logits, bias, scale, ids, wts, sh);
    }

    /// The pairs' experts in [first, first + count) as ids from 0 (else -1) and their weights (else 0), each if asked.
    pub fn own(x: *const Moe, s: cuda.Stream, o: Own) !void {
        try launchOwn(x.own_fn, s, o);
    }

    /// A rank's fp32 partial from its slots alone: moe_glue's combine's bytes over a y zeroed at the others'.
    pub fn combine(x: *const Moe, s: cuda.Stream, p: Partial) !void {
        try launchCombine(x.combine_fn, s, p);
    }
};

/// fp32 y [rows][slots][dims] (read where own >= 0), fp32 weights and int32 own [rows][slots]; fp32 out [rows][dims].
pub const Partial = struct { y: u64, wts: u64, own: u64, out: u64, rows: usize, slots: usize, dims: usize };

/// The block of tf_ernie55_moe_combine: a row's dims 256 at a time.
pub const combine_threads = 256;

/// `f`, tf_ernie55_moe_combine or a control, a row's block of dims a block.
pub fn launchCombine(f: cuda.Function, s: cuda.Stream, p: Partial) !void {
    if (p.rows == 0 or p.dims == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ p.y, p.wts, p.own, p.out }) |v| a.add(v);
    inline for (.{ p.slots, p.dims }) |v| a.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast((p.dims + combine_threads - 1) / combine_threads) }, .block = .{ .x = combine_threads } }, s, &a);
}

/// A range's slots: int32 ids and fp32 weights [pairs] in; the range's ids and weights out (0: that one not written).
pub const Own = struct { ids: u64, wts: u64 = 0, ids_out: u64 = 0, wts_out: u64 = 0, pairs: usize, first: usize, count: usize };

/// The block of tf_ernie55_moe_own.
pub const own_threads = 256;

/// `f`, tf_ernie55_route or an entry of the image with its arguments, one row a block.
pub fn launch(f: cuda.Function, s: cuda.Stream, logits: u64, bias: u64, scale: u64, ids: u64, wts: u64, sh: route.Shape) !void {
    try route.check(sh);
    if (sh.rows == 0) return;
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(@as(i64, @intCast(sh.ls)));
    inline for (.{ bias, scale, ids, wts }) |v| a.add(v);
    a.add(@as(c_int, @intCast(sh.k)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(sh.rows) }, .block = .{ .x = threads } }, s, &a);
}

/// `f`, tf_ernie55_moe_own or a control, a pair a thread.
pub fn launchOwn(f: cuda.Function, s: cuda.Stream, o: Own) !void {
    if (o.wts_out != 0 and o.wts == 0) return error.OwnShape;
    if (o.pairs == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ o.ids, o.wts, o.ids_out, o.wts_out }) |v| a.add(v);
    inline for (.{ o.pairs, o.first, o.count }) |v| a.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((o.pairs + own_threads - 1) / own_threads) }, .block = .{ .x = own_threads } }, s, &a);
}
