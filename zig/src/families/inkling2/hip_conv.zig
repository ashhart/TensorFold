//! Inkling 2's short convolutions, their rewind and the router's picks on HIP (zig/kernels/hip/inkling2/conv.hip).
const std = @import("std");
const hip = @import("hip");
const dense = @import("inkling2_dense_hip");
const config = dense.config;

/// Most rows a conv or route call takes: the CUDA engine's 2,048-row prompt chunk.
pub const max_rows = dense.max_rows;
/// Sites a conv launch takes: a layer's k and v convs, or one attention or MLP conv.
pub const max_sites = 2;
/// Rows a conv block walks in order; a later block recomputes the three inputs before its first row.
pub const block_rows = 32;
/// Threads a conv or rewind block, one channel each.
pub const threads = 256;
/// Most rows a rewind keeps: the engine's verify window (loop_engine.zig's window_rows).
pub const max_window = 16;
/// The router's most experts: 16 a lane of the one wave that takes a row.
pub const max_experts = 512;
/// The router's most picks a row: the most routes a token HIP3's expert launches take.
pub const max_topk = 16;
/// Threads a route block: eight waves, a row each.
pub const route_threads = 256;
pub const route_rows = route_threads / 32;

/// A checkpoint's convs and router as the launches serve them, from its text config.
pub const Geometry = struct {
    hidden: u32,
    local_kv: u32,
    global_kv: u32,
    global_heads: u32,
    experts: u32,
    topk: u32,
    scale: f32,
    visits: u32,

    /// A layer's k and v convs' channels: its key heads times head_dim.
    pub fn kv(g: Geometry, global: bool) u32 {
        return if (global) g.global_kv else g.local_kv;
    }
};

/// Refusals of a config the router cannot serve, each named for the bound it passes.
pub const Refusal = error{ UnsupportedRouterExperts, UnsupportedRouterTopk };

/// A checkpoint's conv and router geometry from its parsed text config, refusing by name, `why` set, what it lacks.
pub fn geometry(t: *const config.Text, why: *config.Why) Refusal!Geometry {
    if (t.experts > max_experts) {
        why.set("n_routed_experts {d} is past {d}, the most the HIP router takes: 16 a lane of the wave that takes a row", .{ t.experts, max_experts });
        return error.UnsupportedRouterExperts;
    }
    if (t.topk > max_topk) {
        why.set("num_experts_per_tok {d} is past {d}, the most routes a token the HIP expert kernels take", .{ t.topk, max_topk });
        return error.UnsupportedRouterTopk;
    }
    const kv = struct {
        fn of(h: config.Heads) u32 {
            return h.kv * h.dim;
        }
    }.of;
    return .{ .hidden = t.hidden, .local_kv = kv(t.local), .global_kv = kv(t.global), .global_heads = t.global.kv, .experts = t.experts, .topk = t.topk, .scale = t.route_scale, .visits = t.visitCount() };
}

/// A conv launch: HIP-CONV-S4/D4 and HIP-RESID, or a contract control.
pub const Plant = enum { served, x_first, reversed, recip, unfused, wsum_bf16, raw_y, zero_base, state_late };
/// A rewind launch: the kept rows' last three inputs, or the control that reads one row late.
pub const RewindPlant = enum { served, late };
/// A route launch: HIP-SIGMOID-Z and HIP-ROUTE-ID, or a contract control.
pub const RoutePlant = enum { served, high_id, nan_last, sel_den, eps_first, sel_order, expf };

const names = [_][:0]const u8{
    "tf_ink2_conv",                "tf_ink2_conv_ctl_x_first",   "tf_ink2_conv_ctl_reversed",    "tf_ink2_conv_ctl_recip",
    "tf_ink2_conv_ctl_unfused",    "tf_ink2_conv_ctl_wsum_bf16", "tf_ink2_conv_ctl_raw_y",       "tf_ink2_conv_ctl_zero_base",
    "tf_ink2_conv_ctl_state_late", "tf_ink2_conv_rewind",        "tf_ink2_conv_rewind_ctl_late", "tf_ink2_route",
    "tf_ink2_route_ctl_high_id",   "tf_ink2_route_ctl_nan_last", "tf_ink2_route_ctl_sel_den",    "tf_ink2_route_ctl_eps_first",
    "tf_ink2_route_ctl_sel_order", "tf_ink2_route_ctl_expf",
};
const rewind_first = @typeInfo(Plant).@"enum".field_names.len;
const route_first = rewind_first + @typeInfo(RewindPlant).@"enum".field_names.len;

/// The inkling2_conv image's launches (hip.kernels.Group.inkling2_conv): each kernel, then its controls.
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

/// What a conv site writes (HIP-RESID's modes): y, out = bf16(y); t, resid = p + bf16(y); p, out = bf16(t + bf16(y)).
pub const Mode = enum(u32) { y, t, p };

/// One conv site of a launch (conv.hip's Site): x bf16 [rows][c] through its taps, its state carried.
pub const Site = extern struct {
    x: u64,
    /// f32 [3][c], the last three inputs, oldest first: read and written in place.
    state: u64,
    /// Static bf16 [c][4], oldest tap first; a dynamic conv's static part, bf16 [4][c], lag 0 first.
    w: u64,
    /// A dynamic conv's taps, bf16 [rows][heads][4] (the dense projections' bf16 taps); 0: a static conv.
    dyn: u64 = 0,
    /// Mode t: bf16 p [rows][c]; 0 at a block boundary.
    base: u64 = 0,
    /// f32 t [rows][c]: mode t writes it, mode p reads it.
    resid: u64 = 0,
    /// bf16 [rows][c]: modes y and p.
    out: u64 = 0,
    /// f32 [rows][c]: each row's input as the state keeps it; 0: not recorded.
    hist: u64 = 0,
    c: u32,
    heads: u32 = 0,
    mode: u32,
    pad: u32 = 0,
};

/// Each site's rows through HIP-CONV-S4 or HIP-CONV-D4 and HIP-RESID's mode, its state left at its last three inputs.
pub fn conv(k: *const Kernels, s: hip.Stream, sites: []const Site, rows: u32) !void {
    return convAs(k, s, .served, sites, rows);
}

/// `conv` through a contract control's kernel (or the served one).
pub fn convAs(k: *const Kernels, s: hip.Stream, which: Plant, sites: []const Site, rows: u32) !void {
    if (sites.len == 0 or sites.len > max_sites or rows == 0 or rows > max_rows) return error.Inkling2ConvShape;
    var all: [max_sites]Site = @splat(std.mem.zeroes(Site));
    var widest: u32 = 0;
    for (sites, 0..) |x, i| {
        try checkSite(x, rows);
        widest = @max(widest, x.c);
        all[i] = x;
    }
    var a: hip.launch.Args = .{};
    try a.add(all);
    try a.add(@as(c_int, @intCast(sites.len)));
    try a.add(@as(c_int, @intCast(rows)));
    const grid: hip.launch.Dim3 = .{ .x = divCeil(widest, threads), .y = @intCast(sites.len), .z = divCeil(rows, block_rows) };
    try hip.launch.launch(k.fns[@backingInt(which)], .{ .grid = grid, .block = .{ .x = threads } }, s, &a);
}

/// Site checks: channels, required buffers, mode outputs, disjoint x/out past 32 rows, whole heads and alignment.
fn checkSite(x: Site, rows: u32) !void {
    if (x.c == 0 or x.c > std.math.maxInt(c_int) or x.x == 0 or x.state == 0 or x.w == 0) return error.Inkling2ConvShape;
    const row_bytes = @as(u64, rows) * @as(u64, x.c) * 2;
    if (rows > block_rows and x.out != 0 and overlaps(x.x, x.out, row_bytes)) return error.Inkling2ConvShape; // blocks read prior x rows
    const mode = std.enums.fromInt(Mode, x.mode) orelse return error.Inkling2ConvShape;
    const writes = switch (mode) {
        .y => x.out != 0,
        .t => x.resid != 0,
        .p => x.resid != 0 and x.out != 0,
    };
    if (!writes) return error.Inkling2ConvShape;
    if (x.dyn != 0 and (x.heads == 0 or x.c % x.heads != 0)) return error.Inkling2ConvShape; // each head's channels share its taps
    for ([_]u64{ x.x, x.w, x.dyn, x.base, x.out }) |p| if (p % 2 != 0) return error.Inkling2ConvAlign;
    for ([_]u64{ x.state, x.resid, x.hist }) |p| if (p % 4 != 0) return error.Inkling2ConvAlign;
}

fn overlaps(a: u64, b: u64, bytes: u64) bool {
    return a < b +| bytes and b < a +| bytes;
}

fn divCeil(n: u32, d: u32) u32 {
    return std.math.divCeil(u32, n, d) catch unreachable;
}

/// A conv site's rewind entry (conv.hip's RewindSite): its state, byte offsets of its rows in a hist and in a backup.
pub const RewindSite = extern struct { state: u64, hist: i64, backup: i64, c: i32, pad: i32 = 0 };

/// A window keeps `kept` rows: every site's state becomes the last three of (its backup's three, its kept hist rows).
pub const Rewind = struct { sites: u64, n_sites: u32, widest: u32, backup: u64, hist: u64, kept: u32 };

pub fn rewind(k: *const Kernels, s: hip.Stream, r: Rewind) !void {
    return rewindAs(k, s, .served, r);
}

/// `rewind` through a contract control's kernel (or the served one).
pub fn rewindAs(k: *const Kernels, s: hip.Stream, which: RewindPlant, r: Rewind) !void {
    if (r.n_sites == 0 or r.widest == 0 or r.widest > std.math.maxInt(c_int) or r.kept > max_window) return error.Inkling2ConvShape;
    if (r.sites % 8 != 0 or r.backup % 4 != 0 or r.hist % 4 != 0) return error.Inkling2ConvAlign;
    var a: hip.launch.Args = .{};
    for ([_]u64{ r.sites, r.backup, r.hist }) |v| try a.add(v);
    try a.add(@as(c_int, @intCast(r.kept)));
    const grid: hip.launch.Dim3 = .{ .x = divCeil(r.widest, threads), .y = r.n_sites };
    try hip.launch.launch(k.fns[rewind_first + @backingInt(which)], .{ .grid = grid, .block = .{ .x = threads } }, s, &a);
}

/// The router over the dense projections' f32 dots [rows][experts]: ids i32 and weights f32 [rows][topk].
pub const Route = struct { scores: u64, bias: u64, ids: u64, weights: u64, rows: u32, experts: u32, topk: u32, scale: f32 };

/// Each row's picks under HIP-SIGMOID-Z and HIP-ROUTE-ID, in ascending id, with their weights.
pub fn route(k: *const Kernels, s: hip.Stream, r: Route) !void {
    return routeAs(k, s, .served, r);
}

/// `route` through a contract control's kernel (or the served one).
pub fn routeAs(k: *const Kernels, s: hip.Stream, which: RoutePlant, r: Route) !void {
    if (r.experts == 0 or r.experts > max_experts) return error.UnsupportedRouterExperts;
    if (r.topk == 0 or r.topk > max_topk or r.topk > r.experts) return error.UnsupportedRouterTopk;
    if (r.rows == 0 or r.rows > max_rows) return error.Inkling2ConvShape;
    for ([_]u64{ r.scores, r.bias, r.ids, r.weights }) |p| if (p % 4 != 0) return error.Inkling2ConvAlign;
    var a: hip.launch.Args = .{};
    for ([_]u64{ r.scores, r.bias, r.ids, r.weights }) |v| try a.add(v);
    for ([_]u32{ r.rows, r.experts, r.topk }) |v| try a.add(@as(c_int, @intCast(v)));
    try a.add(r.scale);
    const grid: hip.launch.Dim3 = .{ .x = divCeil(r.rows, route_rows) };
    try hip.launch.launch(k.fns[route_first + @backingInt(which)], .{ .grid = grid, .block = .{ .x = route_threads } }, s, &a);
}

test {
    _ = @import("hip_conv_test.zig");
}
