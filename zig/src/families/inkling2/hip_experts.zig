//! Inkling 2's routed experts on HIP (zig/kernels/hip/inkling2/experts.hip) under HIP-DOT-Q4: geometry and launches.
const std = @import("std");
const hip = @import("hip");
const family = @import("inkling2_family");
const config = family.config;
const plan = family.plan;

/// Outputs a block (experts.hpp kThreads), and the combine's threads.
pub const block_outputs = 64;
/// Threads a gate/up or down block (experts.hip kWide): a quad of lanes an output, lane j running HIP-DOT-Q4's chain j.
pub const block_threads = 256;
/// The longest reduction and output width a launch takes: the widest the kernel contract proves, Mini's hidden.
pub const max_k = 2304;
/// The most routes a token a launch takes.
pub const max_topk = 16;
/// The most experts a launch takes: the kernels' expert ids and count are 32-bit signed.
pub const max_experts = std.math.maxInt(i32);
/// Most routes (or tokens) a launch's second grid dimension holds.
pub const max_rows = 65535;
/// The softcaps the activation is built with (experts.hpp gateFactor and upFactor).
pub const gate_cap: f32 = 4;
pub const up_cap: f32 = 25;
/// Every bf16 bit pattern: the inputs the activation factors' proof covers.
pub const factor_inputs = 65536;
/// Threads a factor block (tf_ink2_act_factors).
pub const factor_threads = 256;

/// The checkpoint's stored formats: NVFP4 (E2M1 codes, an E4M3 scale per 16, amax and a denominator) or MXFP8.
pub const Format = enum { nvfp4, mxfp8 };

/// One projection's experts on the device, [experts][rows][k] codes and their scales; amax and den are NVFP4's.
pub const Weights = struct { format: Format, codes: u64, scales: u64, amax: u64 = 0, den: u64 = 0 };

/// A call: `rows` tokens (topk routes each), `n` outputs a route, reductions of `k`; ids past `experts` give NaN.
pub const Call = struct { rows: u32, n: u32, k: u32 = 0, topk: u32, experts: u32 };

/// A checkpoint's routed experts as the launches serve them: its hidden and expert widths, experts and routes a token.
pub const Geometry = struct {
    hidden: u32,
    width: u32,
    experts: u32,
    topk: u32,

    /// Gate/up for `rows` tokens: w13's interleaved gate and up rows, 2 x width, against hidden inputs.
    pub fn gateUp(g: Geometry, rows: u32) Call {
        return .{ .rows = rows, .n = g.width, .k = g.hidden, .topk = g.topk, .experts = g.experts };
    }

    /// Down for `rows` tokens' routes: w2's hidden rows against each route's width activations.
    pub fn down(g: Geometry, rows: u32) Call {
        return .{ .rows = rows, .n = g.hidden, .k = g.width, .topk = g.topk, .experts = g.experts };
    }

    /// The combine of `rows` tokens' routes into hidden outputs.
    pub fn combine(g: Geometry, rows: u32) Call {
        return .{ .rows = rows, .n = g.hidden, .topk = g.topk, .experts = g.experts };
    }
};

/// The geometries the kernel contract covers: Inkling 2 Mini's and tiny-inkling2-mini's.
pub const mini: Geometry = .{ .hidden = 2304, .width = 1152, .experts = 128, .topk = 8 };
pub const tiny_mini: Geometry = .{ .hidden = 256, .width = 256, .experts = 16, .topk = 4 };

/// Refusals of a config the kernels cannot serve, each named for the bound it passes.
pub const Refusal = error{ UnsupportedExpertWidth, UnsupportedExpertTopk, UnsupportedExpertCount, UnsupportedExpertSoftcap };

/// A checkpoint's expert geometry from its parsed text config, refusing by name, with `why` set, what the kernels lack.
pub fn geometry(t: *const config.Text, why: *config.Why) Refusal!Geometry {
    for ([_]struct { []const u8, u32 }{ .{ "hidden_size", t.hidden }, .{ "intermediate_size", t.expert_inter } }) |w| if (w[1] > max_k) {
        why.set("{s} {d} is past {d}, the widest reduction and output the HIP expert kernels take", .{ w[0], w[1], max_k });
        return error.UnsupportedExpertWidth;
    };
    if (t.topk > max_topk) {
        why.set("num_experts_per_tok {d} is past {d}, the most routes a token the HIP expert kernels take", .{ t.topk, max_topk });
        return error.UnsupportedExpertTopk;
    }
    if (t.experts > max_experts) {
        why.set("n_routed_experts {d} is past {d}, the HIP expert kernels' 32-bit signed expert ids", .{ t.experts, max_experts });
        return error.UnsupportedExpertCount;
    }
    for ([_]struct { []const u8, f32, f32 }{ .{ "mlp_gate_softcap", t.gate_cap, gate_cap }, .{ "mlp_up_softcap", t.up_cap, up_cap } }) |c| if (c[1] != c[2]) {
        why.set("{s} {d} is not {d}, the softcap the HIP experts' activation is built with", .{ c[0], c[1], c[2] });
        return error.UnsupportedExpertSoftcap;
    };
    return .{ .hidden = t.hidden, .width = t.expert_inter, .experts = t.experts, .topk = t.topk };
}

/// Layer `i`'s expert format from its tensors' precision, refused by name, with `why` set, unless NVFP4 or MXFP8.
pub fn layerFormat(p: plan.Precision, i: u32, why: *config.Why) error{UnsupportedExpertFormat}!Format {
    return switch (p) {
        .nvfp4 => .nvfp4,
        .mxfp8 => .mxfp8,
        .exl3, .tfq3, .tfq5, .tfq6 => {
            why.set("layer {d}'s experts are {t}: the HIP expert kernels read NVFP4 and MXFP8 only", .{ i, p });
            return error.UnsupportedExpertFormat;
        },
    };
}

/// A dot order the image holds: HIP-DOT-Q4 (served) or a contract control's planted order (experts.hip Plant).
pub const Order = enum { served, serial, w32, quarters, seq_join, right_join, unfused };

/// The planted orders, each a control kernel a projection: tf_ink2_ctl_<order>_<projection>.
const planted = std.enums.values(Order)[1..];
/// The projections in a control set's order.
const projections = [_][:0]const u8{ "nvfp4_gu", "mxfp8_gu", "nvfp4_down", "mxfp8_down" };

/// The inkling2_experts image's launches (hip.kernels.Group.inkling2_experts).
pub const Kernels = struct {
    mod: hip.Module,
    act_factors: hip.Function,
    nvfp4_gu: hip.Function,
    mxfp8_gu: hip.Function,
    nvfp4_down: hip.Function,
    mxfp8_down: hip.Function,
    combine: hip.Function,
    /// Each projection's planted-order kernels, for the contract's controls only.
    controls: [projections.len][planted.len]hip.Function = undefined,

    pub fn load(r: *const hip.Runtime, image: []align(8) const u8) !Kernels {
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try hip.Module.load(r, image);
        errdefer mod.unload();
        var k: Kernels = .{
            .mod = mod,
            .act_factors = try mod.function("tf_ink2_act_factors"),
            .nvfp4_gu = try mod.function("tf_ink2_nvfp4_gu"),
            .mxfp8_gu = try mod.function("tf_ink2_mxfp8_gu"),
            .nvfp4_down = try mod.function("tf_ink2_nvfp4_down"),
            .mxfp8_down = try mod.function("tf_ink2_mxfp8_down"),
            .combine = try mod.function("tf_ink2_combine"),
        };
        inline for (&k.controls, projections) |*set, p| inline for (set, planted) |*f, o| {
            f.* = try mod.function("tf_ink2_ctl_" ++ @tagName(o) ++ "_" ++ p);
        };
        return k;
    }

    /// A projection's kernel under `which`: the served one, or a control's.
    fn pick(k: *const Kernels, format: Format, gate_up: bool, which: Order) hip.Function {
        const p: usize = @as(usize, if (gate_up) 0 else 2) + @intFromBool(format == .mxfp8);
        if (which != .served) return k.controls[p][@backingInt(which) - 1];
        return switch (p) {
            0 => k.nvfp4_gu,
            1 => k.mxfp8_gu,
            2 => k.nvfp4_down,
            else => k.mxfp8_down,
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: hip.Function, s: hip.Stream, grid: hip.launch.Dim3, threads: u32, a: *hip.launch.Args) !void {
    try hip.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// The activation's fp32 factors at `count` bf16 inputs; `native` uses the device's tanhf and expf (a control only).
pub fn actFactors(k: *const Kernels, s: hip.Stream, in: u64, gate: u64, up: u64, count: u32, native: bool) !void {
    if (count == 0) return error.Inkling2ExpertsShape;
    var a: hip.launch.Args = .{};
    for ([_]u64{ in, gate, up }) |v| try a.add(v);
    try a.add(int(count));
    try a.add(int(@intFromBool(native)));
    try go(k.act_factors, s, .{ .x = std.math.divCeil(u32, count, factor_threads) catch unreachable }, factor_threads, &a);
}

/// What a call must hold before any launch: the bounds above, whole scale groups, one grid, codes and `x` aligned.
fn check(w: ?Weights, c: Call, routes: u64, x: ?u64) !void {
    if (c.k > max_k or c.n > max_k) return error.UnsupportedExpertWidth;
    if (c.topk > max_topk) return error.UnsupportedExpertTopk;
    if (c.experts > max_experts) return error.UnsupportedExpertCount;
    if (c.rows == 0 or c.n == 0 or c.topk == 0 or routes > max_rows) return error.Inkling2ExpertsShape;
    const m = w orelse return;
    const per: u32 = if (m.format == .nvfp4) 16 else 32;
    if (c.k == 0 or c.k % per != 0) return error.Inkling2ExpertsShape;
    if (m.format == .nvfp4 and (m.amax == 0 or m.den == 0)) return error.Inkling2ExpertsShape;
    if (m.codes % @as(u64, if (m.format == .nvfp4) 8 else 16) != 0) return error.Inkling2ExpertsAlign;
    if ((x orelse 0) % 16 != 0) return error.Inkling2ExpertsAlign;
}

fn weightArgs(a: *hip.launch.Args, w: Weights, x: u64) !void {
    for ([_]u64{ x, w.codes, w.scales }) |v| try a.add(v);
    if (w.format == .nvfp4) for ([_]u64{ w.amax, w.den }) |v| try a.add(v);
}

fn blocks(n: u32) u32 {
    return std.math.divCeil(u32, n, block_outputs) catch unreachable;
}

/// Gate/up: y [rows * topk][n] = act(g, u), g and u the w13 rows 2j and 2j + 1 against x [rows][k], each a HIP-DOT-Q4.
pub fn gateUp(k: *const Kernels, s: hip.Stream, w: Weights, x: u64, ids: u64, y: u64, c: Call) !void {
    return gateUpAs(k, s, .served, w, x, ids, y, c);
}

/// `gateUp` through a contract control's kernel (or the served one).
pub fn gateUpAs(k: *const Kernels, s: hip.Stream, which: Order, w: Weights, x: u64, ids: u64, y: u64, c: Call) !void {
    const routes = @as(u64, c.rows) * c.topk;
    try check(w, c, routes, x);
    var a: hip.launch.Args = .{};
    try weightArgs(&a, w, x);
    try a.add(ids);
    try a.add(y);
    try addAll(&a, .{ int(c.k), int(c.n), int(c.topk), int(c.experts) });
    try go(k.pick(w.format, true, which), s, .{ .x = blocks(c.n), .y = @intCast(routes) }, block_threads, &a);
}

/// Down: x [rows * topk][k] bf16 (each route's activations, k = width), w2 [experts][n][k]; y [rows * topk][n].
pub fn down(k: *const Kernels, s: hip.Stream, w: Weights, x: u64, ids: u64, y: u64, c: Call) !void {
    return downAs(k, s, .served, w, x, ids, y, c);
}

/// `down` through a contract control's kernel (or the served one).
pub fn downAs(k: *const Kernels, s: hip.Stream, which: Order, w: Weights, x: u64, ids: u64, y: u64, c: Call) !void {
    const routes = @as(u64, c.rows) * c.topk;
    try check(w, c, routes, x);
    var a: hip.launch.Args = .{};
    try weightArgs(&a, w, x);
    try a.add(ids);
    try a.add(y);
    try addAll(&a, .{ int(c.k), int(c.n), int(c.experts) });
    try go(k.pick(w.format, false, which), s, .{ .x = blocks(c.n), .y = @intCast(routes) }, block_threads, &a);
}

/// Combine: y [rows][n] = bf16(sum of fp32 weight * down row), from fp32 zero in ascending expert id.
pub fn combine(k: *const Kernels, s: hip.Stream, down_rows: u64, ids: u64, weights: u64, y: u64, c: Call) !void {
    try check(null, c, c.rows, null);
    var a: hip.launch.Args = .{};
    for ([_]u64{ down_rows, ids, weights, y }) |v| try a.add(v);
    try addAll(&a, .{ int(c.n), int(c.topk), int(c.experts) });
    try go(k.combine, s, .{ .x = blocks(c.n), .y = c.rows }, block_outputs, &a);
}

fn addAll(a: *hip.launch.Args, values: anytype) !void {
    inline for (values) |v| try a.add(v);
}

test {
    _ = @import("hip_experts_test.zig");
}
