//! Numerical contract cases for all 12 Qwen4 Metal 4 MR/M1 TFQ MoE expert kernels.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const rig = @import("rig.zig");
const ref = @import("metal_qwen4_nax_mr_ref.zig");
const checks = @import("metal_qwen4_nax_mr_checks.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const num_experts: usize = 9;
const shared_id: usize = 9;
const num_ids: usize = 10;
const top_k: usize = 8;
const hidden_dim: usize = 2048;
const inter_dim: usize = 512;

const mr_gu_shapes = [_]spec.Shape{ .{ .rows = 5, .n = inter_dim, .k = hidden_dim }, .{ .rows = 1, .n = inter_dim, .k = hidden_dim }, .{ .rows = 2, .n = inter_dim, .k = hidden_dim }, .{ .rows = 8, .n = inter_dim, .k = hidden_dim }, .{ .rows = 13, .n = inter_dim, .k = hidden_dim }, .{ .rows = 16, .n = inter_dim, .k = hidden_dim } };
const mr_dn_shapes = [_]spec.Shape{ .{ .rows = 5, .n = hidden_dim, .k = inter_dim }, .{ .rows = 1, .n = hidden_dim, .k = inter_dim }, .{ .rows = 2, .n = hidden_dim, .k = inter_dim }, .{ .rows = 8, .n = hidden_dim, .k = inter_dim }, .{ .rows = 13, .n = hidden_dim, .k = inter_dim }, .{ .rows = 16, .n = hidden_dim, .k = inter_dim } };
const wb_shapes = [_]spec.Shape{ .{ .rows = 5, .n = hidden_dim, .k = inter_dim }, .{ .rows = 1, .n = hidden_dim, .k = inter_dim }, .{ .rows = 2, .n = hidden_dim, .k = inter_dim }, .{ .rows = 8, .n = hidden_dim, .k = inter_dim } };
const m1_gu_shapes = [_]spec.Shape{.{ .rows = 1, .n = inter_dim, .k = hidden_dim }};
const m1_dn_shapes = [_]spec.Shape{.{ .rows = 1, .n = hidden_dim, .k = inter_dim }};

fn depthOf(s: spec.Shape) usize {
    return s.k;
}

fn needsW(v: ref.ExpertVariant) bool {
    return switch (v) {
        .gu_rb1, .gu_rb2, .gu_rb4, .gu_shared, .dn_k4, .dn_shared, .m1_gu, .m1_dn => true,
        else => false,
    };
}

fn isGu(v: ref.ExpertVariant) bool {
    return switch (v) {
        .gu_rb1, .gu_rb2, .gu_rb4, .gu_shared, .gu_red_i8, .m1_gu, .m1_red_h16 => true,
        else => false,
    };
}

pub const ExpertCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    variant: ref.ExpertVariant,
    control: ref.ExpertControl,
    shape: spec.Shape = mr_gu_shapes[0],
    w_host: std.ArrayList(u32) = .empty,
    scales_host: std.ArrayList(f16) = .empty,
    susv_host: std.ArrayList(f16) = .empty,
    descs_g: [num_ids]ref.Desc = undefined,
    descs_u: [num_ids]ref.Desc = undefined,
    descs_d: [num_ids]ref.Desc = undefined,
    x_host: std.ArrayList(u16) = .empty,
    picks_host: std.ArrayList(i32) = .empty,
    tiles_host: std.ArrayList(ref.Tile) = .empty,
    slots_host: std.ArrayList(u32) = .empty,
    dot_host: std.ArrayList(f32) = .empty,
    xsc_host: std.ArrayList(f32) = .empty,
    act_i8_host: std.ArrayList(i8) = .empty,
    act_h16_host: std.ArrayList(f16) = .empty,
    act_sxs_host: std.ArrayList(f32) = .empty,
    w_route_host: std.ArrayList(u16) = .empty,
    sh_gate_host: std.ArrayList(u16) = .empty,
    h_init_host: std.ArrayList(u16) = .empty,
    inj_host: std.ArrayList(u16) = .empty,
    nw_host: std.ArrayList(f32) = .empty,
    w_ref: rig.Ref = undefined,
    scales_ref: rig.Ref = undefined,
    susv_ref: rig.Ref = undefined,
    dg_ref: rig.Ref = undefined,
    du_ref: rig.Ref = undefined,
    dd_ref: rig.Ref = undefined,
    x_ref: rig.Ref = undefined,
    picks_ref: rig.Ref = undefined,
    tiles_ref: rig.Ref = undefined,
    slots_ref: rig.Ref = undefined,
    dot_ref: rig.Ref = undefined,
    xsc_ref: rig.Ref = undefined,
    act_q_ref: rig.Ref = undefined,
    act_sxs_ref: rig.Ref = undefined,
    y_out_ref: rig.Ref = undefined,
    y_sh_ref: rig.Ref = undefined,
    wr_ref: rig.Ref = undefined,
    shg_ref: rig.Ref = undefined,
    h_ref: rig.Ref = undefined,
    inj_ref: rig.Ref = undefined,
    nw_ref: rig.Ref = undefined,
    out_norm_ref: rig.Ref = undefined,
    hc_ss_ref: rig.Ref = undefined,
    hc_next_ref: rig.Ref = undefined,

    pub fn deinit(c: *ExpertCase) void {
        c.nw_host.deinit(c.a);
        c.inj_host.deinit(c.a);
        c.h_init_host.deinit(c.a);
        c.sh_gate_host.deinit(c.a);
        c.w_route_host.deinit(c.a);
        c.act_sxs_host.deinit(c.a);
        c.act_h16_host.deinit(c.a);
        c.act_i8_host.deinit(c.a);
        c.xsc_host.deinit(c.a);
        c.dot_host.deinit(c.a);
        c.slots_host.deinit(c.a);
        c.tiles_host.deinit(c.a);
        c.picks_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.susv_host.deinit(c.a);
        c.scales_host.deinit(c.a);
        c.w_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    fn buildTables(c: *ExpertCase, rng: std.Random, fill: g.Fill) !void {
        c.w_host.clearRetainingCapacity();
        c.scales_host.clearRetainingCapacity();
        c.susv_host.clearRetainingCapacity();
        const want_w = needsW(c.variant);
        const vec_val: ?f32 = if (fill == .stress) 1.0 else if (fill == .nonfinite) 0.75 else null;
        var w_off: u64 = 0;
        var sc_off: u32 = 0;
        var vec_off: u32 = 0;
        for (0..num_ids) |e| {
            const r2: u32 = @intCast(3 + e);
            const blk_words: usize = 64 * 4 * r2;
            const has_vec = (e & 1) == 0;
            const su_off: u32 = if (has_vec) vec_off else ref.no_vec;
            if (has_vec) {
                try c.susv_host.resize(c.a, vec_off + hidden_dim);
                for (c.susv_host.items[vec_off..][0..hidden_dim]) |*v| v.* = @floatCast(vec_val orelse (0.5 + rng.float(f32) * 0.5));
                vec_off += hidden_dim;
            }
            const sv_off: u32 = if (has_vec) vec_off else ref.no_vec;
            if (has_vec) {
                try c.susv_host.resize(c.a, vec_off + hidden_dim);
                for (c.susv_host.items[vec_off..][0..hidden_dim]) |*v| v.* = @floatCast(vec_val orelse (0.5 + rng.float(f32) * 0.5));
                vec_off += hidden_dim;
            }
            const flags: u32 = if (has_vec) (ref.flag_has_su | ref.flag_has_sv) else 0;
            if (want_w) {
                const start = c.w_host.items.len;
                try c.w_host.resize(c.a, start + 64 * blk_words);
                for (c.w_host.items[start..]) |*w| w.* = rng.int(u32);
                if (c.variant == .m1_dn and fill == .stress) for (0..16) |rb| {
                    const src = c.w_host.items[start + rb * 4 * blk_words ..][0..blk_words];
                    for (1..4) |bc| @memcpy(c.w_host.items[start + (rb * 4 + bc) * blk_words ..][0..blk_words], src);
                };
            }
            const sc_start = c.scales_host.items.len;
            try c.scales_host.resize(c.a, sc_start + 64);
            for (c.scales_host.items[sc_start..]) |*s| s.* = if (fill == .stress) ref.exactStressScale(r2).sc else @floatCast(if (fill == .nonfinite) 1.0 else (0.25 + rng.float(f32) * 0.5));
            c.descs_g[e] = .{ .word_off = w_off, .sc_off = sc_off, .su_off = su_off, .sv_off = sv_off, .rate_x2 = r2, .flags = flags };
            c.descs_d[e] = c.descs_g[e];
            w_off += 64 * blk_words;
            sc_off += 64;
        }
        for (0..num_ids) |e| c.descs_u[e] = c.descs_g[num_ids - 1 - e];
    }

    fn buildRouting(c: *ExpertCase, rows: usize) !void {
        const routed = rows * top_k;
        c.picks_host.clearRetainingCapacity();
        c.tiles_host.clearRetainingCapacity();
        c.slots_host.clearRetainingCapacity();
        try c.picks_host.resize(c.a, routed);
        try c.slots_host.resize(c.a, routed);
        var cnt: [num_experts]u32 = @splat(0);
        for (0..rows) |r| for (0..top_k) |slot| {
            const e: usize = (r + slot) % num_experts;
            c.picks_host.items[r * top_k + slot] = @intCast(e);
            cnt[e] += 1;
        };
        var off: u32 = 0;
        for (0..num_experts) |e| {
            if (cnt[e] == 0) continue;
            try c.tiles_host.append(c.a, .{ .expert = @intCast(e), .off = off, .nb = cnt[e], .pad0 = 0 });
            var pos = off;
            for (0..routed) |u| if (c.picks_host.items[u] == @as(i32, @intCast(e))) {
                c.slots_host.items[pos] = @intCast(u);
                pos += 1;
            };
            off += cnt[e];
        }
        try c.tiles_host.append(c.a, .{ .expert = shared_id, .off = @intCast(routed), .nb = @intCast(rows), .pad0 = 0 });
    }

    pub fn prepare(c: *ExpertCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 16) return false;
        if (c.variant == .dn_wb and s.rows > 8) return false;
        if (isGu(c.variant) and (s.n != inter_dim or s.k != hidden_dim)) return false;
        if (!isGu(c.variant) and (s.n != hidden_dim or s.k != inter_dim)) return false;
        if ((c.variant == .m1_gu or c.variant == .m1_red_h16 or c.variant == .m1_dn) and fill != .nonfinite and s.rows != 1) return false;
        c.rig.reset();
        c.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = s.rows;
        const routed = rows * top_k;
        const units = routed + rows;
        try c.buildTables(rng, fill);
        try c.buildRouting(rows);
        if (needsW(c.variant)) c.w_ref = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        c.scales_ref = try c.rig.input(std.mem.sliceAsBytes(c.scales_host.items));
        c.susv_ref = try c.rig.input(std.mem.sliceAsBytes(c.susv_host.items));
        c.dg_ref = try c.rig.input(std.mem.asBytes(&c.descs_g));
        c.du_ref = try c.rig.input(std.mem.asBytes(&c.descs_u));
        c.dd_ref = try c.rig.input(std.mem.asBytes(&c.descs_d));
        c.picks_ref = try c.rig.input(std.mem.sliceAsBytes(c.picks_host.items));
        c.tiles_ref = try c.rig.input(std.mem.sliceAsBytes(c.tiles_host.items));
        c.slots_ref = try c.rig.input(std.mem.sliceAsBytes(c.slots_host.items));
        switch (c.variant) {
            .gu_rb1, .gu_rb2, .gu_rb4, .gu_shared, .m1_gu => {
                c.x_host.clearRetainingCapacity();
                try c.x_host.resize(c.a, rows * hidden_dim);
                for (c.x_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
                if (fill == .nonfinite) {
                    if (rows > 0) c.x_host.items[0] = spec.toBf16(std.math.nan(f32));
                    if (rows > 1) c.x_host.items[hidden_dim] = spec.toBf16(std.math.inf(f32));
                    if (rows > 2) c.x_host.items[2 * hidden_dim] = spec.toBf16(-std.math.inf(f32));
                    if (rows > 3) {
                        c.x_host.items[3 * hidden_dim] = spec.toBf16(std.math.inf(f32));
                        c.x_host.items[3 * hidden_dim + 1] = spec.toBf16(-std.math.inf(f32));
                    }
                }
                c.x_ref = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
                c.dot_ref = try c.rig.output(2 * units * 16 * inter_dim * 4);
                c.xsc_ref = try c.rig.output(2 * units * 16 * 4);
            },
            .gu_red_i8, .m1_red_h16 => {
                c.dot_host.clearRetainingCapacity();
                c.xsc_host.clearRetainingCapacity();
                try c.dot_host.resize(c.a, 2 * units * 16 * inter_dim);
                try c.xsc_host.resize(c.a, 2 * units * 16);
                if (fill == .stress) {
                    @memset(c.dot_host.items, 0);
                    for (0..units) |u| {
                        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
                        for (0..2) |sg| {
                            const inv = ref.exactStressScale(if (sg == 0) c.descs_g[exp].rate_x2 else c.descs_u[exp].rate_x2).inv;
                            for (0..16) |k| c.xsc_host.items[(2 * u + sg) * 16 + k] = inv;
                            for (0..4) |rb| {
                                c.dot_host.items[((2 * u + sg) * 16 + 0) * inter_dim + rb * 128] = 32768.0;
                                for (1..4) |k| c.dot_host.items[((2 * u + sg) * 16 + k) * inter_dim + rb * 128] = 1.0;
                                c.dot_host.items[((2 * u + sg) * 16 + 15) * inter_dim + rb * 128] = -32768.0;
                            }
                        }
                    }
                } else {
                    for (c.dot_host.items) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 20.0;
                    for (c.xsc_host.items) |*v| v.* = if (fill == .nonfinite) 0.05 else (0.01 + rng.float(f32) * 0.04);
                    if (fill == .nonfinite) {
                        c.dot_host.items[0] = std.math.nan(f32);
                        if (rows > 1) {
                            c.dot_host.items[(2 * top_k) * 16 * inter_dim] = std.math.inf(f32);
                            c.dot_host.items[(2 * top_k + 1) * 16 * inter_dim] = std.math.inf(f32);
                        }
                        if (rows > 2) c.dot_host.items[(2 * 2 * top_k) * 16 * inter_dim] = -std.math.inf(f32);
                        if (rows > 3) {
                            c.dot_host.items[(2 * 3 * top_k) * 16 * inter_dim] = std.math.inf(f32);
                            c.dot_host.items[(2 * 3 * top_k) * 16 * inter_dim + 1] = -std.math.inf(f32);
                        }
                    }
                }
                c.dot_ref = try c.rig.input(std.mem.sliceAsBytes(c.dot_host.items));
                c.xsc_ref = try c.rig.input(std.mem.sliceAsBytes(c.xsc_host.items));
                // Output order keeps ACT_SXS first so Gate 4 reads float scales directly from outputBytes().
                c.act_sxs_ref = try c.rig.output(units * 4 * 4);
                c.act_q_ref = try c.rig.output(units * inter_dim * (if (c.variant == .gu_red_i8) @as(usize, 1) else 2));
            },
            .dn_k4, .dn_shared => {
                c.act_i8_host.clearRetainingCapacity();
                try c.act_i8_host.resize(c.a, units * inter_dim);
                for (c.act_i8_host.items) |*v| v.* = @intCast(@as(i32, rng.intRangeAtMost(i32, -127, 127)));
                c.act_q_ref = try c.rig.input(std.mem.sliceAsBytes(c.act_i8_host.items));
                c.dot_ref = try c.rig.output((if (c.variant == .dn_shared) rows else units) * 4 * hidden_dim * 4);
            },
            .dn_red_k4, .dn_wb => {
                c.dot_host.clearRetainingCapacity();
                c.act_sxs_host.clearRetainingCapacity();
                try c.dot_host.resize(c.a, units * 4 * hidden_dim);
                try c.act_sxs_host.resize(c.a, units * 4);
                if (fill == .stress) {
                    @memset(c.dot_host.items, 0);
                    for (0..units) |u| {
                        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
                        const inv = ref.exactStressScale(c.descs_d[exp].rate_x2).inv;
                        for (0..4) |k| c.act_sxs_host.items[u * 4 + k] = inv;
                        for (0..hidden_dim / 128) |rb| {
                            c.dot_host.items[(u * 4 + 0) * hidden_dim + rb * 128] = 32768.0;
                            c.dot_host.items[(u * 4 + 1) * hidden_dim + rb * 128] = 1.0;
                            c.dot_host.items[(u * 4 + 2) * hidden_dim + rb * 128] = 2.0;
                            c.dot_host.items[(u * 4 + 3) * hidden_dim + rb * 128] = -32768.0;
                        }
                    }
                } else {
                    for (c.dot_host.items) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 16.0;
                    for (c.act_sxs_host.items) |*v| v.* = if (fill == .nonfinite) 0.1 else (0.02 + rng.float(f32) * 0.08);
                    if (fill == .nonfinite) {
                        c.dot_host.items[0] = std.math.nan(f32);
                        if (rows > 1) c.dot_host.items[(top_k * 4) * hidden_dim] = std.math.inf(f32);
                        if (rows > 2) c.dot_host.items[(2 * top_k * 4) * hidden_dim] = -std.math.inf(f32);
                        if (rows > 3) {
                            c.dot_host.items[(3 * top_k * 4) * hidden_dim] = std.math.inf(f32);
                            c.dot_host.items[(3 * top_k * 4) * hidden_dim + 1] = -std.math.inf(f32);
                        }
                    }
                }
                c.dot_ref = try c.rig.input(std.mem.sliceAsBytes(c.dot_host.items));
                c.act_sxs_ref = try c.rig.input(std.mem.sliceAsBytes(c.act_sxs_host.items));
                if (c.variant == .dn_red_k4) {
                    c.y_out_ref = try c.rig.output(routed * hidden_dim * 2);
                    c.y_sh_ref = try c.rig.output(rows * hidden_dim * 2);
                } else {
                    c.w_route_host.clearRetainingCapacity();
                    c.sh_gate_host.clearRetainingCapacity();
                    c.h_init_host.clearRetainingCapacity();
                    c.inj_host.clearRetainingCapacity();
                    c.nw_host.clearRetainingCapacity();
                    try c.w_route_host.resize(c.a, routed);
                    try c.sh_gate_host.resize(c.a, rows);
                    try c.h_init_host.resize(c.a, rows * 4 * hidden_dim);
                    try c.inj_host.resize(c.a, rows * 4);
                    try c.nw_host.resize(c.a, 4 * hidden_dim);
                    for (c.w_route_host.items) |*v| v.* = spec.toBf16(if (fill != .random) 0.125 else (0.05 + rng.float(f32) * 0.2));
                    for (c.sh_gate_host.items) |*v| v.* = spec.toBf16(if (fill != .random) 0.0 else (rng.float(f32) * 2.0 - 1.0));
                    for (c.h_init_host.items) |*v| v.* = spec.toBf16(if (fill == .stress) -0.375 else if (fill == .nonfinite) 0.25 else (rng.float(f32) * 2.0 - 1.0) * 0.25);
                    for (c.inj_host.items) |*v| v.* = spec.toBf16(if (fill != .random) 1.0 else (0.5 + rng.float(f32) * 0.5));
                    for (c.nw_host.items) |*v| v.* = if (fill != .random) 1.0 else (0.5 + rng.float(f32) * 0.5);
                    c.wr_ref = try c.rig.input(std.mem.sliceAsBytes(c.w_route_host.items));
                    c.shg_ref = try c.rig.input(std.mem.sliceAsBytes(c.sh_gate_host.items));
                    c.inj_ref = try c.rig.input(std.mem.sliceAsBytes(c.inj_host.items));
                    c.nw_ref = try c.rig.input(std.mem.sliceAsBytes(c.nw_host.items));
                    // Output order keeps H first so Gate 4 reads H directly from outputBytes().
                    c.h_ref = try c.rig.output(rows * 4 * hidden_dim * 2);
                    c.out_norm_ref = try c.rig.output(rows * 4 * hidden_dim * 2);
                    c.hc_ss_ref = try c.rig.output(rows * 4 * 4);
                    c.hc_next_ref = try c.rig.output(32 * 4);
                }
            },
            .m1_dn => {
                c.act_h16_host.clearRetainingCapacity();
                c.act_sxs_host.clearRetainingCapacity();
                try c.act_h16_host.resize(c.a, units * inter_dim);
                try c.act_sxs_host.resize(c.a, units * 4);
                if (fill == .stress) {
                    @memset(c.act_h16_host.items, 0);
                    for (0..units) |u| {
                        const exp: usize = if (u < routed) @intCast(c.picks_host.items[u]) else shared_id;
                        const inv = ref.exactStressScale(c.descs_d[exp].rate_x2).inv;
                        for (0..4) |bc| c.act_h16_host.items[u * inter_dim + bc * 128] = 1.0;
                        c.act_sxs_host.items[u * 4 + 0] = 256.0 * inv;
                        c.act_sxs_host.items[u * 4 + 1] = 0.0625 * inv;
                        c.act_sxs_host.items[u * 4 + 2] = 0.0625 * inv;
                        c.act_sxs_host.items[u * 4 + 3] = -256.0 * inv;
                    }
                } else {
                    for (c.act_h16_host.items) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, -127, 127));
                    for (c.act_sxs_host.items) |*v| v.* = if (fill == .nonfinite) 0.1 else (0.02 + rng.float(f32) * 0.08);
                    if (fill == .nonfinite) {
                        c.act_sxs_host.items[0] = std.math.nan(f32);
                        if (rows > 1) c.act_sxs_host.items[top_k * 4] = std.math.inf(f32);
                        if (rows > 2) c.act_sxs_host.items[2 * top_k * 4] = -std.math.inf(f32);
                        if (rows > 3) {
                            c.act_sxs_host.items[3 * top_k * 4] = std.math.inf(f32);
                            c.act_sxs_host.items[3 * top_k * 4 + 1] = -std.math.inf(f32);
                        }
                    }
                }
                c.act_q_ref = try c.rig.input(std.mem.sliceAsBytes(c.act_h16_host.items));
                c.act_sxs_ref = try c.rig.input(std.mem.sliceAsBytes(c.act_sxs_host.items));
                c.y_out_ref = try c.rig.output(routed * hidden_dim * 2);
                c.y_sh_ref = try c.rig.output(rows * hidden_dim * 2);
            },
        }
        return true;
    }

    pub fn run(c: *ExpertCase) !void {
        const rows = c.shape.rows;
        const units = rows * (top_k + 1);
        const blk: ref.Blocks = .{ .rows = @intCast(rows), .top = top_k, .experts = num_experts, .shared = shared_id, .hidden = hidden_dim, .inter = inter_dim, .stage = 0, .tiles = @intCast(c.tiles_host.items.len) };
        if (c.variant == .dn_wb) {
            @memcpy(c.rig.bytes(c.h_ref, rows * 4 * hidden_dim * 2), std.mem.sliceAsBytes(c.h_init_host.items));
            @memset(c.rig.bytes(c.hc_ss_ref, rows * 4 * 4), 0);
            @memset(c.rig.bytes(c.hc_next_ref, 32 * 4), 0x55);
        }
        const pass = c.rig.begin();
        const e = pass.e;
        e.setPipeline(c.pipe);
        switch (c.variant) {
            .gu_rb1, .gu_rb2, .gu_rb4 => {
                for ([_]rig.Ref{ c.w_ref, c.scales_ref, c.susv_ref, c.dg_ref, c.du_ref, c.x_ref, c.tiles_ref, c.slots_ref, c.dot_ref, c.xsc_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 10);
                const gy: usize = if (c.variant == .gu_rb1) 4 else if (c.variant == .gu_rb2) 2 else 1;
                e.dispatchGroups(.{ .width = 16, .height = gy, .depth = c.tiles_host.items.len * 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            },
            .gu_shared => {
                for ([_]rig.Ref{ c.w_ref, c.scales_ref, c.susv_ref, c.dg_ref, c.du_ref, c.x_ref, c.dot_ref, c.xsc_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 8);
                e.dispatchGroups(.{ .width = 16, .height = 4, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            },
            .gu_red_i8, .m1_red_h16 => {
                for ([_]rig.Ref{ c.scales_ref, c.susv_ref, c.dg_ref, c.du_ref, c.dd_ref, c.picks_ref, c.dot_ref, c.xsc_ref, c.act_q_ref, c.act_sxs_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 10);
                e.dispatchGroups(.{ .width = 4, .height = units, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            },
            .dn_k4 => {
                for ([_]rig.Ref{ c.w_ref, c.dd_ref, c.act_q_ref, c.tiles_ref, c.slots_ref, c.dot_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 6);
                e.dispatchGroups(.{ .width = 4, .height = 16, .depth = c.tiles_host.items.len }, .{ .width = 256, .height = 1, .depth = 1 });
            },
            .dn_shared => {
                for ([_]rig.Ref{ c.w_ref, c.dd_ref, c.act_q_ref, c.dot_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 4);
                e.dispatchGroups(.{ .width = 4, .height = 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            },
            .dn_red_k4 => {
                for ([_]rig.Ref{ c.scales_ref, c.susv_ref, c.dd_ref, c.picks_ref, c.dot_ref, c.act_sxs_ref, c.y_out_ref, c.y_sh_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 8);
                e.dispatchGroups(.{ .width = 16, .height = units, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            },
            .dn_wb => {
                const wb: ref.MoeWbArgs = .{ .rows = @intCast(rows), .top = top_k, .experts = num_experts, .shared = shared_id, .hidden = hidden_dim, .inter = inter_dim, .stage = 0, .round_mid = 0 };
                for ([_]rig.Ref{ c.scales_ref, c.susv_ref, c.dd_ref, c.picks_ref, c.dot_ref, c.act_sxs_ref, c.wr_ref, c.shg_ref, c.h_ref, c.inj_ref, c.nw_ref, c.out_norm_ref, c.hc_ss_ref, c.hc_next_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&wb), 14);
                e.dispatchGroups(.{ .width = 16, .height = rows, .depth = 1 }, .{ .width = 288, .height = 1, .depth = 1 });
            },
            .m1_gu => {
                for ([_]rig.Ref{ c.w_ref, c.scales_ref, c.susv_ref, c.dg_ref, c.du_ref, c.x_ref, c.picks_ref, c.dot_ref, c.xsc_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 9);
                e.dispatchGroups(.{ .width = 16, .height = 2, .depth = units * 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            },
            .m1_dn => {
                for ([_]rig.Ref{ c.w_ref, c.scales_ref, c.susv_ref, c.dd_ref, c.act_q_ref, c.act_sxs_ref, c.picks_ref, c.y_out_ref, c.y_sh_ref }, 0..) |r, idx| e.setBuffer(r.buf, r.off, @intCast(idx));
                e.setBytes(std.mem.asBytes(&blk), 9);
                e.dispatchGroups(.{ .width = 16, .height = units, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
            },
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *ExpertCase) usize {
        return switch (c.variant) {
            .dn_wb => c.shape.rows * 4 * hidden_dim,
            .gu_red_i8, .m1_red_h16 => c.shape.rows * (top_k + 1) * 4,
            else => c.shape.rows * (top_k + 1) * hidden_dim,
        };
    }

    pub fn reference(c: *ExpertCase, want: []f64, mag: []f64) !void {
        const rows = c.shape.rows;
        const routed = rows * top_k;
        const units = routed + rows;
        switch (c.variant) {
            .gu_red_i8, .m1_red_h16 => ref.evalGuReduceScaleHost(units, inter_dim, c.picks_host.items, routed, shared_id, &c.descs_g, &c.descs_u, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.xsc_host.items, null, .sequential, want, mag),
            .dn_red_k4 => ref.evalDownReduceHost(units, hidden_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.act_sxs_host.items, null, .sequential, want, mag),
            .dn_wb => {
                const dn = try c.a.alloc(f64, units * hidden_dim);
                defer c.a.free(dn);
                ref.evalDownReduceHost(units, hidden_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.act_sxs_host.items, null, .sequential, dn, null);
                checks.evalWbH(c, rows, routed, dn, want, mag);
            },
            .m1_dn => ref.evalM1DownHost(units, hidden_dim, inter_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.w_host.items, c.scales_host.items, c.susv_host.items, c.act_h16_host.items, c.act_sxs_host.items, null, .sequential, want, mag),
            else => {
                @memset(want, 0);
                @memset(mag, 0);
            },
        }
    }

    pub fn simulate(c: *ExpertCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const rows = c.shape.rows;
        const routed = rows * top_k;
        const units = routed + rows;
        switch (c.variant) {
            .gu_red_i8, .m1_red_h16 => ref.evalGuReduceScaleHost(units, inter_dim, c.picks_host.items, routed, shared_id, &c.descs_g, &c.descs_u, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.xsc_host.items, acc, order, out, null),
            .dn_red_k4 => ref.evalDownReduceHost(units, hidden_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.act_sxs_host.items, acc, order, out, null),
            .dn_wb => {
                const dn = try c.a.alloc(f64, units * hidden_dim);
                defer c.a.free(dn);
                ref.evalDownReduceHost(units, hidden_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.scales_host.items, c.susv_host.items, c.dot_host.items, c.act_sxs_host.items, acc, order, dn, null);
                checks.evalWbH(c, rows, routed, dn, out, null);
            },
            .m1_dn => ref.evalM1DownHost(units, hidden_dim, inter_dim, c.picks_host.items, routed, shared_id, &c.descs_d, c.w_host.items, c.scales_host.items, c.susv_host.items, c.act_h16_host.items, c.act_sxs_host.items, acc, order, out, null),
            else => @memset(out, 0),
        }
    }

    pub fn check(c: *ExpertCase, at: g.Gate) !?[]const u8 {
        const rows = c.shape.rows;
        const routed = rows * top_k;
        const units = routed + rows;
        return switch (c.variant) {
            .gu_rb1, .gu_rb2, .gu_rb4, .gu_shared, .m1_gu => checks.checkGuDot(c, routed, units, at == .nonfinite),
            .gu_red_i8, .m1_red_h16 => checks.checkGuReduce(c, routed, units, at == .nonfinite),
            .dn_k4, .dn_shared => checks.checkDownDot(c, rows, routed, units),
            .dn_red_k4 => checks.checkDownReduce(c, units, at == .nonfinite),
            .dn_wb => checks.checkDownWb(c, rows, routed, units, at == .nonfinite),
            .m1_dn => checks.checkM1Down(c, routed, units, at == .nonfinite),
        };
    }

    pub fn kernel(c: *ExpertCase, name: []const u8) g.Kernel {
        const vt = g.hooks(ExpertCase);
        const is_gu_red = c.variant == .gu_red_i8 or c.variant == .m1_red_h16;
        const f32_accum = is_gu_red or c.variant == .dn_red_k4 or c.variant == .dn_wb or c.variant == .m1_dn;
        const stated_nan: spec.Nan = switch (c.variant) {
            .dn_red_k4, .dn_wb, .m1_dn => .propagate,
            .dn_k4, .dn_shared => .{ .stated = "int8 inputs cannot encode NaN/Inf; exact int32 tile dot matches host reference" },
            else => .{ .stated = "quantization saturates finite int8/h16 outputs while XSC/ACT_SXS propagate +inf on infinite blocks" },
        };
        return .{
            .spec = .{
                .name = name,
                .accum = if (f32_accum) .f32 else .none,
                .depth = depthOf,
                .ops = if (is_gu_red) 32 else if (c.variant == .dn_wb) 10 else 6,
                .mids = if (c.variant == .dn_wb) 2 else 0,
                .out = if (is_gu_red) .f32 else if (f32_accum) .bf16 else .raw,
                .nan = stated_nan,
                .served = switch (c.variant) {
                    .gu_rb1, .gu_rb2, .gu_rb4, .gu_shared, .gu_red_i8 => &mr_gu_shapes,
                    .dn_k4, .dn_shared, .dn_red_k4 => &mr_dn_shapes,
                    .dn_wb => &wb_shapes,
                    .m1_gu, .m1_red_h16 => &m1_gu_shapes,
                    .m1_dn => &m1_dn_shapes,
                },
                .sums = if (f32_accum) .{} else .{ .f16 = 0, .bf16 = 0, .why = "exact int32 128x128 tile dot" },
            },
            .ctx = c,
            .vt = &vt,
            .control = switch (c.control) {
                .production => null,
                .bad_shapes, .bad_nan_xsc, .bad_nan_sxs, .bad_nan_h16 => .shapes,
                .bad_sums_gu, .bad_sums_m1 => .sums,
            },
        };
    }
};
