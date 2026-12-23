//! FITQ routed experts (fitq_moe.cu, fitq_mix.cu): fixed graph-safe launch sequences for uniform and mixed layers.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const kernels = @import("kernels.zig");
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
const Kernels = @import("fitq.zig").Kernels;

const Matrix = host.Matrix;
const Code = host.Code;
const Error = host.Error;

pub const tile = rules.tile;
pub const quarter_tile = rules.quarter_tile;
pub const prompt_tile = rules.prompt_tile;
pub const item_tile = rules.item_tile;
pub const prompt_rows = rules.prompt_rows;
pub const item_rows = rules.item_rows;
pub const mix_max = rules.mix_max;
pub const gx_vitems = rules.gx_vitems;
pub const promptPairs = rules.promptPairs;
pub const quarterPairs = rules.quarterPairs;
pub const items = rules.items;
pub const capTileForSmem = rules.capTileForSmem;

const table_threads = 1024;
const row_threads = 256;
pub const gx_threads = 128;
pub const gx_shared = 4 * 8 * 128 * 4;
pub const pre4_t16_shared: u32 = 21648;
pub const pre4_w3_t6_shared: u32 = 31248;
const gf_rows = 4;
pub const fed_rows = 1;
pub const gf_blocks = 12;
pub const gx_wide_threads = 256;
pub const gf8_rows = 1;
const gu8_shared = 8 * 8 * 128 * 4;
const codes = std.enums.values(Code);

pub fn gfShared(d: u32) u32 {
    return gx_shared + gf_rows * (d + 8);
}
fn gf8Shared(d: u32) u32 {
    return 8 * 8 * 128 * 4 + gf8_rows * (d + 8);
}
pub fn mixFedShared(warps: u32, d: u32) u32 {
    return warps * 8 * 128 * 4 + gf8_rows * (d + 8);
}
fn hasWide(c: Code) bool {
    return c.fq10();
}
fn hasGu8(c: Code) bool {
    return c == .t3;
}
comptime {
    std.debug.assert(fed_rows <= gf8_rows);
}

const types = @import("fitq_moe_types.zig");
pub const W = types.W;
pub const Side = types.Side;
pub const PlanArgs = types.PlanArgs;
pub const Feed = types.Feed;
pub const MixArgs = types.MixArgs;
pub const weight = types.weight;
pub const Kind = types.Kind;
pub const kindOf = types.kindOf;
pub const kindShape = types.kindShape;
pub const Mix = types.Mix;
pub const Layer = types.Layer;
pub const tileFor = types.tileFor;
pub const Owned = types.Owned;
pub const Work = types.Work;
pub const Act = types.Act;
pub const ActRot = types.ActRot;
pub const Call = types.Call;
pub const verifyCall = types.verifyCall;
pub const verifyFits = types.verifyFits;
pub const verifyFitsAt = types.verifyFitsAt;

pub const Experts = struct {
    mod: Module,
    mix_mod: Module,
    table_fn: Function,
    pre_table_uni_fn: Function,
    u1_gu_r2048_fn: Function,
    u1_dn_kt8_act_r256_fn: Function,
    u1_2phase_128_fn: Function,
    u1_2phase_occ: u32,
    u1_2phase_128_r128_fn: Function,
    u1_2phase_r128_occ: u32,
    pre_tables_t16_fn: Function,
    selfplan_t16_fn: Function,
    selfplan_t16_fast_fn: Function,
    act_r256_fast_fn: Function,
    pre4_t16_rf_fn: Function,
    pre4_t16_out_fn: Function,
    pre4_mix_t6_o4_rf_fn: Function,
    pre4_mix_t6_o4_out_fn: Function,
    gu_dir_t6_fn: Function,
    act_fn: Function,
    out_fn: Function,
    split_fn: Function,
    mix10_fns: [2]Function,
    mix10_occ: [2]u32,
    mix10_p_fn: Function,
    mix10_p_occ: u32,
    mix10f_fns: [2]Function,
    mix10f_occ: [2]u32,
    mix10df_fn: Function,
    mix10df_occ: u32,
    mix10df_pipe_fn: Function,
    mix10df_pipe_occ: u32,
    mix10df_sc_fn: Function,
    mix10df_sc_occ: u32,
    mix10v_fns: [2]Function,
    mix10v_occ: [2]u32,
    mix_plan_fn: Function,
    mix_selfplan_fn: Function,
    mix_tables_fn: Function,
    pre_tables_fn: Function,
    pre_tables_split_fn: Function,
    mix10_l3_fns: [2]Function,
    mix10_l3_occ: [2]u32,
    mix10_lean_fns: [2]Function,
    u1: @import("fitq_moe_mix.zig").U1Fns,
    gu_fns: [codes.len]Function,
    dn_fns: [codes.len]Function,
    gu_occ: [codes.len]u32,
    dn_occ: [codes.len]u32,
    guf_fns: [codes.len]Function,
    dnf_fns: [codes.len]Function,
    guf_occ: [codes.len]u32,
    dnf_occ: [codes.len]u32,
    v_fns: [codes.len][2]Function,
    v_occ: [codes.len][2]u32,
    vp_fns: [2]Function,
    vp_occ: [2]u32,
    guf8_fns: [codes.len]?Function,
    guf8_occ: [codes.len]u32,
    gu8_fns: [codes.len]?Function,

    pub fn load(d: *const Driver) !Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.fitq_moe);
        errdefer mod.unload();
        var mix_mod = try Module.load(d, kernels.fitq_mix);
        errdefer mix_mod.unload();
        var e: Experts = .{
            .mod = mod,
            .mix_mod = mix_mod,
            .table_fn = try mod.function("tf_fitq_moe_table"),
            .pre_table_uni_fn = try mod.function("tf_fitq_moe_pre_table_uni"),
            .u1_gu_r2048_fn = try mod.function("tf_fitq_moe_u1_gu_r2048"),
            .u1_dn_kt8_act_r256_fn = try mod.function("tf_fitq_moe_u1_dn_kt8_act_r256"),
            .u1_2phase_128_fn = try mod.function("tf_fitq_moe_u1_2phase_128"),
            .u1_2phase_occ = 1,
            .u1_2phase_128_r128_fn = try mod.function("tf_fitq_moe_u1_2phase_128_r128"),
            .u1_2phase_r128_occ = 1,
            .pre_tables_t16_fn = try mod.function("tf_fitq_moe_pre_tables_t16"),
            .selfplan_t16_fn = try mod.function("tf_fitq_moe_selfplan_t16"),
            .selfplan_t16_fast_fn = try mod.function("tf_fitq_moe_selfplan_t16_fast"),
            .act_r256_fast_fn = try mod.function("tf_fitq_moe_act_r256_fast"),
            .pre4_t16_rf_fn = try mod.function("tf_fitq_moe_pre4_t16_rf"),
            .pre4_t16_out_fn = try mod.function("tf_fitq_moe_pre4_t16_out"),
            .pre4_mix_t6_o4_rf_fn = try mod.function("tf_fitq_moe_pre4_mix_t6_o4_rf"),
            .pre4_mix_t6_o4_out_fn = try mod.function("tf_fitq_moe_pre4_mix_t6_o4_out"),
            .gu_dir_t6_fn = try mod.function("tf_fitq_moe_gu_dir_t6"),
            .act_fn = try mod.function("tf_fitq_moe_act"),
            .out_fn = try mod.function("tf_fitq_moe_out"),
            .split_fn = try mod.function("tf_fitq_moe_split"),
            .mix10_fns = .{ try mix_mod.function("tf_fitq_moe_gum10"), try mix_mod.function("tf_fitq_moe_dnm10") },
            .mix10_occ = undefined,
            .mix10_p_fn = try mix_mod.function("tf_fitq_moe_gum10_p"),
            .mix10_p_occ = undefined,
            .mix10f_fns = .{ try mix_mod.function("tf_fitq_moe_gumf10_f512"), try mix_mod.function("tf_fitq_moe_gum810_f512") },
            .mix10f_occ = undefined,
            .mix10df_fn = try mix_mod.function("tf_fitq_moe_dnmf10_f128"),
            .mix10df_occ = undefined,
            .mix10df_pipe_fn = try mix_mod.function("tf_fitq_moe_dnmf10_f128_p"),
            .mix10df_pipe_occ = undefined,
            .mix10df_sc_fn = try mix_mod.function("tf_fitq_moe_dnmf10_f128_sc"),
            .mix10df_sc_occ = undefined,
            .mix10v_fns = .{ try mix_mod.function("tf_fitq_moe_guvm10"), try mix_mod.function("tf_fitq_moe_dnvm10") },
            .mix10v_occ = undefined,
            .mix_plan_fn = try mix_mod.function("tf_fitq_moe_mix_plan"),
            .mix_selfplan_fn = try mix_mod.function("tf_fitq_moe_mix_selfplan"),
            .mix_tables_fn = try mix_mod.function("tf_fitq_moe_mix_tables"),
            .pre_tables_fn = try mix_mod.function("tf_fitq_moe_pre_tables"),
            .pre_tables_split_fn = try mix_mod.function("tf_fitq_moe_pre_tables_split"),
            .mix10_l3_fns = .{ try mix_mod.function("tf_fitq_moe_gum10_l3"), try mix_mod.function("tf_fitq_moe_dnm10_l3") },
            .mix10_l3_occ = undefined,
            .mix10_lean_fns = .{ try mix_mod.function("tf_fitq_moe_gu10_l3"), try mix_mod.function("tf_fitq_moe_dn10_l3") },
            .u1 = try @import("fitq_moe_mix.zig").U1Fns.load(mix_mod),
            .gu_fns = undefined,
            .dn_fns = undefined,
            .gu_occ = undefined,
            .dn_occ = undefined,
            .guf_fns = undefined,
            .dnf_fns = undefined,
            .guf_occ = undefined,
            .dnf_occ = undefined,
            .v_fns = undefined,
            .v_occ = undefined,
            .vp_fns = .{ try mod.function("tf_fitq_moe_guvp_plain8"), try mod.function("tf_fitq_moe_dnvp_plain8") },
            .vp_occ = undefined,
            .guf8_fns = @splat(null),
            .guf8_occ = @splat(1),
            .gu8_fns = @splat(null),
        };
        e.vp_occ = .{ @max(try e.vp_fns[0].occupancy(gx_threads, gx_shared), 1), @max(try e.vp_fns[1].occupancy(gx_threads, gx_shared), 1) };
        e.u1_2phase_occ = @max(try e.u1_2phase_128_fn.occupancy(128, 0), 1);
        e.u1_2phase_r128_occ = @max(try e.u1_2phase_128_r128_fn.occupancy(128, 0), 1);
        for (&e.mix10_occ, e.mix10_fns) |*o, f| o.* = @max(try f.occupancy(gx_threads, gx_shared), 1);
        e.mix10_p_occ = @max(try e.mix10_p_fn.occupancy(gx_threads, gx_shared), 1);
        for (&e.mix10f_occ, e.mix10f_fns, [2]u32{ gx_threads, gx_wide_threads }) |*o, f, t| o.* = @max(try f.occupancy(t, mixFedShared(t / 32, 8 * 512)), 1);
        e.mix10df_occ = @max(try e.mix10df_fn.occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
        e.mix10df_pipe_occ = @max(try e.mix10df_pipe_fn.occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
        e.mix10df_sc_occ = @max(try e.mix10df_sc_fn.occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
        for (&e.mix10v_occ, e.mix10v_fns) |*o, f| o.* = @max(try f.occupancy(gx_threads, gx_shared), 1);
        for (&e.mix10_l3_occ, e.mix10_l3_fns) |*o, f| o.* = @max(try f.occupancy(gx_threads, gx_shared), 1);
        inline for (codes, 0..) |c, ci| {
            e.gu_fns[ci] = try mod.function("tf_fitq_moe_gu_" ++ @tagName(c));
            e.dn_fns[ci] = try mod.function("tf_fitq_moe_dn_" ++ @tagName(c));
            e.gu_occ[ci] = @max(try e.gu_fns[ci].occupancy(gx_threads, gx_shared), 1);
            e.dn_occ[ci] = @max(try e.dn_fns[ci].occupancy(gx_threads, gx_shared), 1);
            e.guf_fns[ci] = try mod.function("tf_fitq_moe_gu_" ++ @tagName(c) ++ "_f512");
            e.dnf_fns[ci] = try mod.function("tf_fitq_moe_dn_" ++ @tagName(c) ++ "_f128");
            e.guf_occ[ci] = @max(try e.guf_fns[ci].occupancy(gx_threads, gfShared(8 * 512)), 1);
            e.dnf_occ[ci] = @max(try e.dnf_fns[ci].occupancy(gx_threads, gfShared(gf_blocks * 128)), 1);
            e.v_fns[ci] = .{ try mod.function("tf_fitq_moe_guv_" ++ @tagName(c)), try mod.function("tf_fitq_moe_dnv_" ++ @tagName(c)) };
            e.v_occ[ci] = .{ @max(try e.v_fns[ci][0].occupancy(gx_threads, gx_shared), 1), @max(try e.v_fns[ci][1].occupancy(gx_threads, gx_shared), 1) };
            if (comptime hasWide(c)) {
                const f = try mod.function("tf_fitq_moe_gu8_" ++ @tagName(c) ++ "_f512");
                e.guf8_fns[ci] = f;
                e.guf8_occ[ci] = @max(try f.occupancy(gx_wide_threads, gf8Shared(8 * 512)), 1);
            }
            if (comptime hasGu8(c)) e.gu8_fns[ci] = try mod.function("tf_fitq_moe_gu8_" ++ @tagName(c));
        }
        return e;
    }

    pub fn unload(e: *Experts) void {
        e.mix_mod.unload();
        e.mod.unload();
    }

    pub fn gateUp(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, gu: Side) !void {
        const ci = @backingInt(code);
        if (e.gu8_fns[ci]) |w| {
            const units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(gu.n128, 128)));
            if (p.picks != 0 and p.npairs <= p.slots and units <= k.sms) {
                var a8: launch.Args = .{};
                a8.add(p);
                a8.add(gu);
                return launch.launch(w, .{ .grid = .{ .x = k.sms, .y = 1, .z = 1 }, .block = .{ .x = gx_wide_threads }, .shared = gu8_shared }, s, &a8);
            }
        }
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        try launch.launch(e.gu_fns[ci], .{ .grid = .{ .x = k.sms * e.gu_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gx_shared }, s, &a);
    }

    pub fn down(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, dn: Side, y: u64, ldy: u32) !void {
        if (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
        const ci = @backingInt(code);
        var a: launch.Args = .{};
        a.add(p);
        a.add(dn);
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        try launch.launch(e.dn_fns[ci], .{ .grid = .{ .x = k.sms * e.dn_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gx_shared }, s, &a);
    }

    pub fn gateUpFed(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, gu: Side, f: Feed) !void {
        const ci = @backingInt(code);
        if (e.guf8_fns[ci]) |w| {
            const units: u64 = @as(u64, @intCast(p.nitems)) * @as(u64, @intCast(@divExact(gu.n128, 128)));
            const ctas = k.sms * e.guf8_occ[ci];
            if (f.rows <= gf8_rows and units <= ctas) {
                var a8: launch.Args = .{};
                a8.add(p);
                a8.add(gu);
                a8.add(f);
                return launch.launch(w, .{ .grid = .{ .x = ctas, .y = 1, .z = 1 }, .block = .{ .x = gx_wide_threads }, .shared = gf8Shared(@intCast(f.d)) }, s, &a8);
            }
        }
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        a.add(f);
        try launch.launch(e.guf_fns[ci], .{ .grid = .{ .x = k.sms * e.guf_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gfShared(@intCast(f.d)) }, s, &a);
    }

    pub fn downFed(e: *const Experts, k: *const Kernels, s: Stream, code: Code, p: PlanArgs, dn: Side, y: u64, ldy: u32, f: Feed) !void {
        if (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
        const ci = @backingInt(code);
        var a: launch.Args = .{};
        a.add(p);
        a.add(dn);
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        a.add(f);
        try launch.launch(e.dnf_fns[ci], .{ .grid = .{ .x = k.sms * e.dnf_occ[ci], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gfShared(@intCast(f.d)) }, s, &a);
    }

    pub fn verify(e: *const Experts, k: *const Kernels, s: Stream, code: Code, pipe: bool, p: PlanArgs, side_: Side, down_: bool, y: u64, ldy: u32) !void {
        const ci = @backingInt(code);
        if (pipe and code != .plain8) return error.FitqShape;
        const v = if (pipe) e.vp_fns else e.v_fns[ci];
        const occ = if (pipe) e.vp_occ else e.v_occ[ci];
        if (down_ and (y % 16 != 0 or ldy % 4 != 0 or ldy < @as(u32, @intCast(side_.n)))) return error.FitqShape;
        const j: usize = @intFromBool(down_);
        var a: launch.Args = .{};
        a.add(p);
        a.add(side_);
        if (down_) {
            a.add(y);
            a.add(@as(i32, @intCast(ldy)));
        }
        try launch.launch(v[j], .{ .grid = .{ .x = k.sms * occ[j], .y = 1, .z = 1 }, .block = .{ .x = gx_threads }, .shared = gx_shared }, s, &a);
    }

    pub fn table(e: *const Experts, s: Stream, p: PlanArgs, gu: Side, dn: Side) !void {
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        a.add(dn);
        try launch.launch(e.table_fn, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = table_threads } }, s, &a);
    }

    pub fn preTableUni(e: *const Experts, s: Stream, p: PlanArgs, gu: Side, dn: Side, w: *const Work) !void {
        var a: launch.Args = .{};
        a.add(p);
        a.add(gu);
        a.add(dn);
        a.add(w.at(.mix));
        try launch.launch(e.pre_table_uni_fn, .{ .grid = .{ .x = 18, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn act(e: *const Experts, s: Stream, h: u64, ldh: u32, width: u32, out: u64, ldo: u32, rows: u32) !void {
        if (rows == 0) return;
        if (width % 4 != 0 or h % 8 != 0 or ldh % 4 != 0 or ldh < 2 * width or out % 8 != 0 or ldo % 4 != 0 or ldo < width) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(h);
        a.add(@as(i32, @intCast(ldh)));
        a.add(@as(i32, @intCast(width)));
        a.add(out);
        a.add(@as(i32, @intCast(ldo)));
        try launch.launch(e.act_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = row_threads } }, s, &a);
    }

    pub fn split(e: *const Experts, s: Stream, p: PlanArgs, m: Mix, w: *const Work) !void {
        var a: launch.Args = .{};
        a.add(p);
        a.add(m.gu_of);
        a.add(@as(i32, m.ngu));
        a.add(m.dn_of);
        a.add(@as(i32, m.ndn));
        a.add(w.mixItems(false, 0));
        a.add(w.mixCounts(false, 0));
        a.add(@as(i32, @intCast(w.nseg)));
        try launch.launch(e.split_fn, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024 } }, s, &a);
    }

    pub fn scatter(e: *const Experts, s: Stream, h: u64, ldh: u32, d: u32, members: u64, picks: u64, experts: u32, y: u64, ldy: u32, rows: u32) !void {
        if (rows == 0) return;
        if (d % 4 != 0 or h % 8 != 0 or ldh % 4 != 0 or ldh < d or y % 16 != 0 or ldy % 4 != 0 or ldy < d or members % 4 != 0 or picks % 4 != 0) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(h);
        a.add(@as(i32, @intCast(ldh)));
        a.add(@as(i32, @intCast(d)));
        a.add(members);
        a.add(picks);
        a.add(@as(i32, @intCast(experts)));
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
        try launch.launch(e.out_fn, .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = row_threads } }, s, &a);
    }

    /// Execute one routed FITQ MoE layer (uniform or mixed code per side).
    pub fn run(e: *const Experts, k: *const Kernels, s: Stream, l: Layer, w: *const Work, c: Call) !void {
        if (c.rows == 0) return;
        if (c.rows > w.cap or c.topk == 0 or c.topk > w.slots or l.experts == 0 or l.experts > w.experts or l.width != w.width or l.dims != w.dims) return error.FitqShape;
        if (l.mix) |m| return @import("fitq_moe_mix.zig").runMixed(e, k, s, l, m, w, c);
        const routed = c.rows * c.topk;
        const t = capTileForSmem(callTile(l, c, w.slots), k.smem_optin);
        if (t != tile and t != quarter_tile and t != prompt_tile and t != item_tile) return error.FitqShape;
        const nseg: u32 = @intCast(grouped.maxItems(c.rows * w.slots, l.experts + 1, t));
        if (w.nseg != 0 and nseg > w.nseg) return error.FitqShape;
        const small = t == tile and decodeCall(l, c.rows, w.slots);
        const ver = t == tile and verifyFits(l, c.rows, nseg) and (c.verify orelse verifyCall(l, c.rows, nseg));
        const pipe_gu = ver and rules.verifyPipe(l.gu.code, c.rows, l.dims);
        const pipe_dn = ver and rules.verifyPipe(l.dn.code, c.rows, l.dims);
        const xin = inRows(l, w);
        const xdn: host.Rows = .{ .xq = w.at(.xdn), .ldx = host.rowPitch(l.width), .amax = w.at(.amax_dn), .sum = w.at(.sum_dn) };
        const p: PlanArgs = .{ .items = c.plan.items, .counts = c.plan.counts, .members = c.plan.members, .nitems = @intCast(nseg), .slots = @intCast(w.slots), .experts = @intCast(l.experts), .tok = w.at(.tok), .sidx = w.at(.sidx) };
        var gu = side(l.gu, xin, w.at(.hgu), 2 * l.width, w, .segs_gu);
        gu.acc = w.at(.ks_acc);
        gu.cnt = w.at(.ks_cnt);
        const dn = side(l.dn, xdn, w.at(.hdn), l.dims, w, .segs_dn);
        var pg = p;
        if (small and plansItself(l, c.rows, w.slots)) {
            pg.picks = c.picks;
            pg.npairs = @intCast(c.rows * w.slots);
        }
        if (small and c.rows == 1 and pg.picks != 0) {
            return @import("fitq_moe_mix.zig").runU1(e, k, s, l, null, w, c, pg, gu, dn, xin, xdn, fed(l, c));
        }
        const tok16_ok = rules.preOptOn() and c.verify != true and rules.tok16Fits(c.rows, c.topk, l.experts) and
            l.gu.code != .plain8 and l.dn.code != .plain8 and
            c.y % 16 == 0 and c.ldy % 4 == 0 and c.ldy >= l.dims and c.plan.members != 0;
        const fast_sp = rules.tok16SelfPlanFits(c.rows, w.slots, l.experts, l.gu.code == .plain8 or l.dn.code == .plain8, l.gu.rot_in, l.dn.rot_in);
        if (small and !fed(l, c) and tok16_ok) {
            const sp = plansItself(l, c.rows, w.slots);
            const sp_ok = if (fast_sp) (c.picks != 0) else (c.picks != 0 and c.rows * w.slots <= 256 and c.plan.items != 0 and c.plan.counts != 0);
            if (!sp or sp_ok) {
                return @import("fitq_moe_mix.zig").runTok16(e, k, s, l, null, w, c, if (sp) pg else p, gu, dn, xin, xdn, sp);
            }
        }
        if (!small and (ver or t == quarter_tile) and tok16_ok) {
            if (fast_sp and c.picks != 0) {
                var pfast = p;
                pfast.picks = c.picks;
                pfast.npairs = @intCast(c.rows * w.slots);
                return @import("fitq_moe_mix.zig").runTok16(e, k, s, l, null, w, c, pfast, gu, dn, xin, xdn, true);
            }
            if (c.plan.items != 0 and c.plan.counts != 0) {
                return @import("fitq_moe_mix.zig").runTok16(e, k, s, l, null, w, c, p, gu, dn, xin, xdn, false);
            }
        }
        if (small and fed(l, c)) {
            try e.gateUpFed(k, s, l.gu.code, pg, gu, .{ .x = c.x, .ldx = @intCast(c.ldx), .d = @intCast(l.dims), .rows = @intCast(c.rows), .isign = l.gu.signs, .sstride = 0 });
            if (c.act == null) return e.downFed(k, s, l.dn.code, p, dn, c.y, c.ldy, .{ .x = w.at(.hgu), .ldx = @intCast(2 * l.width), .d = @intCast(l.width), .rows = @intCast(c.rows), .isign = l.dn.signs, .sstride = @intCast(l.dn.sstride) });
        } else {
            if (!c.xin_ready) try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, c.rows, 0);
            if (small) {
                try e.gateUp(k, s, l.gu.code, pg, gu);
            } else if (ver) {
                try e.verify(k, s, l.gu.code, pipe_gu, p, gu, false, 0, 0);
            } else if (t == quarter_tile and rules.preOptOn()) {
                try e.preTableUni(s, p, gu, dn, w);
                const gu_per_u: u32 = @divExact(@as(u32, @intCast(gu.n128)), 128);
                var agu: launch.Args = .{};
                agu.add(w.at(.segs_gu));
                agu.add(@as(i32, @backingInt(l.gu.code)));
                agu.add(w.at(.mix));
                agu.add(@as(i32, @intCast(gu_per_u)));
                try k.p5k.rfk.launchPre4UniRf(s, l.gu.code, false, nseg * gu_per_u, &agu);
            } else {
                try e.table(s, p, gu, dn);
                try l.gu.exec(k, s, w.at(.segs_gu), nseg, t);
            }
        }
        try e.runAct(k, s, l, w, c, xdn);
        if (small) return e.down(k, s, l.dn.code, p, dn, c.y, c.ldy);
        if (ver) return e.verify(k, s, l.dn.code, pipe_dn, p, dn, true, c.y, c.ldy);
        if (t == quarter_tile and rules.preOptOn()) {
            const dn_per_u: u32 = @divExact(@as(u32, @intCast(dn.n128)), 128);
            const fuse_out = c.y % 16 == 0 and c.ldy % 4 == 0 and c.ldy >= l.dims;
            var adn: launch.Args = .{};
            adn.add(w.at(.segs_dn));
            adn.add(@as(i32, @backingInt(l.dn.code)));
            adn.add(w.at(.mix) + 4);
            adn.add(@as(i32, @intCast(dn_per_u)));
            if (fuse_out) {
                adn.add(c.y);
                adn.add(@as(i32, @intCast(c.ldy)));
                adn.add(c.plan.members);
                adn.add(w.at(.hdn));
            }
            try k.p5k.rfk.launchPre4UniRf(s, l.dn.code, fuse_out, nseg * dn_per_u, &adn);
            if (!fuse_out) try e.scatter(s, w.at(.hdn), l.dims, l.dims, c.plan.members, c.picks, l.experts, c.y, c.ldy, routed);
            return;
        }
        try l.dn.exec(k, s, w.at(.segs_dn), nseg, t);
        try e.scatter(s, w.at(.hdn), l.dims, l.dims, c.plan.members, c.picks, l.experts, c.y, c.ldy, routed);
    }

    pub fn runAct(e: *const Experts, k: *const Kernels, s: Stream, l: Layer, w: *const Work, c: Call, xdn: host.Rows) !void {
        const routed = c.rows * c.topk;
        const sidx: u64 = if (l.dn.signs != 0) w.at(.sidx) else 0;
        if (c.act_rot) |ar| {
            return ar.f(ar.ctx, s, w.at(.hgu), l.dn.signs, sidx, l.dn.sstride, xdn, routed, l.width);
        }
        if (c.act) |a| {
            try a.f(a.ctx, s, w.at(.hgu), w.at(.act), routed, l.width);
            try k.produce(s, w.at(.act), l.width, l.width, l.dn.rot_in, l.dn.signs, sidx, l.dn.sstride, xdn, routed, 0);
        } else if (l.width == 512 and l.dn.rot_in == 256 and xdn.xq % 4 == 0 and xdn.ldx % 4 == 0) {
            var a: launch.Args = .{};
            a.add(w.at(.hgu));
            a.add(@as(i32, @intCast(2 * l.width)));
            a.add(l.dn.signs);
            a.add(sidx);
            a.add(@as(i32, @intCast(l.dn.sstride)));
            a.add(xdn.xq);
            a.add(@as(i32, @intCast(xdn.ldx)));
            a.add(xdn.amax);
            a.add(xdn.sum);
            try launch.launch(e.act_r256_fast_fn, .{ .grid = .{ .x = routed, .y = 1, .z = 1 }, .block = .{ .x = 64 } }, s, &a);
        } else if (k.fused.moeFunction(l.width, l.dn.rot_in) != null) {
            try k.fused.moeAct(s, w.at(.hgu), 2 * l.width, l.width, w.at(.act), l.width, routed, sidx, l.dn.sstride, .{ .rot_in = l.dn.rot_in, .signs = l.dn.signs, .x = xdn });
        } else {
            try e.act(s, w.at(.hgu), 2 * l.width, l.width, w.at(.act), l.width, routed);
            try k.produce(s, w.at(.act), l.width, l.width, l.dn.rot_in, l.dn.signs, sidx, l.dn.sstride, xdn, routed, 0);
        }
    }

    pub fn producesInput(l: Layer, w: *const Work, c: Call) bool {
        const small = if (l.mix) |m| mixedCall(l, m, c.rows, w.slots) else decodeCall(l, c.rows, w.slots);
        return !(callTile(l, c, w.slots) == tile and small and fed(l, c));
    }

    pub fn produceInput(k: *const Kernels, s: Stream, l: Layer, w: *const Work, c: Call) !void {
        if (c.rows == 0 or c.rows > w.cap or l.dims != w.dims or !producesInput(l, w, c)) return error.FitqShape;
        try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, inRows(l, w), c.rows, 0);
    }

    pub fn decodeSize(l: Layer, rows: usize) bool {
        const wide = l.gu.code.words() >= 48 or l.dn.code.words() >= 48;
        return !(wide and rows >= 2 and l.dims >= 4096);
    }
};

pub fn callTile(l: Layer, c: Call, slots: usize) usize {
    return if (c.tile != 0) c.tile else tileFor(l, c.rows, slots);
}

pub fn inRows(l: Layer, w: *const Work) host.Rows {
    return .{ .xq = w.at(.xin), .ldx = host.rowPitch(l.dims), .amax = w.at(.amax_in), .sum = w.at(.sum_in) };
}

pub fn fed(l: Layer, c: Call) bool {
    return c.rows <= fed_rows and l.gu.rot_in == 512 and l.dn.rot_in == 128 and
        l.dims % 512 == 0 and l.dims / 512 <= gf_blocks and l.width % 128 == 0 and l.width / 128 <= gf_blocks and
        l.dims % 64 == 0 and l.width % 64 == 0 and c.x % 8 == 0 and c.ldx % 4 == 0 and (c.act == null or l.gu.code != .t3);
}

pub fn decodeCall(l: Layer, rows: usize, slots: usize) bool {
    return rows <= host.decode_rows and items(rows, slots, l.experts) <= rules.gx_items and Experts.decodeSize(l, rows);
}

pub fn mixedCall(l: Layer, m: Mix, rows: usize, slots: usize) bool {
    var wide = false;
    for (m.gu[0..m.ngu]) |cd| wide = wide or cd.words() >= 48;
    for (m.dn[0..m.ndn]) |cd| wide = wide or cd.words() >= 48;
    return rows <= host.decode_rows and items(rows, slots, l.experts) <= rules.gx_items and !(wide and rows >= 2 and l.dims >= 4096);
}

pub fn selfplanOn() bool {
    return rules.moeSelfplanOn();
}

pub fn plansItself(l: Layer, rows: usize, slots: usize) bool {
    const has_p8 = if (l.mix) |m| (rules.sideHasPlain8(m.gu[0..m.ngu]) or rules.sideHasPlain8(m.dn[0..m.ndn])) else (l.gu.code == .plain8 or l.dn.code == .plain8);
    if (rules.tok16SelfPlanFits(rows, slots, l.experts, has_p8, l.gu.rot_in, l.dn.rot_in)) return true;
    const cap = if (l.mix != null and rules.moePipeOn() and !rules.p5On()) rules.plan_pairs else rules.planPairs();
    if (rows * slots > cap) return false;
    if (l.mix) |m| return mixedCall(l, m, rows, slots);
    return decodeCall(l, rows, slots);
}

pub fn side(kd: Kind, x: host.Rows, out: u64, ldo: u32, w: *const Work, segs: Work.Part) Side {
    const kt: i32 = @intCast((kd.k + 63) / 64);
    return .{ .w = kd.w, .n = @intCast(kd.n), .kt = kt, .n128 = @intCast(host.rows128(kd.n)), .xq = x.xq, .ldx = @intCast(x.ldx), .xamax = x.amax, .xsum = x.sum, .out = out, .ldo = @intCast(ldo), .acc = w.buf.ptr, .cnt = w.buf.ptr, .segs = w.at(segs) };
}

test {
    _ = @import("fitq_moe_test.zig");
}
