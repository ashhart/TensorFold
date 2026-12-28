//! Zero-plan direct and inline-fed 1-row routed FITQ MoE dispatch (fitq_mix.cu, fitq_moe.cu).
const std = @import("std");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
const moe = @import("fitq_moe.zig");
const Kernels = @import("fitq.zig").Kernels;

const Code = host.Code;

const mix = @import("fitq_moe_mix.zig");
/// Zero-plan direct & inline-fed 1-row (1u) routed MoE kernels from fitq_mix.cu.
pub const U1Fns = struct {
    dir: [4][2]Function,
    fed_gu: [2]Function,
    fed_dn: [2]Function,
    fed_dn_sc: Function,

    const dir_threads = [4]u32{ 128, 192, 128, 256 };

    pub fn load(mix_mod: Module) !U1Fns {
        return .{
            .dir = .{
                .{ try mix_mod.function("tf_fitq_moe_u1_w4p2_gu"), try mix_mod.function("tf_fitq_moe_u1_w4p2_dn") },
                .{ try mix_mod.function("tf_fitq_moe_u1_w6o2_gu"), try mix_mod.function("tf_fitq_moe_u1_w6o2_dn") },
                .{ try mix_mod.function("tf_fitq_moe_u1_w4o3_gu"), try mix_mod.function("tf_fitq_moe_u1_w4o3_dn") },
                .{ try mix_mod.function("tf_fitq_moe_u1_w8p1_gu"), try mix_mod.function("tf_fitq_moe_u1_w8p1_dn") },
            },
            .fed_gu = .{ try mix_mod.function("tf_fitq_moe_u1f_gu_w6o2"), try mix_mod.function("tf_fitq_moe_u1f_gu_w8p1") },
            .fed_dn = .{ try mix_mod.function("tf_fitq_moe_u1f_dn_w4o3"), try mix_mod.function("tf_fitq_moe_u1f_dn_w6o2") },
            .fed_dn_sc = try mix_mod.function("tf_fitq_moe_u1f_dn_sc_w6o2"),
        };
    }
};

fn hasWideT56(cs: []const Code) bool {
    for (cs) |cd| if (cd == .t5 or cd == .t6 or cd == .fq6 or cd == .fq5p5) return true;
    return false;
}

fn u1Direct(e: *const moe.Experts, k: *const Kernels, s: Stream, down_: bool, p: moe.PlanArgs, sd: moe.Side, mx: moe.MixArgs, topk: u32, ranks: u32, y: u64, ldy: u32, wide: bool, single: i32) !void {
    const per_u: u32 = @intCast(@divExact(sd.n128, 128));
    const grid: u32 = topk * per_u;
    const r: u32 = @max(ranks, 1);
    const eff: u32 = ((topk + r - 1) / r) * per_u;
    const v: usize = if (eff <= k.sms) 3 else if (eff <= 2 * k.sms) (if (sd.kt >= 28 and wide) @as(usize, 0) else 1) else 2;
    var a: launch.Args = .{};
    a.add(p);
    a.add(sd);
    if (down_) {
        a.add(y);
        a.add(@as(i32, @intCast(ldy)));
    }
    a.add(mx);
    a.add(@as(i32, @intCast(topk)));
    a.add(single);
    try launch.launch(e.u1.dir[v][@intFromBool(down_)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = U1Fns.dir_threads[v] } }, s, &a);
}

fn u1FedGu(e: *const moe.Experts, k: *const Kernels, s: Stream, p: moe.PlanArgs, gu: moe.Side, mx: moe.MixArgs, f: moe.Feed, topk: u32, ranks: u32, single: i32) !void {
    const per_u: u32 = @intCast(@divExact(gu.n128, 128));
    const grid: u32 = topk * per_u;
    const r: u32 = @max(ranks, 1);
    const eff: u32 = ((topk + r - 1) / r) * per_u;
    const wide = eff <= k.sms;
    const nw: u32 = if (wide) 8 else 6;
    const smem: u32 = nw * 512 + @as(u32, @intCast(f.d)) + 16;
    var a: launch.Args = .{};
    a.add(p);
    a.add(gu);
    a.add(mx);
    a.add(f);
    a.add(@as(i32, @intCast(topk)));
    a.add(single);
    try launch.launch(e.u1.fed_gu[@intFromBool(wide)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = nw * 32 }, .shared = smem }, s, &a);
}

fn u1FedDn(e: *const moe.Experts, k: *const Kernels, s: Stream, p: moe.PlanArgs, dn: moe.Side, mx: moe.MixArgs, y: u64, ldy: u32, f: moe.Feed, topk: u32, single: i32) !void {
    const grid: u32 = topk * @as(u32, @intCast(@divExact(dn.n128, 128)));
    const w6 = grid <= 2 * k.sms;
    const nw: u32 = if (w6) 6 else 4;
    const smem: u32 = nw * 512 + @as(u32, @intCast(f.d)) + 16;
    var a: launch.Args = .{};
    a.add(p);
    a.add(dn);
    a.add(y);
    a.add(@as(i32, @intCast(ldy)));
    a.add(mx);
    a.add(f);
    a.add(@as(i32, @intCast(topk)));
    a.add(single);
    try launch.launch(e.u1.fed_dn[@intFromBool(w6)], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = nw * 32 }, .shared = smem }, s, &a);
}

fn u1FedDnSc(e: *const moe.Experts, s: Stream, p: moe.PlanArgs, dn: moe.Side, mx: moe.MixArgs, y: u64, ldy: u32, f: moe.Feed, caps: [2]f32, topk: u32, single: i32) !void {
    const grid: u32 = topk * @as(u32, @intCast(@divExact(dn.n128, 128)));
    const smem: u32 = 6 * 512 + @as(u32, @intCast(f.d)) + 16;
    var a: launch.Args = .{};
    a.add(p);
    a.add(dn);
    a.add(y);
    a.add(@as(i32, @intCast(ldy)));
    a.add(mx);
    a.add(f);
    a.add(caps[0]);
    a.add(caps[1]);
    a.add(@as(i32, @intCast(topk)));
    a.add(single);
    try launch.launch(e.u1.fed_dn_sc, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = 192 }, .shared = smem }, s, &a);
}

/// Zero-plan direct/fed 1-row (1u) routed MoE path for both uniform (`m_opt == null`) and mixed layers.
pub fn runU1(e: *const moe.Experts, k: *const Kernels, s: Stream, l: moe.Layer, m_opt: ?moe.Mix, w: *const moe.Work, c: moe.Call, pg: moe.PlanArgs, gu: moe.Side, dn: moe.Side, xin: host.Rows, xdn: host.Rows, fd: bool) !void {
    if (c.y % 16 != 0 or c.ldy % 4 != 0 or c.ldy < @as(u32, @intCast(dn.n))) return error.FitqShape;
    const mx_gu: moe.MixArgs = if (m_opt) |m| mix.mixArgs(m.gu[0..m.ngu], m.gu_of) else std.mem.zeroes(moe.MixArgs);
    const mx_dn: moe.MixArgs = if (m_opt) |m| mix.mixArgs(m.dn[0..m.ndn], m.dn_of) else std.mem.zeroes(moe.MixArgs);
    const gu_sc: i32 = if (m_opt) |m| (if (m.ngu == 1) @backingInt(m.gu[0]) else -1) else @backingInt(l.gu.code);
    const dn_sc: i32 = if (m_opt) |m| (if (m.ndn == 1) @backingInt(m.dn[0]) else -1) else @backingInt(l.dn.code);
    const gu_wide = if (m_opt) |m| hasWideT56(m.gu[0..m.ngu]) else (l.gu.code == .t5 or l.gu.code == .t6 or l.gu.code == .fq6 or l.gu.code == .fq5p5);
    const dn_wide = if (m_opt) |m| hasWideT56(m.dn[0..m.ndn]) else (l.dn.code == .t5 or l.dn.code == .t6 or l.dn.code == .fq6 or l.dn.code == .fq5p5);
    const gu_has_p8 = if (m_opt) |m| rules.sideHasPlain8(m.gu[0..m.ngu]) else (l.gu.code == .plain8);
    const dn_has_p8 = if (m_opt) |m| rules.sideHasPlain8(m.dn[0..m.ndn]) else (l.dn.code == .plain8);
    const p2_r2048 = l.gu.rot_in == 2048 and l.dn.rot_in == 256 and @as(u64, k.sms) * e.u1_2phase_occ >= 128;
    const p2_r128 = l.gu.rot_in == 128 and l.dn.rot_in == 128 and @as(u64, k.sms) * e.u1_2phase_r128_occ >= 128;
    if (!fd and !c.xin_ready and !gu_has_p8 and !dn_has_p8 and c.act == null and c.act_rot == null and c.softcap == null and
        c.topk == 8 and l.dims == 2048 and l.width == 512 and (p2_r2048 or p2_r128) and
        gu.n128 == 1024 and dn.n128 == 2048 and gu.kt == 32 and dn.kt == 8 and
        c.x % 16 == 0 and c.ldx % 4 == 0 and (l.gu.signs == 0 or l.gu.signs % 4 == 0))
    {
        var a2p: launch.Args = .{};
        a2p.add(pg);
        a2p.add(gu);
        a2p.add(dn);
        a2p.add(c.y);
        a2p.add(@as(i32, @intCast(c.ldy)));
        a2p.add(mx_gu);
        a2p.add(mx_dn);
        a2p.add(c.x);
        a2p.add(l.gu.signs);
        a2p.add(l.dn.signs);
        a2p.add(@as(i32, @intCast(l.dn.sstride)));
        a2p.add(@as(i32, @intCast(c.topk)));
        a2p.add(gu_sc);
        a2p.add(dn_sc);
        const fn_2p = if (p2_r2048) e.u1_2phase_128_fn else e.u1_2phase_128_r128_fn;
        return launch.launch(fn_2p, .{ .grid = .{ .x = 128, .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a2p);
    }
    if (fd) {
        const fgu: moe.Feed = .{ .x = c.x, .ldx = @intCast(c.ldx), .d = @intCast(l.dims), .rows = 1, .isign = l.gu.signs, .sstride = 0 };
        try u1FedGu(e, k, s, pg, gu, mx_gu, fgu, c.topk, l.ranks, gu_sc);
    } else if (!c.xin_ready and !gu_has_p8 and l.gu.rot_in == 2048 and l.dims == 2048 and c.x % 16 == 0 and c.ldx % 4 == 0 and (l.gu.signs == 0 or l.gu.signs % 4 == 0)) {
        const gu_per_u: u32 = @intCast(@divExact(gu.n128, 128));
        var a: launch.Args = .{};
        a.add(pg);
        a.add(gu);
        a.add(mx_gu);
        a.add(c.x);
        a.add(l.gu.signs);
        a.add(@as(i32, @intCast(c.topk)));
        a.add(gu_sc);
        try launch.launch(e.u1_gu_r2048_fn, .{ .grid = .{ .x = c.topk * gu_per_u, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    } else {
        if (!c.xin_ready) try k.produce(s, c.x, c.ldx, l.dims, l.gu.rot_in, l.gu.signs, 0, 0, xin, 1, 0);
        try u1Direct(e, k, s, false, pg, gu, mx_gu, c.topk, l.ranks, 0, 0, gu_wide, gu_sc);
    }
    const fdn: moe.Feed = .{ .x = w.at(.hgu), .ldx = @intCast(2 * l.width), .d = @intCast(l.width), .rows = 1, .isign = l.dn.signs, .sstride = @intCast(l.dn.sstride) };
    if (c.act == null and c.act_rot == null and c.softcap == null and (fd or (l.dn.rot_in == 128 and l.width % 128 == 0 and l.width / 128 <= moe.gf_blocks))) {
        return u1FedDn(e, k, s, pg, dn, mx_dn, c.y, c.ldy, fdn, c.topk, dn_sc);
    }
    if (rules.p5On() and c.softcap != null and l.dn.rot_in == 128 and l.width % 128 == 0 and l.width / 128 <= moe.gf_blocks) {
        return u1FedDnSc(e, s, pg, dn, mx_dn, c.y, c.ldy, fdn, c.softcap.?, c.topk, dn_sc);
    }
    if (!dn_has_p8 and c.act == null and c.act_rot == null and c.softcap == null and l.dn.rot_in == 256 and l.width == 512 and dn.kt == 8) {
        const dn_per_u: u32 = @intCast(@divExact(dn.n128, 128));
        var a: launch.Args = .{};
        a.add(pg);
        a.add(dn);
        a.add(c.y);
        a.add(@as(i32, @intCast(c.ldy)));
        a.add(mx_dn);
        a.add(w.at(.hgu));
        a.add(@as(i32, @intCast(2 * l.width)));
        a.add(l.dn.signs);
        a.add(@as(i32, @intCast(l.dn.sstride)));
        a.add(@as(i32, @intCast(c.topk)));
        a.add(dn_sc);
        return launch.launch(e.u1_dn_kt8_act_r256_fn, .{ .grid = .{ .x = c.topk * dn_per_u, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }
    try e.runAct(k, s, l, w, c, xdn);
    return u1Direct(e, k, s, true, pg, dn, mx_dn, c.topk, l.ranks, c.y, c.ldy, dn_wide, dn_sc);
}
