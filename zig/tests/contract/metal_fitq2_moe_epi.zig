//! Pure-CPU reference oracles for FITQ 2.0 grouped MoE fused mid-epilogue GPU contract tests.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq_plan");
const moe = plan.v2_moe;
const c2 = plan.format.codes2;
const R = @import("rig.zig");
const inv_sqrt128: f32 = 0.08838834764831845;

fn xs32(st: *u32) u32 {
    var x = st.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    st.* = x;
    return x;
}
fn pipeOf(d: M.Device, lib: M.Library, sym: []const u8) !M.Pipeline {
    return M.Pipeline.init(d, lib, sym, false);
}
pub fn fwht(blk: *[128]f32) void {
    @setFloatMode(.strict);
    var v: [4][32]f32 = undefined;
    for (0..4) |q| for (0..32) |l| {
        v[q][l] = blk[l + 32 * q];
    };
    var d: usize = 1;
    while (d < 32) : (d <<= 1) for (0..4) |q| {
        var nxt: [32]f32 = undefined;
        for (0..32) |l| nxt[l] = if ((l & d) != 0) (v[q][l ^ d] - v[q][l]) else (v[q][l] + v[q][l ^ d]);
        v[q] = nxt;
    };
    for (0..32) |l| {
        blk[l] = (v[0][l] + v[1][l]) + (v[2][l] + v[3][l]);
        blk[l + 32] = (v[0][l] - v[1][l]) + (v[2][l] - v[3][l]);
        blk[l + 64] = (v[0][l] + v[1][l]) - (v[2][l] + v[3][l]);
        blk[l + 96] = (v[0][l] - v[1][l]) - (v[2][l] - v[3][l]);
    }
}
fn fwht64(blk: *[128]f64) void {
    var v: [4][32]f64 = undefined;
    for (0..4) |q| for (0..32) |l| {
        v[q][l] = blk[l + 32 * q];
    };
    var d: usize = 1;
    while (d < 32) : (d <<= 1) for (0..4) |q| {
        var nxt: [32]f64 = undefined;
        for (0..32) |l| nxt[l] = if ((l & d) != 0) (v[q][l ^ d] - v[q][l]) else (v[q][l] + v[q][l ^ d]);
        v[q] = nxt;
    };
    for (0..32) |l| {
        blk[l] = (v[0][l] + v[1][l]) + (v[2][l] + v[3][l]);
        blk[l + 32] = (v[0][l] - v[1][l]) + (v[2][l] - v[3][l]);
        blk[l + 64] = (v[0][l] + v[1][l]) - (v[2][l] + v[3][l]);
        blk[l + 96] = (v[0][l] - v[1][l]) - (v[2][l] - v[3][l]);
    }
}
fn cpuCr2Exact(x: f32, cs: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (!(x > 0.0)) return 0.0;
    const c: f32 = cs * @as(f32, @floatCast(std.math.tanh(@as(f64, x / cs))));
    return c * c;
}
fn cpuSiluExact(x: f32) f32 {
    if (std.math.isNan(x) or std.math.isPositiveInf(x)) return x;
    if (std.math.isNegativeInf(x)) return 0.0;
    return x / (1.0 + @as(f32, @floatCast(@exp(@as(f64, -x)))));
}
pub fn runExact(a: std.mem.Allocator, dev: M.Device, lib_m: M.Library, r: *R.Rig, swiglu: bool) !bool {
    r.reset();
    const n, const gn, const rows, const tk, const sk = .{ 256, if (swiglu) @as(usize, 512) else 256, 2, 2, 4 };
    const slots = rows * tk;
    const pin, const sb = .{ try a.alloc(f32, slots * sk * gn), try a.alloc(u8, 256) };
    defer a.free(pin);
    defer a.free(sb);
    const want = try a.alloc(f32, slots * n);
    defer a.free(want);
    @memset(pin, 0.0);
    var st: u32 = if (swiglu) 0xA1B2C3D4 else 0x55667788;
    for (sb) |*b| b.* = @truncate(xs32(&st) >> 16);
    const descs = [2]moe.ExpertDesc{ .{ .w_off = 0, .s_off = 0, .sin_off = 0, .sout_off = 64 }, .{ .w_off = 0, .s_off = 0, .sin_off = 128, .sout_off = 192 } };
    const route = [_]u32{ 0, 1, 1, 0 };
    const cs: f32 = 16.0;
    for (0..slots) |sl| {
        const gs = sb[descs[route[sl]].sout_off..][0..64];
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            for (0..128) |j| {
                const col = nb + j;
                const sgn: f32 = if (c2.signBit(gs, col) == 1) -1.0 else 1.0;
                const mag: f32 = if (swiglu) (if ((j & 1) == 0) 64.0 else 0.0) else (if ((j & 1) == 0) 512.0 else -512.0);
                for (0..sk) |ki| pin[(sl * sk + ki) * gn + col] = (sgn * mag) / @as(f32, @floatFromInt(sk));
                if (swiglu) {
                    const uv_s: f32 = @floatFromInt(@as(i32, @intCast((xs32(&st) & 0x1F) + 1)) - 16);
                    for (0..sk) |ki| pin[(sl * sk + ki) * gn + n + col] = uv_s / @as(f32, @floatFromInt(sk));
                }
            }
        }
    }
    for (0..slots) |sl| {
        const gs = sb[descs[route[sl]].sout_off..][0..64];
        const ds = sb[descs[route[sl]].sin_off..][0..32];
        var bg: [128]f32 = undefined;
        var bu: [128]f32 = undefined;
        var ba: [128]f32 = undefined;
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            for (0..128) |j| {
                const col = nb + j;
                var sg: f32 = 0.0;
                var su: f32 = 0.0;
                for (0..sk) |ki| sg += pin[(sl * sk + ki) * gn + col];
                if (swiglu) for (0..sk) |ki| {
                    su += pin[(sl * sk + ki) * gn + n + col];
                };
                bg[j] = sg;
                bu[j] = su;
            }
            fwht(&bg);
            if (swiglu) fwht(&bu);
            for (0..128) |j| {
                const col = nb + j;
                var gv = bg[j] * inv_sqrt128;
                if (c2.signBit(gs, col) == 1) gv = -gv;
                var act: f32 = undefined;
                if (swiglu) {
                    var uv = bu[j] * inv_sqrt128;
                    if (c2.signBit(gs, n + col) == 1) uv = -uv;
                    act = cpuSiluExact(gv) * uv;
                } else act = cpuCr2Exact(gv, cs);
                if (c2.signBit(ds, col) == 1) act = -act;
                ba[j] = act;
            }
            fwht(&ba);
            for (0..128) |j| want[sl * n + nb + j] = ba[j] * inv_sqrt128;
        }
    }
    const rp, const rsb, const rd = .{ try r.input(std.mem.sliceAsBytes(pin)), try r.input(sb), try r.input(std.mem.sliceAsBytes(&descs)) };
    const rr, const of = .{ try r.input(std.mem.sliceAsBytes(&route)), try r.output(slots * n * 4) };
    const args = moe.GroupedMoeArgs{ .n = n, .k = n, .rows = rows, .top_k = tk, .split_k = sk, .code = 9, .num_experts = 2, .has_in_signs = 1, .has_out_signs = 1, .act_kind = @intFromBool(swiglu), .clamp_scale = cs };
    const pf = try pipeOf(dev, lib_m, if (swiglu) "tf_fitq2_moe_mid_swiglu" else "tf_fitq2_moe_mid_clamped_relu2");
    defer pf.deinit();
    const pass = r.begin();
    try moe.encodeMidEpilogue(pass.e, pf, rp, rp, rsb, rd, rd, rr, of, args);
    try r.finish(pass);
    return (try r.intact()) and std.mem.eql(u8, std.mem.sliceAsBytes(want), r.bytes(of, slots * n * 4));
}
pub fn runDomain(a: std.mem.Allocator, dev: M.Device, lib_m: M.Library, r: *R.Rig, swiglu: bool, nf: bool, epi_fp64_max: *f64) !bool {
    r.reset();
    const n, const gn, const rows, const tk, const sk = .{ 256, if (swiglu) @as(usize, 512) else 256, 2, 2, 4 };
    const slots = rows * tk;
    const pin, const sb = .{ try a.alloc(f32, slots * sk * gn), try a.alloc(u8, 256) };
    defer a.free(pin);
    defer a.free(sb);
    const want64 = try a.alloc(f64, slots * n);
    defer a.free(want64);
    const blk_scale = try a.alloc(f64, slots * (n / 128));
    defer a.free(blk_scale);
    var st: u32 = 0x778899AA;
    for (pin) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768)) / 4096.0;
    if (nf) {
        pin[3] = std.math.inf(f32);
        pin[17] = -std.math.inf(f32);
        pin[29] = @bitCast(@as(u32, 0x7FC00011));
    }
    for (sb) |*b| b.* = @truncate(xs32(&st) >> 16);
    const descs = [2]moe.ExpertDesc{ .{ .w_off = 0, .s_off = 0, .sin_off = 0, .sout_off = 64 }, .{ .w_off = 0, .s_off = 0, .sin_off = 128, .sout_off = 192 } };
    const route = [_]u32{ 0, 1, 1, 0 };
    const cs: f64 = 16.0;
    const inv64: f64 = @as(f64, inv_sqrt128);
    var bg: [128]f64 = undefined;
    var bu: [128]f64 = undefined;
    var ba: [128]f64 = undefined;
    for (0..slots) |sl| {
        const gs = sb[descs[route[sl]].sout_off..][0..64];
        const ds = sb[descs[route[sl]].sin_off..][0..32];
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            for (0..128) |j| {
                const col = nb + j;
                var sg: f64 = 0.0;
                var su: f64 = 0.0;
                for (0..sk) |ki| sg += @as(f64, pin[(sl * sk + ki) * gn + col]);
                if (swiglu) for (0..sk) |ki| {
                    su += @as(f64, pin[(sl * sk + ki) * gn + n + col]);
                };
                bg[j] = sg;
                bu[j] = su;
            }
            fwht64(&bg);
            if (swiglu) fwht64(&bu);
            var bmax: f64 = 1.0;
            for (0..128) |j| {
                const col = nb + j;
                var gv = bg[j] * inv64;
                if (c2.signBit(gs, col) == 1) gv = -gv;
                var act: f64 = undefined;
                if (swiglu) {
                    var uv = bu[j] * inv64;
                    if (c2.signBit(gs, n + col) == 1) uv = -uv;
                    act = if (std.math.isNan(gv) or std.math.isPositiveInf(gv)) gv else if (std.math.isNegativeInf(gv)) 0.0 else (gv / (1.0 + @exp(-gv))) * uv;
                } else {
                    act = if (std.math.isNan(gv)) gv else if (!(gv > 0.0)) 0.0 else blk: {
                        const c = cs * std.math.tanh(gv / cs);
                        break :blk c * c;
                    };
                }
                if (c2.signBit(ds, col) == 1) act = -act;
                ba[j] = act;
                if (std.math.isFinite(act)) bmax = @max(bmax, @abs(act));
            }
            fwht64(&ba);
            blk_scale[sl * (n / 128) + (nb / 128)] = bmax * 128.0 * inv64;
            for (0..128) |j| want64[sl * n + nb + j] = ba[j] * inv64;
        }
    }
    const rp, const rsb, const rd = .{ try r.input(std.mem.sliceAsBytes(pin)), try r.input(sb), try r.input(std.mem.sliceAsBytes(&descs)) };
    const rr, const of = .{ try r.input(std.mem.sliceAsBytes(&route)), try r.output(slots * n * 4) };
    const args = moe.GroupedMoeArgs{ .n = n, .k = n, .rows = rows, .top_k = tk, .split_k = sk, .code = 9, .num_experts = 2, .has_in_signs = 1, .has_out_signs = 1, .act_kind = @intFromBool(swiglu), .clamp_scale = @floatCast(cs) };
    const pf = try pipeOf(dev, lib_m, if (swiglu) "tf_fitq2_moe_mid_swiglu" else "tf_fitq2_moe_mid_clamped_relu2");
    defer pf.deinit();
    const pass = r.begin();
    try moe.encodeMidEpilogue(pass.e, pf, rp, rp, rsb, rd, rd, rr, of, args);
    try r.finish(pass);
    if (!(try r.intact())) return false;
    const got = std.mem.bytesAsSlice(f32, r.bytes(of, slots * n * 4));
    const eps_f64: f64 = @as(f64, std.math.floatEps(f32));
    for (want64, got, 0..) |w64, gv, idx| {
        if (std.math.isNan(w64) or std.math.isNan(gv)) {
            if (!(std.math.isNan(w64) and std.math.isNan(gv))) return false;
            continue;
        }
        if (std.math.isInf(w64) or std.math.isInf(gv)) {
            if (@as(u32, @bitCast(@as(f32, @floatCast(w64)))) != @as(u32, @bitCast(gv))) return false;
            continue;
        }
        const ad = @abs(@as(f64, gv) - w64);
        if (ad > epi_fp64_max.*) epi_fp64_max.* = ad;
        const bsc = blk_scale[idx / 128];
        if (ad > 16.0 * eps_f64 * @max(1.0, bsc)) return false;
    }
    return true;
}
