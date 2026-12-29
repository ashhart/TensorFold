//! Pure-CPU reference oracles for FITQ 2.0 grouped MoE fused mid-epilogue GPU contract tests.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq_plan");
const moe = plan.v2_moe;
const v2 = plan.v2;
const c2 = plan.format.codes2;
const sources = @import("kernel_sources");
const R = @import("rig.zig");
pub const inv_sqrt128: f32 = 0.08838834764831845;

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
fn dot4(q: [4]f32, x: [4]f32) f32 {
    @setFloatMode(.strict);
    return @mulAdd(f32, q[3], x[3], @mulAdd(f32, q[2], x[2], @mulAdd(f32, q[1], x[1], q[0] * x[0])));
}
fn dot16(q: [16]f32, x: [16]f32) f32 {
    @setFloatMode(.strict);
    return (dot4(q[0..4].*, x[0..4].*) + dot4(q[4..8].*, x[4..8].*)) + (dot4(q[8..12].*, x[8..12].*) + dot4(q[12..16].*, x[12..16].*));
}
fn sum16(x: [16]f32) f32 {
    @setFloatMode(.strict);
    return (((x[0] + x[4]) + (x[8] + x[12])) + ((x[1] + x[5]) + (x[9] + x[13]))) + (((x[2] + x[6]) + (x[10] + x[14])) + ((x[3] + x[7]) + (x[11] + x[15])));
}
fn ftz(v: f32) f32 {
    const u: u32 = @bitCast(v);
    return if ((u & 0x7F800000) == 0 and (u & 0x007FFFFF) != 0) @bitCast(u & 0x80000000) else v;
}
pub fn refGemv(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x: []const f32, code: u32, n: usize, k: usize, sks: u32, out_p: []f32) !void {
    @setFloatMode(.strict);
    const sn: usize = @max(1, sks);
    if (code == v2.plain8_code_id) {
        const cp = ((k / 16) + sn - 1) / sn;
        for (0..n) |row| for (0..sn) |sk| {
            const c0, const c1 = .{ (sk * cp) * 16, @min(k, ((sk + 1) * cp) * 16) };
            var acc: [32]f32, var xs: [32]f32 = .{ @splat(0.0), @splat(0.0) };
            for (0..32) |l| {
                var c = c0 + l * 16;
                while (c < c1) : (c += 512) {
                    var q16: [16]f32, var x16: [16]f32 = .{ undefined, undefined };
                    for (0..16) |j| {
                        q16[j] = @floatFromInt(raw[row * k + c + j]);
                        x16[j] = x[c + j];
                    }
                    acc[l] += dot16(q16, x16);
                    xs[l] += sum16(x16);
                }
            }
            var d: usize = 16;
            while (d >= 1) : (d >>= 1) {
                var na: [32]f32, var nx: [32]f32 = .{ undefined, undefined };
                for (0..32) |l| {
                    na[l] = acc[l] + acc[l ^ d];
                    nx[l] = xs[l] + xs[l ^ d];
                }
                acc = na;
                xs = nx;
            }
            out_p[sk * n + row] = (acc[0] - 128.0 * xs[0]) * s_row[row];
        };
        return;
    }
    const ce: c2.Code = @fromBackingInt(@intCast(code));
    const sp, const nt, const kt = .{ ce.spec(), n / 16, k / 16 };
    const tkp, const wb = .{ (kt + sn - 1) / sn, @as(usize, sp.W) * 4 };
    const centre: f32, const unit: f32 = .{ @as(f32, @floatFromInt(sp.centre256)) * (1.0 / 256.0), @bitCast(sp.unit_bits) };
    const dec = try a.alloc(u8, nt * kt * 256);
    defer a.free(dec);
    for (0..kt) |tk| for (0..nt) |tn| c2.decodeTile(ce, raw[(tk * nt + tn) * wb ..][0..wb], dec[(tk * nt + tn) * 256 ..][0..256]);
    for (0..sn) |sk| {
        const tk0 = @min(kt, sk * tkp);
        const tk1 = @min(kt, tk0 + tkp);
        for (0..nt) |tn| for (0..16) |rr| {
            var acc: f32, var xs: f32 = .{ 0.0, 0.0 };
            for (tk0..tk1) |tk| {
                var q16: [16]f32, var x16: [16]f32 = .{ undefined, undefined };
                for (0..16) |j| {
                    q16[j] = @floatFromInt(dec[(tk * nt + tn) * 256 + rr * 16 + j]);
                    x16[j] = ftz(x[tk * 16 + j]);
                }
                acc += dot16(q16, x16);
                xs += sum16(x16);
            }
            out_p[sk * n + tn * 16 + rr] = ftz(ftz(acc - ftz(centre * xs)) * ftz(unit * ftz(s_row[tn * 16 + rr])));
        };
    }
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
pub fn cpuCr2Exact(x: f32, cs: f32) f32 {
    @setFloatMode(.strict);
    if (std.math.isNan(x)) return x;
    if (!(x > 0.0)) return 0.0;
    const c: f32 = cs * @as(f32, @floatCast(std.math.tanh(@as(f64, x / cs))));
    return c * c;
}
pub fn cpuSiluExact(x: f32) f32 {
    @setFloatMode(.strict);
    if (std.math.isNan(x) or std.math.isPositiveInf(x)) return x;
    if (std.math.isNegativeInf(x)) return 0.0;
    const r = x / (1.0 + @as(f32, @floatCast(@exp(@as(f64, -x)))));
    const u: u32 = @bitCast(r);
    return if ((u & 0x7F800000) == 0 and (u & 0x007FFFFF) != 0) @bitCast(u & 0x80000000) else r;
}
pub fn cpuMid(y: []const f32, sb: []const u8, descs: []const moe.ExpertDesc, route: []const u32, n: usize, swiglu: bool, cs: f32, out: []f32) void {
    @setFloatMode(.strict);
    const gn = if (swiglu) n * 2 else n;
    var bg: [128]f32 = undefined;
    var bu: [128]f32 = undefined;
    var ba: [128]f32 = undefined;
    for (route, 0..) |eid, sl| {
        const gs = sb[descs[eid].sout_off..];
        const ds = sb[descs[eid].sin_off..];
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            for (0..128) |j| {
                bg[j] = y[sl * gn + nb + j];
                if (swiglu) bu[j] = y[sl * gn + n + nb + j];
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
            for (0..128) |j| out[sl * n + nb + j] = ba[j] * inv_sqrt128;
        }
    }
}
pub fn cpuReduce(y: []const f32, sb: []const u8, descs: []const moe.ExpertDesc, route: []const u32, n: usize, out: []f32) void {
    @setFloatMode(.strict);
    var blk: [128]f32 = undefined;
    for (route, 0..) |eid, sl| {
        const so = sb[descs[eid].sout_off..];
        var nb: usize = 0;
        while (nb < n) : (nb += 128) {
            for (0..128) |j| blk[j] = y[sl * n + nb + j];
            fwht(&blk);
            for (0..128) |j| {
                const col = nb + j;
                var ov = blk[j] * inv_sqrt128;
                if (c2.signBit(so, col) == 1) ov = -ov;
                out[sl * n + col] = ov;
            }
        }
    }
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
pub fn runSingleSplit(a: std.mem.Allocator, dev: M.Device, lib_m: M.Library, r: *R.Rig) !bool {
    @setFloatMode(.strict);
    const n, const k, const ne, const rows, const tk = .{ 256, 256, 2, 1, 2 };
    const slots = rows * tk;
    for ([_]u2{ 0, 1, 2, 3 }) |mode| {
        const swiglu = mode == 1;
        const is_mid = mode == 0 or mode == 1;
        const gn: usize = if (swiglu) n * 2 else n;
        const wo = @as(usize, @intCast(try v2.payloadBytes(@intCast(gn), @intCast(k), 9)));
        const ws, const ss = .{ (wo + 255) & ~@as(usize, 255), (gn * 4 + 255) & ~@as(usize, 255) };
        const wt = [2]f32{ 0.25, 0.75 };
        r.reset();
        const slab, const sall, const x = .{ try a.alloc(u8, ne * ws), try a.alloc(f32, ne * ss / 4), try a.alloc(f32, rows * k) };
        defer a.free(slab);
        defer a.free(sall);
        defer a.free(x);
        var st: u32 = 0x6A09E667 + @as(u32, mode);
        for (slab) |*b| b.* = @truncate(xs32(&st) >> 16);
        for (x) |*v| v.* = @as(f32, @floatFromInt(xs32(&st) & 0xFFFF)) / 65536.0 + 0.5;
        const sb = try a.alloc(u8, 256);
        defer a.free(sb);
        for (sb) |*b| b.* = @truncate(xs32(&st) >> 16);
        const rsign = try r.input(sb);
        var descs: [ne]moe.ExpertDesc = undefined;
        const out_sign = ((gn + 31) / 32) * 4;
        const in_sign = ((n + 31) / 32) * 4;
        for (0..ne) |e| descs[e] = .{ .w_off = @intCast(e * ws), .s_off = @intCast(e * ss), .sin_off = @intCast(e * in_sign), .sout_off = @intCast(e * out_sign) };
        const route = [_]u32{ 0, 1 };
        if (is_mid) {
            const unit_s = try a.alloc(f32, gn);
            defer a.free(unit_s);
            @memset(unit_s, 1.0);
            const base = try a.alloc(f32, gn);
            defer a.free(base);
            for (0..ne) |e| {
                const woff: usize = @intCast(descs[e].w_off);
                const soff: usize = @intCast(descs[e].s_off / 4);
                try refGemv(a, slab[woff..][0..wo], unit_s, x, 9, gn, k, 1, base);
                for (0..gn) |ci| {
                    const b = base[ci];
                    if (b == 0.0 or !std.math.isFinite(b)) return false;
                    sall[soff + ci] = 1.0e13 / b;
                }
            }
        } else {
            for (0..ne) |e| {
                for (sall[e * ss / 4 ..][0..gn]) |*v| v.* = @as(f32, @floatFromInt(xs32(&st) & 0xFFFF)) / 65536.0 + 0.5;
            }
        }
        const yref = try a.alloc(f32, slots * gn);
        defer a.free(yref);
        for (0..slots) |sl| {
            const eid = route[sl];
            const woff: usize = @intCast(descs[eid].w_off);
            const soff: usize = @intCast(descs[eid].s_off / 4);
            try refGemv(a, slab[woff..][0..wo], sall[soff..][0..gn], x, 9, gn, k, 1, yref[sl * gn ..][0..gn]);
        }
        const want_len: usize = if (mode == 3) rows * n else slots * n;
        const want = try a.alloc(f32, want_len);
        defer a.free(want);
        if (mode == 3) {
            for (0..n) |ci| {
                var acc: f32 = 0.0;
                for (0..tk) |es| acc = @mulAdd(f32, wt[es] * 1.5, yref[es * n + ci], acc);
                want[ci] = acc;
            }
        } else if (mode == 2) {
            cpuReduce(yref, sb, &descs, &route, n, want);
        } else cpuMid(yref, sb, &descs, &route, n, swiglu, 16.0, want);
        const rw, const rs, const rd = .{ try r.input(slab), try r.input(std.mem.sliceAsBytes(sall)), try r.input(std.mem.sliceAsBytes(&descs)) };
        const rr, const rx = .{ try r.input(std.mem.sliceAsBytes(&route)), try r.input(std.mem.sliceAsBytes(x)) };
        const ry, const rp = .{ try r.output(slots * gn * 4), try r.output(slots * gn * 4) };
        const ro, const rh = .{ try r.output(slots * n * 4), try r.output(rows * n * 4) };
        const rwt = try r.input(std.mem.sliceAsBytes(&wt));
        const gargs = moe.GroupedMoeArgs{ .n = @intCast(gn), .k = @intCast(k), .rows = @intCast(rows), .top_k = @intCast(tk), .split_k = 1, .code = 9, .num_experts = ne, .out_f32 = 1 };
        const margs = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = 1, .code = 9, .num_experts = ne, .has_in_signs = 1, .has_out_signs = 1, .out_f32 = 1, .act_kind = @intFromBool(swiglu), .clamp_scale = 16.0 };
        const rargs = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = 1, .code = 9, .num_experts = ne, .has_out_signs = 1, .out_f32 = 1 };
        const cargs = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = 1, .code = 9, .num_experts = ne, .out_f32 = 1, .routed_scale = 1.5 };
        const pg = try pipeOf(dev, lib_m, "tf_fitq2_moe_gemv_fq3p5_ns_sg1");
        defer pg.deinit();
        const pass = r.begin();
        try moe.encodeGemv(pass.e, pg, "tf_fitq2_moe_gemv_fq3p5_ns_sg1", rw, rw, rs, rd, rr, rx, ry, rp, gargs);
        if (mode == 0 or mode == 1) {
            const pm = try pipeOf(dev, lib_m, if (swiglu) "tf_fitq2_moe_mid_swiglu" else "tf_fitq2_moe_mid_clamped_relu2");
            defer pm.deinit();
            try moe.encodeMidEpilogue(pass.e, pm, rp, ry, rsign, rd, rd, rr, ro, margs);
        } else if (mode == 2) {
            const pr = try pipeOf(dev, lib_m, "tf_fitq2_moe_reduce_sk_rot128");
            defer pr.deinit();
            try moe.encodeReduceRot128(pass.e, pr, rp, ry, rsign, rd, rr, ro, rargs);
        } else {
            const pc = try pipeOf(dev, lib_m, "tf_fitq2_moe_weighted_combine");
            defer pc.deinit();
            try moe.encodeWeightedCombine(pass.e, pc, ry, rwt, rh, cargs);
        }
        try r.finish(pass);
        if (!try r.intact()) return false;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(yref), r.bytes(ry, slots * gn * 4))) return false;
        const out_bytes: usize = if (mode == 3) rows * n * 4 else slots * n * 4;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), r.bytes(if (mode == 3) rh else ro, out_bytes))) return false;
    }
    return true;
}
pub fn runEdges(a: std.mem.Allocator, dev: M.Device, r: *R.Rig) !bool {
    r.reset();
    const edges = [_]f32{
        -std.math.inf(f32), std.math.inf(f32),     @bitCast(@as(u32, 0x7FC00000)),
        -0.0,               0.0,                   -100.0,
        -89.0,              100.0,                 -1.0e-40,
        1.0e-40,            @bitCast(@as(u32, 1)),
    };
    var g: [128]f32 = @splat(0.0);
    var ug1: [128]f32 = @splat(1.0);
    var ug2: [128]f32 = @splat(2.0);
    for (edges, 0..) |v, i| g[i] = v;
    const probe_src =
        \\
        \\[[kernel, max_total_threads_per_threadgroup(128)]]
        \\void tf_fitq2_moe_probe_act(const device float* g [[buffer(0)]], const device float* u [[buffer(1)]],
        \\    device float* out [[buffer(2)]], uint gid [[thread_position_in_grid]],
        \\    constant TfFitq2MoeArgs& a [[buffer(3)]]) {
        \\  if (gid >= 128u) return;
        \\  const float gv = g[gid];
        \\  out[gid] = (a.act_kind == 0u) ? tf_fq2_moe_cr2(gv, a.clamp_scale) : tf_fq2_moe_silu(gv) * u[gid];
        \\}
    ;
    const src = try std.mem.concat(a, u8, &.{ sources.core_fitq2_moe_gemv, probe_src });
    defer a.free(src);
    const opts = M.CompileOptions{ .language = M.types.languageVersion(3, 2), .math_functions = .precise };
    const lib = try M.Library.fromSource(dev, src, opts);
    defer lib.deinit();
    const pipe = try pipeOf(dev, lib, "tf_fitq2_moe_probe_act");
    defer pipe.deinit();
    const rg, const ru1, const ru2 = .{ try r.input(std.mem.sliceAsBytes(&g)), try r.input(std.mem.sliceAsBytes(&ug1)), try r.input(std.mem.sliceAsBytes(&ug2)) };
    const rcr, const rsi, const rsw = .{ try r.output(128 * 4), try r.output(128 * 4), try r.output(128 * 4) };
    const eargs0 = moe.GroupedMoeArgs{ .n = 1, .k = 1, .rows = 1, .top_k = 1, .split_k = 1, .code = 9, .num_experts = 1, .act_kind = 0, .clamp_scale = 16.0 };
    const eargs1 = moe.GroupedMoeArgs{ .n = 1, .k = 1, .rows = 1, .top_k = 1, .split_k = 1, .code = 9, .num_experts = 1, .act_kind = 1 };
    const pass = r.begin();
    pass.e.setPipeline(pipe);
    pass.e.setBuffer(rg.buf, rg.off, 0);
    pass.e.setBuffer(ru1.buf, ru1.off, 1);
    pass.e.setBuffer(rcr.buf, rcr.off, 2);
    pass.e.setValue(eargs0, 3);
    pass.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
    pass.e.setBuffer(ru1.buf, ru1.off, 1);
    pass.e.setBuffer(rsi.buf, rsi.off, 2);
    pass.e.setValue(eargs1, 3);
    pass.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
    pass.e.setBuffer(ru2.buf, ru2.off, 1);
    pass.e.setBuffer(rsw.buf, rsw.off, 2);
    pass.e.setValue(eargs1, 3);
    pass.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(pass);
    if (!try r.intact()) return false;
    const prev = @as(usize, 0);
    var failed: usize = 0;
    const cr_b = r.bytes(rcr, 128 * 4);
    const si_b = r.bytes(rsi, 128 * 4);
    const sw_b = r.bytes(rsw, 128 * 4);
    for (edges, 0..) |x, i| {
        const want_cr: u32 = @bitCast(cpuCr2Exact(x, 16.0));
        const want_si: u32 = @bitCast(cpuSiluExact(x));
        const want_sw: u32 = @bitCast(cpuSiluExact(x) * 2.0);
        if (std.mem.readInt(u32, cr_b[i * 4 ..][0..4], .little) != want_cr) failed += 1;
        if (std.mem.readInt(u32, si_b[i * 4 ..][0..4], .little) != want_si) failed += 1;
        if (std.mem.readInt(u32, sw_b[i * 4 ..][0..4], .little) != want_sw) failed += 1;
    }
    if (std.mem.readInt(u32, si_b[0..4], .little) != 0x00000000) failed += 1;
    if ((std.mem.readInt(u32, cr_b[2 * 4 ..][0..4], .little) & 0x7FC00000) != 0x7FC00000) failed += 1;
    if (failed == prev) std.debug.print("PASS exact FITQ2_MOE non-finite edge vector: SiLU/SwiGLU/clamped_relu2 11/11 u32 bit-exact, silu(-Inf)=0x00000000\n", .{});
    return failed == prev;
}
