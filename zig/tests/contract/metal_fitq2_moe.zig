//! Bit-exact FITQ 2.0 grouped MoE Metal 3.2 contracts, FP64 audit, and five adversarial controls.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq_plan");
const moe = plan.v2_moe;
const v2 = plan.v2;
const c2 = plan.format.codes2;
const sources = @import("kernel_sources");
const R = @import("rig.zig");
const epi = @import("metal_fitq2_moe_epi.zig");
const options = M.CompileOptions{ .language = M.types.languageVersion(3, 2), .math_functions = .precise };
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
fn writeY(dst: []u8, at: usize, v: f32, f32_out: bool) void {
    if (f32_out) {
        std.mem.writeInt(u32, dst[at * 4 ..][0..4], @bitCast(v), .little);
    } else {
        const u: u32 = @bitCast(v);
        const h: u16 = if ((u & 0x7FFFFFFF) > 0x7F800000) @truncate((u >> 16) | 0x40) else @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
        std.mem.writeInt(u16, dst[at * 2 ..][0..2], h, .little);
    }
}
fn refFwht(blk: *[128]f32) void {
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
fn eqBytes(want: []const u8, got: []const u8, f32_out: bool, qnan_ok: bool) bool {
    if (std.mem.eql(u8, want, got)) return true;
    if (!qnan_ok or !f32_out or want.len != got.len) return false;
    var i: usize = 0;
    while (i < want.len) : (i += 4) {
        const w = std.mem.readInt(u32, want[i..][0..4], .little);
        const g = std.mem.readInt(u32, got[i..][0..4], .little);
        if (w != g and !((w & 0x7FC00000) == 0x7FC00000 and (g & 0x7FC00000) == 0x7FC00000)) return false;
    }
    return true;
}
fn countNf(bytes: []const u8, f32_out: bool) usize {
    var nf: usize = 0;
    if (f32_out) {
        for (std.mem.bytesAsSlice(f32, bytes)) |v| {
            if (!std.math.isFinite(v)) nf += 1;
        }
    } else {
        for (std.mem.bytesAsSlice(u16, bytes)) |h| {
            if ((h & 0x7F80) == 0x7F80) nf += 1;
        }
    }
    return nf;
}
fn a256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}
fn fp64Err(a: std.mem.Allocator, raw: []const u8, s_row: []const f32, x: []const f32, code: u32, n: usize, k: usize, yf: []const f32) !f64 {
    const rb = try a.alloc(f64, n);
    defer a.free(rb);
    @memset(rb, 0.0);
    if (code == v2.plain8_code_id) {
        for (0..n) |ni| for (0..k) |ki| {
            rb[ni] += @as(f64, x[ki]) * (@as(f64, @floatFromInt(raw[ni * k + ki])) - 128.0) * @as(f64, s_row[ni]);
        };
    } else {
        const ce: c2.Code = @fromBackingInt(@intCast(code));
        const sp, const nt = .{ ce.spec(), n / 16 };
        var q: [256]u8 = undefined;
        for (0..k / 16) |tk| for (0..nt) |tn| {
            c2.decodeTile(ce, raw[(tk * nt + tn) * @as(usize, sp.W) * 4 ..][0 .. @as(usize, sp.W) * 4], &q);
            for (0..16) |rr| for (0..16) |cc| {
                rb[tn * 16 + rr] += @as(f64, x[tk * 16 + cc]) * (@as(f64, @floatFromInt(q[rr * 16 + cc])) - sp.centre()) * sp.unit64() * @as(f64, s_row[tn * 16 + rr]);
            };
        };
    }
    var mx: f64 = 0.0;
    for (0..n) |ni| {
        const d = @abs(@as(f64, yf[ni]) - rb[ni]);
        if (std.math.isFinite(d) and d > mx) mx = d;
    }
    return mx;
}
fn compileCtl(a: std.mem.Allocator, dev: M.Device, def: []const u8) !M.Library {
    const src = try std.mem.concat(a, u8, &.{ def, sources.core_fitq2_moe_gemv });
    defer a.free(src);
    return M.Library.fromSource(dev, src, options);
}
const Cfg = struct {
    sym: []const u8,
    code: u32,
    n: usize,
    k: usize,
    rows: usize = 1,
    top_k: usize = 3,
    sk: u32 = 1,
    per_slot_x: bool = false,
    out_f32: bool = true,
    ow: usize = 0,
    ox: usize = 0,
    nf: bool = false,
    sub: bool = false,
    cancel: bool = false,
    reps: usize = 1,
    zero: bool = false,
};
fn runCase(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig, cfg: Cfg, copy: ?[]u8, fp64_max: *f64) !bool {
    r.reset();
    const ne, const slots = .{ 4, cfg.rows * cfg.top_k };
    const w_one = @as(usize, @intCast(try v2.payloadBytes(@intCast(cfg.n), @intCast(cfg.k), cfg.code)));
    const ws, const ss = .{ a256(w_one + cfg.ow), a256(cfg.n * 4) };
    const slab0, const slab1, const s_all = .{ try a.alloc(u8, ne * ws), try a.alloc(u8, ne * ws), try a.alloc(u8, ne * ss) };
    defer for ([_][]u8{ slab0, slab1, s_all }) |b| a.free(b);
    @memset(slab0, 0xEE);
    @memset(slab1, 0xEE);
    @memset(s_all, 0);
    var descs: [4]moe.ExpertDesc = undefined;
    var stw: u32 = 0x9E370001 +% cfg.code *% 17;
    for (0..ne) |e| {
        const s1, const off = .{ (e & 1) == 1, e * ws + cfg.ow };
        for ((if (s1) slab1 else slab0)[off..][0..w_one]) |*b| b.* = @truncate(xs32(&stw) >> 16);
        for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, s_all[e * ss ..][0 .. cfg.n * 4]))), 0..) |*v, i| v.* = if (cfg.cancel) 1.0 else if (cfg.sub) @bitCast(@as(u32, switch (i % 4) {
            0 => 0x00000001,
            1 => 0x00400000,
            2 => 0x00800000,
            else => 0x3F800000,
        })) else 0.02 + 0.001 * @as(f32, @floatFromInt((i * 11 + e * 7) % 31));
        if (cfg.nf and e == 2) {
            @as([]f32, @alignCast(std.mem.bytesAsSlice(f32, s_all[e * ss ..][0 .. cfg.n * 4])))[3] = std.math.inf(f32);
            @as([]f32, @alignCast(std.mem.bytesAsSlice(f32, s_all[e * ss ..][0 .. cfg.n * 4])))[7] = @bitCast(@as(u32, 0x7FC00042));
        }
        descs[e] = .{ .w_off = @intCast(off), .s_off = @intCast(e * ss), .sin_off = 0, .sout_off = 0, .slab_idx = @intFromBool(s1) };
    }
    const route = try a.alloc(u32, slots);
    defer a.free(route);
    for (route, 0..) |*rid, i| rid.* = @intCast((i * 3 + 2) % ne);
    const x = try a.alloc(f32, (if (cfg.per_slot_x) slots else cfg.rows) * cfg.k);
    defer a.free(x);
    var stx: u32 = 0x51A2B3C4;
    for (x, 0..) |*v, i| {
        const ki = i % cfg.k;
        v.* = if (cfg.cancel) (if (ki == 0) 65504.0 else if (ki == 1) 0.25 else if (ki == cfg.k - 1) -65504.0 else 0.0) else if (cfg.sub) @bitCast(@as(u32, if (ki % 3 == 0) 1 else if (ki % 3 == 1) 0x007FFFFF else 0x3F800000)) else @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&stx) & 0xFFFF)) - 32768)) / 32768.0;
    }
    if (cfg.nf) {
        x[19] = @bitCast(@as(u32, 0x7FC01234));
        x[37] = -std.math.inf(f32);
        x[5] = @bitCast(@as(u32, 0x7F800001));
    }
    const ob = slots * cfg.n * (if (cfg.out_f32) @as(usize, 4) else 2);
    const want, const wp = .{ try a.alloc(u8, ob), try a.alloc(f32, slots * cfg.sk * cfg.n) };
    defer a.free(want);
    defer a.free(wp);
    for (0..slots) |sl| {
        const eid = route[sl];
        const wsrc = (if ((eid & 1) == 1) slab1 else slab0)[descs[eid].w_off..][0..w_one];
        const ssrc: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, s_all[descs[eid].s_off..][0 .. cfg.n * 4]));
        const xr = if (cfg.per_slot_x) sl else sl / cfg.top_k;
        const psl = wp[sl * cfg.sk * cfg.n ..][0 .. cfg.sk * cfg.n];
        try epi.refGemv(a, wsrc, ssrc, x[xr * cfg.k ..][0..cfg.k], cfg.code, cfg.n, cfg.k, cfg.sk, psl);
        if (cfg.sk == 1) {
            for (0..cfg.n) |c| writeY(want, sl * cfg.n + c, psl[c], cfg.out_f32);
            if (!cfg.nf and !cfg.sub and !cfg.cancel and cfg.out_f32) fp64_max.* = @max(fp64_max.*, try fp64Err(a, wsrc, ssrc, x[xr * cfg.k ..][0..cfg.k], cfg.code, cfg.n, cfg.k, psl[0..cfg.n]));
        }
    }
    const xp = try a.alloc(u8, x.len * 4 + cfg.ox);
    defer a.free(xp);
    @memset(xp, 0xDD);
    @memcpy(xp[cfg.ox..][0 .. x.len * 4], std.mem.sliceAsBytes(x));
    const rw0, const rw1, const rs = .{ try r.input(slab0), try r.input(slab1), try r.input(s_all) };
    const rd, const rr, const rx = .{ try r.input(std.mem.sliceAsBytes(&descs)), try r.input(std.mem.sliceAsBytes(route)), try r.input(xp) };
    const ry, const rp = .{ try r.output(ob), try r.output(slots * cfg.sk * cfg.n * 4) };
    if (cfg.zero) @memset(r.bytes(ry, ob), 0);
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    const args = moe.GroupedMoeArgs{ .n = @intCast(cfg.n), .k = @intCast(cfg.k), .rows = @intCast(cfg.rows), .top_k = @intCast(cfg.top_k), .split_k = cfg.sk, .code = cfg.code, .num_experts = ne, .out_f32 = @intFromBool(cfg.out_f32), .per_slot_x = @intFromBool(cfg.per_slot_x) };
    const pipe = try pipeOf(dev, lib, cfg.sym);
    defer pipe.deinit();
    var first: ?[]u8 = null;
    defer if (first) |fg| a.free(fg);
    for (0..cfg.reps) |_| {
        const pass = r.begin();
        try moe.encodeGemv(pass.e, pipe, cfg.sym, rw0, rw1, rs, rd, rr, .{ .buf = rx.buf, .off = rx.off + cfg.ox }, ry, rp, args);
        try r.finish(pass);
        if (!try r.intact()) return error.FitqGuard;
        if (!std.mem.eql(u8, before, try r.inputBytes())) return false;
        const got = if (cfg.sk == 1) r.bytes(ry, ob) else r.bytes(rp, slots * cfg.sk * cfg.n * 4);
        if (first == null) first = try a.dupe(u8, got) else if (!std.mem.eql(u8, first.?, got)) return false;
        if (!eqBytes(if (cfg.sk == 1) want else std.mem.sliceAsBytes(wp), got, cfg.sk > 1 or cfg.out_f32, cfg.nf)) return false;
        if (cfg.nf and countNf(got, cfg.sk > 1 or cfg.out_f32) == 0) return false;
        if (copy) |dst| @memcpy(dst, got);
    }
    return true;
}
fn runGrouped(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig, bm: u32, sk: u32) !bool {
    r.reset();
    const n, const k, const ne, const rows, const tk = .{ 256, 256, 4, @as(usize, bm), 2 };
    const slots, const wo = .{ rows * tk, @as(usize, @intCast(try v2.payloadBytes(n, k, 9))) };
    const ws, const ss = .{ a256(wo), a256(n * 4) };
    const slab, const sall, const x = .{ try a.alloc(u8, ne * ws), try a.alloc(u8, ne * ss), try a.alloc(f32, rows * k) };
    defer a.free(slab);
    defer a.free(sall);
    defer a.free(x);
    var st: u32 = 0x33445566;
    for (slab) |*b| b.* = @truncate(xs32(&st) >> 16);
    var descs: [4]moe.ExpertDesc = undefined;
    for (0..ne) |e| {
        for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, sall[e * ss ..][0 .. n * 4]))), 0..) |*v, i| v.* = 0.03 + 0.001 * @as(f32, @floatFromInt(i % 19));
        descs[e] = .{ .w_off = @intCast(e * ws), .s_off = @intCast(e * ss), .sin_off = 0, .sout_off = 0 };
    }
    for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768)) / 32768.0;
    const jobs = [_]moe.GroupedJob{
        .{ .expert_id = 1, .count = bm, .token_ids = .{ 0, 1, 2 % bm, 3 % bm }, .out_slots = .{ 0, 2, 4 % @as(u32, @intCast(slots)), 6 % @as(u32, @intCast(slots)) } },
        .{ .expert_id = 3, .count = bm, .token_ids = .{ 0, 1, 2 % bm, 3 % bm }, .out_slots = .{ 1, 3, 5 % @as(u32, @intCast(slots)), 7 % @as(u32, @intCast(slots)) } },
    };
    const wp = try a.alloc(f32, slots * sk * n);
    defer a.free(wp);
    for (jobs) |jb| for (0..jb.count) |m| {
        try epi.refGemv(a, slab[descs[jb.expert_id].w_off..][0..wo], @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, sall[descs[jb.expert_id].s_off..][0 .. n * 4]))), x[jb.token_ids[m] * k ..][0..k], 9, n, k, sk, wp[jb.out_slots[m] * sk * n ..][0 .. sk * n]);
    };
    const rw, const rs, const rd = .{ try r.input(slab), try r.input(sall), try r.input(std.mem.sliceAsBytes(&descs)) };
    const rj, const rx = .{ try r.input(std.mem.sliceAsBytes(&jobs)), try r.input(std.mem.sliceAsBytes(x)) };
    const ry, const rp = .{ try r.output(slots * n * 4), try r.output(slots * sk * n * 4) };
    const args = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = bm, .top_k = tk, .split_k = sk, .code = 9, .num_experts = ne };
    const pipe = try pipeOf(dev, lib, (try moe.groupedKernel(bm, args)).symbol);
    defer pipe.deinit();
    const pass = r.begin();
    try moe.encodeGroupedGemv(pass.e, pipe, bm, rw, rw, rs, rd, rj, jobs.len, rx, ry, rp, args);
    try r.finish(pass);
    return (try r.intact()) and std.mem.eql(u8, std.mem.sliceAsBytes(wp), r.bytes(rp, slots * sk * n * 4));
}
fn runRedComb(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig) !bool {
    r.reset();
    const n, const rows, const tk, const sk, const slots = .{ 256, 2, 2, 4, 4 };
    const pin, const sb, const wt = .{ try a.alloc(f32, slots * sk * n), try a.alloc(u8, 64), [4]f32{ 0.25, 0.75, 0.4, 0.6 } };
    defer a.free(pin);
    defer a.free(sb);
    var st: u32 = 0x13579BDF;
    for (pin) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768)) / 8192.0;
    for (sb) |*b| b.* = @truncate(xs32(&st) >> 16);
    const descs = [2]moe.ExpertDesc{ .{ .w_off = 0, .s_off = 0, .sin_off = 0, .sout_off = 0 }, .{ .w_off = 0, .s_off = 0, .sin_off = 0, .sout_off = 32 } };
    const route = [_]u32{ 0, 1, 1, 0 };
    const wy, const wh = .{ try a.alloc(f32, slots * n), try a.alloc(f32, rows * n) };
    defer a.free(wy);
    defer a.free(wh);
    {
        @setFloatMode(.strict);
        var blk: [128]f32 = undefined;
        for (0..slots) |sl| {
            const so = sb[descs[route[sl]].sout_off..][0..32];
            var nb: usize = 0;
            while (nb < n) : (nb += 128) {
                for (0..128) |j| {
                    var s: f32 = 0.0;
                    for (0..sk) |ki| s += pin[(sl * sk + ki) * n + nb + j];
                    blk[j] = s;
                }
                refFwht(&blk);
                for (0..128) |j| wy[sl * n + nb + j] = if (c2.signBit(so, nb + j) == 1) -(blk[j] * inv_sqrt128) else (blk[j] * inv_sqrt128);
            }
        }
        for (0..rows) |ri| for (0..n) |ci| {
            var acc: f32 = 0.0;
            for (0..tk) |es| acc = @mulAdd(f32, wt[ri * tk + es] * 2.5, wy[(ri * tk + es) * n + ci], acc);
            wh[ri * n + ci] = acc;
        };
    }
    const rp, const rsb, const rd = .{ try r.input(std.mem.sliceAsBytes(pin)), try r.input(sb), try r.input(std.mem.sliceAsBytes(&descs)) };
    const rr, const rw, const ry, const rh = .{ try r.input(std.mem.sliceAsBytes(&route)), try r.input(std.mem.sliceAsBytes(&wt)), try r.output(slots * n * 4), try r.output(rows * n * 4) };
    const args = moe.GroupedMoeArgs{ .n = n, .k = n, .rows = rows, .top_k = tk, .split_k = sk, .code = 9, .num_experts = 2, .has_out_signs = 1, .routed_scale = 2.5 };
    const pr, const pc = .{ try pipeOf(dev, lib, "tf_fitq2_moe_reduce_sk_rot128"), try pipeOf(dev, lib, "tf_fitq2_moe_weighted_combine") };
    defer pr.deinit();
    defer pc.deinit();
    const pass = r.begin();
    try moe.encodeReduceRot128(pass.e, pr, rp, rp, rsb, rd, rr, ry, args);
    try moe.encodeWeightedCombine(pass.e, pc, ry, rw, rh, args);
    try r.finish(pass);
    return (try r.intact()) and std.mem.eql(u8, std.mem.sliceAsBytes(wy), r.bytes(ry, slots * n * 4)) and std.mem.eql(u8, std.mem.sliceAsBytes(wh), r.bytes(rh, rows * n * 4));
}
fn checkRawAlias(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig) !bool {
    r.reset();
    const wb = @as(usize, @intCast(try v2.payloadBytes(128, 128, 9)));
    const w, const s, const x = .{ try a.alloc(u8, wb), try a.alloc(f32, 128), try a.alloc(f32, 128) };
    defer a.free(w);
    defer a.free(s);
    defer a.free(x);
    @memset(w, 0x3C);
    @memset(s, 1.0);
    for (x, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const d, const rid = .{ moe.ExpertDesc{ .w_off = 0, .s_off = 0, .sin_off = 0, .sout_off = 0 }, [_]u32{0} };
    const rw, const rs, const rd = .{ try r.input(w), try r.input(std.mem.sliceAsBytes(s)), try r.input(std.mem.asBytes(&d)) };
    const rr, const rx, const ry = .{ try r.input(std.mem.sliceAsBytes(&rid)), try r.input(std.mem.sliceAsBytes(x)), try r.output(512) };
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    const pg = try pipeOf(dev, lib, "tf_fitq2_moe_gemv_fq3p5_ns_sg1");
    defer pg.deinit();
    const pass = r.begin();
    pass.e.setPipeline(pg);
    for ([_]R.Ref{ rw, rw, rs, rd, rr, rx, rx, ry }, 0..) |ref, i| pass.e.setBuffer(ref.buf, ref.off, @intCast(i));
    pass.e.setValue(moe.GroupedMoeArgs{ .n = 128, .k = 128, .rows = 1, .top_k = 1, .split_k = 1, .code = 9, .num_experts = 1, .w0_bytes = @intCast(wb), .w1_bytes = @intCast(wb), .s_bytes = 512, .x_bytes = 512, .y_bytes = 512, .p_bytes = 512 }, 8);
    pass.e.dispatchGroups(M.Size.of(4, 1, 1), M.Size.of(32, 1, 1));
    try r.finish(pass);
    return !std.mem.eql(u8, before, try r.inputBytes());
}
fn runBounds(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig) !bool {
    const n, const k, const ne, const rows, const tk = .{ 256, 256, 2, 1, 1 };
    const slots, const wo = .{ rows * tk, @as(usize, @intCast(try v2.payloadBytes(n, k, 9))) };
    const ws, const ss = .{ a256(wo), a256(n * 4) };
    for ([_]u32{ 0, 1, 2, 3, 4, 5 }) |kind| {
        r.reset();
        const slab, const sall, const x = .{ try a.alloc(u8, ne * ws), try a.alloc(f32, ne * ss / 4), try a.alloc(f32, rows * k) };
        defer a.free(slab);
        defer a.free(sall);
        defer a.free(x);
        var st: u32 = 0x243F6A88 + kind;
        for (slab) |*b| b.* = @truncate(xs32(&st) >> 16);
        for (0..ne) |e| {
            for (sall[e * ss / 4 ..][0..n]) |*v| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt(xs32(&st) % 17));
        }
        for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768)) / 32768.0;
        var descs: [ne]moe.ExpertDesc = undefined;
        for (0..ne) |e| descs[e] = .{ .w_off = @intCast(e * ws), .s_off = @intCast(e * ss), .sin_off = 0, .sout_off = 0 };
        var route = [_]u32{0};
        var jobs = [_]moe.GroupedJob{.{ .expert_id = 0, .count = 1, .token_ids = .{ 0, 0, 0, 0 }, .out_slots = .{ 0, 0, 0, 0 } }};
        const rw = try r.input(slab);
        switch (kind) {
            0 => route[0] = ne,
            1 => descs[0].slab_idx = 2,
            2 => descs[0].w_off = @intCast(slab.len - 4),
            3 => jobs[0].token_ids[0] = rows,
            4 => jobs[0].out_slots[0] = tk,
            else => descs[0].w_off = 1,
        }
        const wview = .{ .buf = rw.buf, .off = rw.off, .len = slab.len };
        const rs, const rd = .{ try r.input(std.mem.sliceAsBytes(sall)), try r.input(std.mem.sliceAsBytes(&descs)) };
        const rr, const rx = .{ try r.input(std.mem.sliceAsBytes(&route)), try r.input(std.mem.sliceAsBytes(x)) };
        const rj = try r.input(std.mem.sliceAsBytes(&jobs));
        const ry, const rp = .{ try r.output(slots * n * 4), try r.output(slots * n * 4) };
        const sentinel = try a.dupe(u8, try r.outputBytes());
        defer a.free(sentinel);
        const args = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = 1, .code = 9, .num_experts = ne };
        const grouped = kind == 3 or kind == 4;
        const sym = if (grouped) (try moe.groupedKernel(2, args)).symbol else "tf_fitq2_moe_gemv_fq3p5_ns_sg1";
        const pipe = try pipeOf(dev, lib, sym);
        defer pipe.deinit();
        const pass = r.begin();
        if (grouped) {
            try moe.encodeGroupedGemv(pass.e, pipe, 2, wview, wview, rs, rd, rj, 1, rx, ry, rp, args);
        } else {
            try moe.encodeGemv(pass.e, pipe, sym, wview, wview, rs, rd, rr, rx, ry, rp, args);
        }
        try r.finish(pass);
        if (!(try r.intact()) or !std.mem.eql(u8, sentinel, try r.outputBytes())) return false;
    }
    return true;
}
fn runGroupedPerSlot(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig, bm: u32) !bool {
    r.reset();
    const n, const k, const ne, const rows, const tk = .{ 256, 256, 2, 1, 2 };
    const slots = rows * tk;
    const wo = @as(usize, @intCast(try v2.payloadBytes(n, k, 9)));
    const ws, const ss = .{ a256(wo), a256(n * 4) };
    const slab, const sall, const x = .{ try a.alloc(u8, ne * ws), try a.alloc(u8, ne * ss), try a.alloc(f32, slots * k) };
    defer a.free(slab);
    defer a.free(sall);
    defer a.free(x);
    var st: u32 = 0x2468ACE1;
    for (slab) |*b| b.* = @truncate(xs32(&st) >> 16);
    var descs: [ne]moe.ExpertDesc = undefined;
    for (0..ne) |e| {
        for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, sall[e * ss ..][0 .. n * 4]))), 0..) |*v, i| v.* = 0.03 + 0.001 * @as(f32, @floatFromInt(i % 19));
        descs[e] = .{ .w_off = @intCast(e * ws), .s_off = @intCast(e * ss), .sin_off = 0, .sout_off = 0 };
    }
    for (x, 0..) |*v, i| {
        const sl = i / k;
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37) % 101)) - 50)) / 32.0 + @as(f32, @floatFromInt(sl + 1)) * 0.25;
    }
    const jobs = [_]moe.GroupedJob{.{ .expert_id = 0, .count = 2, .token_ids = .{ 0, 0, 0, 0 }, .out_slots = .{ 0, 1, 0, 0 } }};
    const wp = try a.alloc(f32, slots * n);
    defer a.free(wp);
    for (0..2) |sl| try epi.refGemv(a, slab[descs[0].w_off..][0..wo], @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, sall[descs[0].s_off..][0 .. n * 4]))), x[sl * k ..][0..k], 9, n, k, 1, wp[sl * n ..][0..n]);
    const rw, const rs, const rd = .{ try r.input(slab), try r.input(sall), try r.input(std.mem.sliceAsBytes(&descs)) };
    const rj, const rx = .{ try r.input(std.mem.sliceAsBytes(&jobs)), try r.input(std.mem.sliceAsBytes(x)) };
    const ry, const rp = .{ try r.output(slots * n * 4), try r.output(slots * n * 4) };
    const args = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = 1, .code = 9, .num_experts = ne, .per_slot_x = 1 };
    const pipe = try pipeOf(dev, lib, (try moe.groupedKernel(bm, args)).symbol);
    defer pipe.deinit();
    const pass = r.begin();
    try moe.encodeGroupedGemv(pass.e, pipe, bm, rw, rw, rs, rd, rj, jobs.len, rx, ry, rp, args);
    try r.finish(pass);
    if (!(try r.intact())) return false;
    const got = r.bytes(ry, slots * n * 4);
    if (std.mem.eql(u8, got[0 .. n * 4], got[n * 4 .. slots * n * 4])) return false;
    return std.mem.eql(u8, std.mem.sliceAsBytes(wp), got);
}
fn runSkippedCombine(a: std.mem.Allocator, dev: M.Device, lib: M.Library, r: *R.Rig, sk: u32) !bool {
    @setFloatMode(.strict);
    r.reset();
    const n, const k, const ne, const rows, const tk = .{ 256, 256, 2, 1, 2 };
    const slots = rows * tk;
    const wo = @as(usize, @intCast(try v2.payloadBytes(n, k, 9)));
    const ws, const ss = .{ a256(wo), a256(n * 4) };
    const slab, const sall, const x = .{ try a.alloc(u8, ne * ws), try a.alloc(u8, ne * ss), try a.alloc(f32, k) };
    defer a.free(slab);
    defer a.free(sall);
    defer a.free(x);
    const sb = try a.alloc(u8, 64);
    defer a.free(sb);
    var st: u32 = 0x13572468 + sk;
    for (slab) |*b| b.* = @truncate(xs32(&st) >> 16);
    for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(xs32(&st) & 0xFFFF)) - 32768)) / 32768.0;
    for (sb) |*b| b.* = @truncate(xs32(&st) >> 16);
    var descs: [ne]moe.ExpertDesc = undefined;
    const sign_bytes = ((n + 31) / 32) * 4;
    for (0..ne) |e| {
        for (@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, sall[e * ss ..][0 .. n * 4]))), 0..) |*v, i| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt((i * 11 + e * 7) % 31));
        descs[e] = .{ .w_off = @intCast(e * ws), .s_off = @intCast(e * ss), .sin_off = 0, .sout_off = @intCast(e * sign_bytes) };
    }
    const route = [_]u32{ 0, ne };
    const wt = [2]f32{ 0.75, 0.0 };
    const skn: usize = @intCast(sk);
    const pslot = try a.alloc(f32, skn * n);
    defer a.free(pslot);
    const ysum = try a.alloc(f32, n);
    defer a.free(ysum);
    const yref = try a.alloc(f32, n);
    defer a.free(yref);
    try epi.refGemv(a, slab[descs[0].w_off..][0..wo], @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, sall[descs[0].s_off..][0 .. n * 4]))), x, 9, n, k, sk, pslot);
    if (sk == 1) {
        @memcpy(yref, pslot[0..n]);
    } else {
        for (0..n) |i| {
            var sum: f32 = 0.0;
            for (0..skn) |j| sum += pslot[j * n + i];
            ysum[i] = sum;
        }
        epi.cpuReduce(ysum, sb, &descs, &[_]u32{0}, n, yref);
    }
    const want = try a.alloc(f32, n);
    defer a.free(want);
    for (0..n) |i| want[i] = @mulAdd(f32, wt[0], yref[i], 0.0);
    const rw, const rs, const rd = .{ try r.input(slab), try r.input(sall), try r.input(std.mem.sliceAsBytes(&descs)) };
    const rr, const rx, const rsb, const rwt = .{ try r.input(std.mem.sliceAsBytes(&route)), try r.input(std.mem.sliceAsBytes(x)), try r.input(sb), try r.input(std.mem.sliceAsBytes(&wt)) };
    const ry, const rp, const rh = .{ try r.output(slots * n * 4), try r.output(slots * skn * n * 4), try r.output(n * 4) };
    const ybytes = r.bytes(ry, slots * n * 4);
    var wi: usize = 0;
    while (wi < slots * n) : (wi += 1) std.mem.writeInt(u32, ybytes[wi * 4 ..][0..4], 0x7FC00000, .little);
    const gargs = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = sk, .code = 9, .num_experts = ne, .out_f32 = 1, .routed_scale = 1.0 };
    const rargs = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = sk, .code = 9, .num_experts = ne, .has_out_signs = 1, .out_f32 = 1 };
    const cargs = moe.GroupedMoeArgs{ .n = n, .k = k, .rows = rows, .top_k = tk, .split_k = sk, .code = 9, .num_experts = ne, .out_f32 = 1, .routed_scale = 1.0 };
    const pg = try pipeOf(dev, lib, "tf_fitq2_moe_gemv_fq3p5_ns_sg1");
    defer pg.deinit();
    const pr = try pipeOf(dev, lib, "tf_fitq2_moe_reduce_sk_rot128");
    defer pr.deinit();
    const pc = try pipeOf(dev, lib, "tf_fitq2_moe_weighted_combine");
    defer pc.deinit();
    const pass = r.begin();
    try moe.encodeGemv(pass.e, pg, "tf_fitq2_moe_gemv_fq3p5_ns_sg1", rw, rw, rs, rd, rr, rx, ry, rp, gargs);
    if (sk > 1) try moe.encodeReduceRot128(pass.e, pr, rp, ry, rsb, rd, rr, ry, rargs);
    try moe.encodeWeightedCombine(pass.e, pc, ry, rwt, rh, cargs);
    try r.finish(pass);
    if (!(try r.intact())) return false;
    if (std.mem.readInt(u32, ybytes[n * 4 ..][0..4], .little) != 0x7FC00000) return false;
    const got = r.bytes(rh, n * 4);
    if (countNf(got, true) != 0) return false;
    return std.mem.eql(u8, std.mem.sliceAsBytes(want), got);
}
pub fn run(a: std.mem.Allocator, dev: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |s| if (std.mem.indexOf(u8, "Metal FITQ2 MOE FITQ2_MOE", s) == null and std.mem.indexOf(u8, s, "fitq") == null) return;
    const lib = try M.Library.fromSource(dev, sources.core_fitq2_moe_gemv, options);
    const lib_rep, const lib_mut = .{ try compileCtl(a, dev, "#define TF_FQ2_MOE_CTL_BAD_REPEAT 1\n"), try compileCtl(a, dev, "#define TF_FQ2_MOE_CTL_MUTATE_IN 1\n") };
    const lib_nf, const lib_f16 = .{ try compileCtl(a, dev, "#define TF_FQ2_MOE_CTL_FLUSH_NF 1\n"), try compileCtl(a, dev, "#define TF_FQ2_MOE_CTL_F16_ACC 1\n") };
    defer for ([_]M.Library{ lib, lib_rep, lib_mut, lib_nf, lib_f16 }) |l| l.deinit();
    var r: R.Rig = .{ .a = a, .device = dev, .queue = queue };
    defer r.deinit();
    var passed: usize, var failed: usize, var caught: usize, var fp64_max: f64, var epi_fp64_max: f64 = .{ 0, 0, 0, 0.0, 0.0 };
    const cases = [_]Cfg{
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1 },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 1792, .k = 1536, .top_k = 2, .sk = 8 },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg2", .code = 9, .n = 256, .k = 256, .sk = 4, .ow = 4, .ox = 4 },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg2", .code = 9, .n = 144, .k = 144, .sk = 1, .out_f32 = false },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg4", .code = 9, .n = 256, .k = 512, .sk = 8, .per_slot_x = true },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_4r_sg1", .code = 9, .n = 1536, .k = 1792, .top_k = 2, .sk = 8 },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_4r_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .ow = 8, .ox = 12 },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_4r_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .cancel = true },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .sub = true },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .nf = true },
        .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .reps = 5 },
        .{ .sym = "tf_fitq2_moe_gemv_fq5_ns_sg2", .code = 12, .n = 256, .k = 256, .sk = 1 },
        .{ .sym = "tf_fitq2_moe_gemv_fq5_ns_sg2", .code = 12, .n = 256, .k = 256, .sk = 4, .ow = 4, .ox = 4 },
        .{ .sym = "tf_fitq2_moe_gemv_fq6_ns_sg2", .code = 14, .n = 256, .k = 256, .sk = 1, .out_f32 = false },
        .{ .sym = "tf_fitq2_moe_gemv_plain8", .code = 15, .n = 256, .k = 512, .sk = 1, .ow = 4, .ox = 12 },
        .{ .sym = "tf_fitq2_moe_gemv_plain8", .code = 15, .n = 256, .k = 512, .sk = 4, .out_f32 = false },
        .{ .sym = "tf_fitq2_moe_gemv_plain8", .code = 15, .n = 256, .k = 512, .sk = 1, .nf = true, .out_f32 = false },
    };
    for (cases) |tc| if (try runCase(a, dev, lib, &r, tc, null, &fp64_max)) {
        passed += 1;
    } else {
        failed += 1;
        std.debug.print("FAIL FITQ2_MOE {s} n={d} k={d} sk={d}\n", .{ tc.sym, tc.n, tc.k, tc.sk });
    };
    if (failed == 0) std.debug.print("PASS exact FITQ2_MOE matrix: {d} cases bit-exact (max_abs=0.0)\n", .{cases.len});
    const f_bi, const y1 = .{ failed, try a.alloc(u8, 256 * 2 * 4) };
    defer a.free(y1);
    var bi_ok = try runCase(a, dev, lib, &r, .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .rows = 1, .top_k = 2, .sk = 1 }, y1, &fp64_max);
    for ([_]usize{ 2, 4, 8 }) |rows| {
        const yr = try a.alloc(u8, rows * 2 * 256 * 4);
        defer a.free(yr);
        bi_ok = bi_ok and (try runCase(a, dev, lib, &r, .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .rows = rows, .top_k = 2, .sk = 1 }, yr, &fp64_max)) and std.mem.eql(u8, y1, yr[0..y1.len]);
    }
    if (bi_ok and (try runGrouped(a, dev, lib, &r, 2, 4)) and (try runGrouped(a, dev, lib, &r, 4, 4))) passed += 1 else failed += 1;
    if (failed == f_bi) std.debug.print("PASS exact FITQ2_MOE batch-invariance & streaming-X grouped BM=2,4\n", .{});
    const f_px = failed;
    if ((try runGroupedPerSlot(a, dev, lib, &r, 2)) and (try runGroupedPerSlot(a, dev, lib, &r, 4))) passed += 1 else failed += 1;
    if (failed == f_px) std.debug.print("PASS exact FITQ2_MOE grouped per_slot_x BM=2,4: same-token distinct slot X bit-exact\n", .{});
    const f_ep = failed;
    if ((try epi.runExact(a, dev, lib, &r, false)) and (try epi.runExact(a, dev, lib, &r, true)) and (try epi.runDomain(a, dev, lib, &r, false, false, &epi_fp64_max)) and (try epi.runDomain(a, dev, lib, &r, false, true, &epi_fp64_max)) and (try epi.runDomain(a, dev, lib, &r, true, false, &epi_fp64_max)) and (try epi.runDomain(a, dev, lib, &r, true, true, &epi_fp64_max)) and (try runRedComb(a, dev, lib, &r))) passed += 1 else failed += 1;
    if (failed == f_ep) std.debug.print("PASS exact FITQ2_MOE epilogues: 0-byte mid clamped_relu2/swiglu + reduce_sk_rot128 + combine\n", .{});
    const f_ss = failed;
    if (try epi.runSingleSplit(a, dev, lib, &r)) passed += 1 else failed += 1;
    if (failed == f_ss) std.debug.print("PASS exact FITQ2_MOE single-split GEMV -> mid epilogues + reduce_sk_rot128 + combine: 0-byte parity\n", .{});
    if (try epi.runEdges(a, dev, &r)) passed += 1 else failed += 1;
    const f_bd = failed;
    if (try runBounds(a, dev, lib, &r)) passed += 1 else failed += 1;
    if (failed == f_bd) std.debug.print("PASS exact FITQ2_MOE bounds: OOB route/slab/w_off/job rejected, sentinels intact\n", .{});
    const f_sk = failed;
    if ((try runSkippedCombine(a, dev, lib, &r, 1)) and (try runSkippedCombine(a, dev, lib, &r, 2))) passed += 1 else failed += 1;
    if (failed == f_sk) std.debug.print("PASS exact FITQ2_MOE skipped-slot combine: zero-weight slot skipped, qNaN Y_dn intact, live slot 0 0-byte parity (sk=1,2)\n", .{});
    if (!try runCase(a, dev, lib_rep, &r, .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .reps = 5, .zero = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2_MOE repeat: red as planted\n", .{});
    }
    if (!try runCase(a, dev, lib_mut, &r, .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1 }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2_MOE immutable-input: red as planted\n", .{});
    }
    if (try checkRawAlias(a, dev, lib, &r)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2_MOE alias: red as planted\n", .{});
    }
    if (!try runCase(a, dev, lib_nf, &r, .{ .sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .nf = true, .out_f32 = false }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2_MOE non-finite: red as planted\n", .{});
    }
    if (!try runCase(a, dev, lib_f16, &r, .{ .sym = "tf_fitq2_moe_gemv_fq3p5_4r_sg1", .code = 9, .n = 256, .k = 256, .sk = 1, .cancel = true }, null, &fp64_max)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2_MOE accumulator: red as planted\n", .{});
    }
    std.debug.print("AUDIT FITQ2_MOE FP64 bound (decoupled): max |y_f32_exact - y_f64_ref| = {e}\n", .{fp64_max});
    std.debug.print("AUDIT FITQ2_MOE epi FP64 bound (decoupled): max |y_f32_gpu - y_f64_cpu| = {e}\n", .{epi_fp64_max});
    std.debug.print("SUMMARY FITQ2_MOE: {d} passed, {d} failed, {d}/5 controls red as planted\n", .{ passed, failed, caught });
    if (failed != 0 or caught != 5) return error.Fitq2MoeContractFailed;
}
