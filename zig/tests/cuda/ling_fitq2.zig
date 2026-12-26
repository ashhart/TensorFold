//! GPU parity and row-invariance check for Ling-3.3 FITQ 2.0 routed MoE (fq2p5 + plain8 + limit=10, TP=1 & TP=2).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ling = @import("ling_cuda");
const check = @import("check.zig");

const fq2 = core.fitq.v2;
const codes = fq2.codes;
const fitq2 = ling.fitq2;
const proj = ling.weights.proj;

fn bfToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn rbf(x: f32) f32 {
    return bfToF32(proj.toBf16(x));
}

fn fillSignBits(rng: *std.Random.DefaultPrng, out: []u8, n: usize) void {
    const nw = (n + 31) / 32;
    for (0..nw) |wi| {
        var v = rng.random().int(u32);
        if (wi + 1 == nw and (n % 32) != 0) v &= (@as(u32, 1) << @intCast(n % 32)) - 1;
        std.mem.writeInt(u32, out[wi * 4 ..][0..4], v, .little);
    }
}

fn fillSrow(rng: *std.Random.DefaultPrng, out: []u8, n: usize, scale: f32) void {
    for (0..n) |i| {
        const v: f32 = scale * (0.5 + rng.random().float(f32));
        std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
    }
}

fn fillStreams(rng: *std.Random.DefaultPrng, out: []u8) void {
    rng.random().bytes(out);
}

const SynthProj = struct {
    code_opt: ?codes.Code, // null = plain8
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    unit: f32,
    w_bytes: []u8,
    s_bytes: []u8,
    os_bytes: []u8,
    w_orig: []f32, // FP64-unrotated original basis [n, k]
};

fn makeSynthProj(gpa: std.mem.Allocator, rng: *std.Random.DefaultPrng, code_opt: ?codes.Code, n: usize, k: usize, rot_in: usize, rot_out: usize, sign_in: []const u8) !SynthProj {
    const w_len: usize = if (code_opt) |c| (k / 16) * (n / 16) * @as(usize, c.spec().W) * 4 else n * k;
    const w_bytes = try gpa.alloc(u8, w_len);
    fillStreams(rng, w_bytes);
    const s_bytes = try gpa.alloc(u8, n * 4);
    const base_sc: f32 = if (code_opt != null) 0.04 else 0.0005;
    fillSrow(rng, s_bytes, n, base_sc);
    const os_len: usize = if (rot_out > 1) ((n + 31) / 32) * 4 else 0;
    const os_bytes = try gpa.alloc(u8, os_len);
    if (rot_out > 1) fillSignBits(rng, os_bytes, n);
    const unit: f32 = if (code_opt) |c| c.spec().unit32() else 1.0;

    const w_orig = try gpa.alloc(f32, n * k);
    const scratch = try gpa.alloc(f64, n * k);
    defer gpa.free(scratch);
    codes.decodeMatrixOriginal(code_opt, w_bytes, s_bytes, sign_in, os_bytes, n, k, rot_in, rot_out, unit, w_orig, scratch);
    return .{ .code_opt = code_opt, .n = n, .k = k, .rot_in = rot_in, .rot_out = rot_out, .unit = unit, .w_bytes = w_bytes, .s_bytes = s_bytes, .os_bytes = os_bytes, .w_orig = w_orig };
}

fn freeSynthProj(gpa: std.mem.Allocator, p: SynthProj) void {
    gpa.free(p.w_bytes);
    gpa.free(p.s_bytes);
    gpa.free(p.os_bytes);
    gpa.free(p.w_orig);
}

fn matvecF64(w: []const f32, x: []const f32, n: usize, k: usize, out: []f32) void {
    for (0..n) |r| {
        var acc: f64 = 0.0;
        const row = w[r * k ..][0..k];
        for (0..k) |c| acc += @as(f64, row[c]) * @as(f64, x[c]);
        out[r] = @floatCast(acc);
    }
}

fn runCase(gpu: check.Gpu, m: *const ling.graph.Modules, s: cuda.Stream, label: []const u8, pure_c7: bool, limit: f32, rot_in: usize, rot_out: usize) !void {
    const gpa = gpu.gpa;
    const H: usize = 256;
    const I: usize = 256;
    const E: usize = 8;
    const topk: usize = 4;
    const slots: usize = topk + 1;
    const max_rows: usize = 32;

    var rng = std.Random.DefaultPrng.init(if (pure_c7) 0xF1702001 else 0xF1702002);
    const gu_si = try gpa.alloc(u8, if (rot_in > 1) ((H + 31) / 32) * 4 else 0);
    defer gpa.free(gu_si);
    const dn_si = try gpa.alloc(u8, if (rot_in > 1) ((I + 31) / 32) * 4 else 0);
    defer gpa.free(dn_si);
    if (rot_in > 1) {
        fillSignBits(&rng, gu_si, H);
        fillSignBits(&rng, dn_si, I);
    }

    var gates: [E]SynthProj = undefined;
    var ups: [E]SynthProj = undefined;
    var downs: [E]SynthProj = undefined;
    for (0..E) |e| {
        const cg: ?codes.Code = if (pure_c7) .fq2p5 else if (e == 1) null else if (e == 5) .fq4 else .fq2p5;
        const cu: ?codes.Code = if (pure_c7) .fq2p5 else if (e == 1) null else .fq2p5;
        const cd: ?codes.Code = if (pure_c7) .fq2p5 else if (e == 2 or e == 6) null else .fq2p5;
        gates[e] = try makeSynthProj(gpa, &rng, cg, I, H, rot_in, rot_out, gu_si);
        ups[e] = try makeSynthProj(gpa, &rng, cu, I, H, rot_in, rot_out, gu_si);
        downs[e] = try makeSynthProj(gpa, &rng, cd, H, I, rot_in, rot_out, dn_si);
    }
    defer for (0..E) |e| {
        freeSynthProj(gpa, gates[e]);
        freeSynthProj(gpa, ups[e]);
        freeSynthProj(gpa, downs[e]);
    };

    // Build GPU store for TP=1 (all E experts) and TP=2 (rank 0: [0..E/2), rank 1: [E/2..E)).
    var store = proj.Store{ .gpa = gpa, .d = gpu.d };
    defer store.deinit();
    const gu_si_dev: u64 = if (rot_in > 1) try store.keep(gu_si, "gu_si") else 0;
    const dn_si_dev: u64 = if (rot_in > 1) try store.keep(dn_si, "dn_si") else 0;

    var all_descs: [E]fitq2.ExpertDesc = undefined;
    for (0..E) |e| {
        const gw = try store.keep(gates[e].w_bytes, "gw");
        const gs = try store.keep(gates[e].s_bytes, "gs");
        const gos: u64 = if (gates[e].os_bytes.len > 0) try store.keep(gates[e].os_bytes, "gos") else 0;
        const uw = try store.keep(ups[e].w_bytes, "uw");
        const us = try store.keep(ups[e].s_bytes, "us");
        const uos: u64 = if (ups[e].os_bytes.len > 0) try store.keep(ups[e].os_bytes, "uos") else 0;
        const dw = try store.keep(downs[e].w_bytes, "dw");
        const ds = try store.keep(downs[e].s_bytes, "ds");
        const dos: u64 = if (downs[e].os_bytes.len > 0) try store.keep(downs[e].os_bytes, "dos") else 0;
        const cg: u32 = if (gates[e].code_opt) |c| @intCast(@backingInt(c)) else 15;
        const cu: u32 = if (ups[e].code_opt) |c| @intCast(@backingInt(c)) else 15;
        const cd: u32 = if (downs[e].code_opt) |c| @intCast(@backingInt(c)) else 15;
        const rl: u32 = @as(u32, @ctz(@as(u32, @intCast(rot_out)))) |
            (@as(u32, @ctz(@as(u32, @intCast(rot_out)))) << 8) |
            (@as(u32, @ctz(@as(u32, @intCast(rot_in)))) << 16) |
            (@as(u32, @ctz(@as(u32, @intCast(rot_out)))) << 24);
        all_descs[e] = .{
            .gate_w = gw,
            .gate_s = gs,
            .gate_os = gos,
            .up_w = uw,
            .up_s = us,
            .up_os = uos,
            .down_w = dw,
            .down_s = ds,
            .down_os = dos,
            .unit_g = gates[e].unit,
            .unit_u = ups[e].unit,
            .unit_d = downs[e].unit,
            .codes_g_u_d = cg | (cu << 8) | (cd << 16),
            .rot_log2 = rl,
        };
    }
    const descs_tp1 = try store.keep(std.mem.sliceAsBytes(&all_descs), "descs_tp1");
    const descs_r0 = try store.keep(std.mem.sliceAsBytes(all_descs[0 .. E / 2]), "descs_r0");
    const descs_r1 = try store.keep(std.mem.sliceAsBytes(all_descs[E / 2 .. E]), "descs_r1");

    // Host inputs x [max_rows][H], pick [max_rows][slots], wts [max_rows][slots], shared [max_rows][H].
    const x_bf = try gpa.alloc(u16, max_rows * H);
    defer gpa.free(x_bf);
    const x_f32 = try gpa.alloc(f32, max_rows * H);
    defer gpa.free(x_f32);
    for (x_bf, x_f32) |*xb, *xf| {
        const v = (rng.random().float(f32) * 2.0 - 1.0) * 1.5;
        xb.* = proj.toBf16(v);
        xf.* = bfToF32(xb.*);
    }
    const sh_bf = try gpa.alloc(u16, max_rows * H);
    defer gpa.free(sh_bf);
    for (sh_bf) |*sb| sb.* = proj.toBf16((rng.random().float(f32) * 2.0 - 1.0) * 0.25);

    const picks = try gpa.alloc(i32, max_rows * slots);
    defer gpa.free(picks);
    const wts = try gpa.alloc(f32, max_rows * slots);
    defer gpa.free(wts);
    for (0..max_rows) |r| {
        var used: [E]bool = @splat(false);
        for (0..topk) |k| {
            var e = rng.random().uintLessThan(usize, E);
            while (used[e]) e = (e + 1) % E;
            used[e] = true;
            picks[r * slots + k] = @intCast(e);
            wts[r * slots + k] = 0.2 + 0.6 * rng.random().float(f32);
        }
        picks[r * slots + topk] = @intCast(E);
        wts[r * slots + topk] = 0;
    }

    // FP64 reference per row.
    const ref = try gpa.alloc(f32, max_rows * H);
    defer gpa.free(ref);
    const gv = try gpa.alloc(f32, I);
    defer gpa.free(gv);
    const uv = try gpa.alloc(f32, I);
    defer gpa.free(uv);
    const av = try gpa.alloc(f32, I);
    defer gpa.free(av);
    const dv = try gpa.alloc(f32, H);
    defer gpa.free(dv);
    for (0..max_rows) |r| {
        var acc: [H]f32 = @splat(0);
        for (0..topk) |k| {
            const e: usize = @intCast(picks[r * slots + k]);
            const wt = wts[r * slots + k];
            matvecF64(gates[e].w_orig, x_f32[r * H ..][0..H], I, H, gv);
            matvecF64(ups[e].w_orig, x_f32[r * H ..][0..H], I, H, uv);
            for (0..I) |j| {
                const g = rbf(gv[j]);
                var u = rbf(uv[j]);
                var si = rbf(g / (1.0 + @exp(-g)));
                if (limit > 0) {
                    si = @min(si, limit);
                    u = std.math.clamp(u, -limit, limit);
                }
                av[j] = rbf(si * u);
            }
            matvecF64(downs[e].w_orig, av, H, I, dv);
            for (0..H) |c| acc[c] += rbf(dv[c]) * wt;
        }
        for (0..H) |c| ref[r * H + c] = rbf(rbf(acc[c]) + bfToF32(sh_bf[r * H + c]));
    }

    // Device scratch & IO buffers.
    const x_dev = try store.keep(std.mem.sliceAsBytes(x_bf), "x");
    const sh_dev = try store.keep(std.mem.sliceAsBytes(sh_bf), "sh");
    const pick_dev = try store.keep(std.mem.sliceAsBytes(picks), "pick");
    const wts_dev = try store.keep(std.mem.sliceAsBytes(wts), "wts");
    const ey_dev = try store.alloc(max_rows * slots * H * 2, "ey");
    const out_dev = try store.alloc(max_rows * H * 2, "out");
    const out_idx = store.buffers.items.len - 1;
    const out_r1_dev = try store.alloc(max_rows * H * 2, "out_r1");
    const out_r1_idx = store.buffers.items.len - 1;

    const sc_sz = fitq2.scratchSizes(max_rows, topk, E, H, I);
    var sc_ptrs: [6]u64 = undefined;
    for (sc_sz, 0..) |sz, i| sc_ptrs[i] = try store.alloc(sz, "sc");
    const sc: fitq2.Scratch = .{
        .xrot = sc_ptrs[0],
        .part_gu = sc_ptrs[1],
        .act_rot = sc_ptrs[2],
        .part_dn = sc_ptrs[3],
        .jobs = sc_ptrs[4],
        .pairs = sc_ptrs[5],
        .max_rows = max_rows,
        .max_pairs = max_rows * topk,
        .max_active = @min(max_rows * topk, E),
    };
    const o: ling.graph.Ops = .{ .m = m, .s = s, .prompt = false, .part = 0 };

    const lay_tp1: fitq2.Layer = .{
        .experts_dev = descs_tp1,
        .gu_sign_in = gu_si_dev,
        .dn_sign_in = dn_si_dev,
        .rot_in_gu = @intCast(rot_in),
        .rot_out_max_gu = @intCast(rot_out),
        .rot_in_dn = @intCast(rot_in),
        .rot_out_max_dn = @intCast(rot_out),
        .e_lo = 0,
        .local_experts = E,
        .total_experts = E,
        .inter = I,
        .hidden = H,
        .limit = limit,
        .gu_pure_c7 = pure_c7,
        .dn_pure_c7 = pure_c7,
    };

    const got1 = try gpa.alloc(u16, H);
    defer gpa.free(got1);
    const got4 = try gpa.alloc(u16, 4 * H);
    defer gpa.free(got4);
    const got32 = try gpa.alloc(u16, max_rows * H);
    defer gpa.free(got32);

    try fitq2.forward(o, lay_tp1, sc, x_dev, pick_dev, wts_dev, ey_dev, sh_dev, out_dev, 1, topk, slots);
    try s.synchronize();
    try store.buffers.items[out_idx].download(0, std.mem.sliceAsBytes(got1));

    try fitq2.forward(o, lay_tp1, sc, x_dev, pick_dev, wts_dev, ey_dev, sh_dev, out_dev, 4, topk, slots);
    try s.synchronize();
    try store.buffers.items[out_idx].download(0, std.mem.sliceAsBytes(got4));

    try fitq2.forward(o, lay_tp1, sc, x_dev, pick_dev, wts_dev, ey_dev, sh_dev, out_dev, max_rows, topk, slots);
    try s.synchronize();
    try store.buffers.items[out_idx].download(0, std.mem.sliceAsBytes(got32));

    // Assert bit-exact row invariance across rows=1, rows=4, rows=32.
    if (!std.mem.eql(u16, got1, got4[0..H]) or !std.mem.eql(u16, got4, got32[0 .. 4 * H])) {
        return error.RowInvarianceFailed;
    }

    // Check cosine & relative L2 vs FP64 reference.
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var diff2: f64 = 0;
    for (0..max_rows * H) |i| {
        const a: f64 = bfToF32(got32[i]);
        const b: f64 = ref[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        diff2 += (a - b) * (a - b);
    }
    const cos_tp1 = dot / (@sqrt(na) * @sqrt(nb));
    const rel_tp1 = @sqrt(diff2 / nb);
    if (cos_tp1 < 0.9999 or rel_tp1 > 0.01) return error.Fitq2ParityFailed;

    // TP=2 expert-partitioned check: rank 0 [0..E/2) (+ sh) + rank 1 [E/2..E) (+ 0) == TP=1.
    var lay_r0 = lay_tp1;
    lay_r0.experts_dev = descs_r0;
    lay_r0.e_lo = 0;
    lay_r0.local_experts = E / 2;
    var lay_r1 = lay_tp1;
    lay_r1.experts_dev = descs_r1;
    lay_r1.e_lo = E / 2;
    lay_r1.local_experts = E / 2;

    try fitq2.forward(o, lay_r0, sc, x_dev, pick_dev, wts_dev, ey_dev, sh_dev, out_dev, max_rows, topk, slots);
    try fitq2.forward(o, lay_r1, sc, x_dev, pick_dev, wts_dev, ey_dev, 0, out_r1_dev, max_rows, topk, slots);
    try s.synchronize();
    const r0_h = try gpa.alloc(u16, max_rows * H);
    defer gpa.free(r0_h);
    const r1_h = try gpa.alloc(u16, max_rows * H);
    defer gpa.free(r1_h);
    try store.buffers.items[out_idx].download(0, std.mem.sliceAsBytes(r0_h));
    try store.buffers.items[out_r1_idx].download(0, std.mem.sliceAsBytes(r1_h));

    var dot2: f64 = 0;
    var na2: f64 = 0;
    var nb2: f64 = 0;
    for (0..max_rows * H) |i| {
        const a: f64 = rbf(bfToF32(r0_h[i]) + bfToF32(r1_h[i]));
        const b: f64 = ref[i];
        dot2 += a * b;
        na2 += a * a;
        nb2 += b * b;
    }
    const cos_tp2 = dot2 / (@sqrt(na2) * @sqrt(nb2));
    if (cos_tp2 < 0.9999) return error.Fitq2Tp2ParityFailed;
    std.debug.print("RESULT ling-fitq2 {s}: tp1_cos={d:.6} rel_l2={d:.5} tp2_cos={d:.6} row_inv(1=4=32)=true\n", .{ label, cos_tp1, rel_tp1, cos_tp2 });
}

pub fn run(gpu: check.Gpu) !void {
    var m = try ling.graph.Modules.load(gpu.d, gpu.ctx);
    defer m.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    try runCase(gpu, &m, s, "pure_fq2p5_rot128_unclamped", true, 0.0, 128, 128);
    try runCase(gpu, &m, s, "mixed_fq2p5_plain8_fq4_rot128_limit10", false, 10.0, 128, 128);
    try runCase(gpu, &m, s, "mixed_unrotated_limit10", false, 10.0, 1, 1);
    check.pass("ling-fitq2: FITQ 2.0 routed MoE (fq2p5/plain8/fq4, rot128/unrot, limit=0/10) matches FP64 at TP=1 and TP=2", .{});
}
