//! Contiguous single-row packed Q5_g32 (5.50 bpw) & Q4_g32 (4.50 bpw) zero-loop multi-SG dense matvec!
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const max_rows = 16;
pub const max_tiles = 32;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Bits = enum(u8) { q4, q5, q4a, q3a };
pub const Batch = struct { n: u32 = 1, xs: i64 = 0, ws: i64 = 0, ss: i64 = 0, ys: i64 = 0 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .bf16, bits: Bits = .q5 };

const WholeArgs = extern struct {
    K: u32,
    N: u32,
    R: u32,
    groups: u32,
    tiles: u32,
    blocks: u32,
    xs: i64,
    ws: i64,
    ss: i64,
    ys: i64,
    h_off: u64,
    hs: i64,
};

const whole_tiers = [_]u32{ 1, 2, 3, 4, 5, 6, 8, 16 };
const Kind = enum(u3) {
    a,
    d,
    e,
    f,
    g,
    h,
    fn columns(k: Kind) u32 {
        return switch (k) {
            .d => 1,
            .e => 2,
            .h => 8,
            else => 4,
        };
    }
    fn split(k: Kind) u32 {
        return switch (k) {
            .f => 4,
            .g, .h => 2,
            else => 1,
        };
    }
};
const kinds = 6;

fn wholeName(comptime pfx: []const u8, comptime ch: u8, comptime t: u32, comptime o: Out) [:0]const u8 {
    return std.fmt.comptimePrint("tf_dsv41_{s}_w{c}_r{d}_{s}", .{ pfx, ch, t, @tagName(o) });
}

const v3_tiers = [_]u32{ 1, 2, 3, 4, 5, 6, 8 };

fn v3Name(comptime pfx: []const u8, comptime t: u32, comptime o: Out) [:0]const u8 {
    return std.fmt.comptimePrint("tf_dsv41_{s}_v3e_r{d}_{s}", .{ pfx, t, @tagName(o) });
}

fn v3Tier(rows: u32) usize {
    for (v3_tiers, 0..) |t, i| if (rows <= t) return i;
    unreachable;
}

pub const Pipelines = struct {
    q4: [kinds][whole_tiers.len][2]mtl.Pipeline,
    q5: [kinds][whole_tiers.len][2]mtl.Pipeline,
    q4a: [kinds][whole_tiers.len][2]mtl.Pipeline,
    v3e: [3][v3_tiers.len][2]mtl.Pipeline,
    v3c_q4a_r2: mtl.Pipeline,
    v6_q4a_r1: mtl.Pipeline,
    v6_q4a_r4: mtl.Pipeline,
    tileh: [3]mtl.Pipeline,
    q4a_w9_c4n2_r2: mtl.Pipeline,
    q4a_w9_c4n2_r3: mtl.Pipeline,
    q4a_v3f_g_r2: mtl.Pipeline,
    q4a_v3f_g_r3: mtl.Pipeline,
    q4a_v3f_a_r4: mtl.Pipeline,
    q4a_v3f_c4n4_r4: mtl.Pipeline,
    q5_v3f_a_r4: mtl.Pipeline,
    q4a_skf_h_r1: mtl.Pipeline,
    q4a_skf_e_r1: mtl.Pipeline,
    q4a_skf_g_r2: mtl.Pipeline,
    q4a_skf_h_r3: mtl.Pipeline,
    q4a_skf_h_r4: mtl.Pipeline,
    q5_skf_c4n2_r1: mtl.Pipeline,
    q5_skf_g_r2: mtl.Pipeline,
    q5_skf_d_r2: mtl.Pipeline,
    q3a_v3e: [v3_tiers.len]mtl.Pipeline,
    q4a_woa_actq: [4]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.q4_rows, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        inline for (.{ 'a', 'd', 'e', 'f', 'g', 'h' }, 0..) |ch, i| {
            inline for (whole_tiers, 0..) |t, j| {
                inline for (.{ Out.f32, Out.bf16 }, 0..) |o, k| {
                    p.q4[i][j][k] = try mtl.Pipeline.init(device, lib, wholeName("q4", ch, t, o), false);
                    p.q5[i][j][k] = try mtl.Pipeline.init(device, lib, wholeName("q5", ch, t, o), false);
                    p.q4a[i][j][k] = try mtl.Pipeline.init(device, lib, wholeName("q4a", ch, t, o), false);
                }
            }
        }
        inline for (.{ "q4", "q5", "q4a" }, 0..) |pfx, bi| {
            inline for (v3_tiers, 0..) |t, j| {
                inline for (.{ Out.f32, Out.bf16 }, 0..) |o, k| {
                    p.v3e[bi][j][k] = try mtl.Pipeline.init(device, lib, v3Name(pfx, t, o), false);
                }
            }
        }
        p.v3c_q4a_r2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v3c_r2_bf16", false);
        p.v6_q4a_r1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v6nb4_r1_bf16", false);
        p.v6_q4a_r4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v6nb4_r4_bf16", false);
        p.tileh[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4_tileh_bf16", false);
        p.tileh[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_q5_tileh_bf16", false);
        p.tileh[2] = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_tileh_bf16", false);
        p.q4a_w9_c4n2_r2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_w9_c4n2_r2_bf16", false);
        p.q4a_w9_c4n2_r3 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_w9_c4n2_r3_bf16", false);
        p.q4a_v3f_g_r2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v3f_g_r2_bf16", false);
        p.q4a_v3f_g_r3 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v3f_g_r3_bf16", false);
        p.q4a_v3f_a_r4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v3f_a_r4_bf16", false);
        p.q4a_v3f_c4n4_r4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_v3f_c4n4_r4_bf16", false);
        p.q5_v3f_a_r4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q5_v3f_a_r4_bf16", false);
        p.q4a_skf_h_r1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_skf_h_r1_bf16", false);
        p.q4a_skf_e_r1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_skf_e_r1_bf16", false);
        p.q4a_skf_g_r2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_skf_g_r2_bf16", false);
        p.q4a_skf_h_r3 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_skf_h_r3_bf16", false);
        p.q4a_skf_h_r4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q4a_skf_h_r4_bf16", false);
        p.q5_skf_c4n2_r1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q5_skf_c4n2_r1_bf16", false);
        p.q5_skf_g_r2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q5_skf_g_r2_bf16", false);
        p.q5_skf_d_r2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_q5_skf_d_r2_bf16", false);
        inline for (v3_tiers, 0..) |t, j| {
            p.q3a_v3e[j] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_dsv41_q4a64_v3f_r{d}_f32", .{t}), false);
        }
        inline for (.{ 1, 2, 3, 4 }, 0..) |r, j| {
            p.q4a_woa_actq[j] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_dsv41_q4a_woa_actq_r{d}", .{r}), false);
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.q4) |sp| for (sp) |t| for (t) |x| x.deinit();
        for (p.q5) |sp| for (sp) |t| for (t) |x| x.deinit();
        for (p.q4a) |sp| for (sp) |t| for (t) |x| x.deinit();
        for (p.v3e) |sp| for (sp) |t| for (t) |x| x.deinit();
        p.v3c_q4a_r2.deinit();
        p.v6_q4a_r1.deinit();
        p.v6_q4a_r4.deinit();
        for (p.tileh) |x| x.deinit();
        p.q4a_w9_c4n2_r2.deinit();
        p.q4a_w9_c4n2_r3.deinit();
        p.q4a_v3f_g_r2.deinit();
        p.q4a_v3f_g_r3.deinit();
        p.q4a_v3f_a_r4.deinit();
        p.q4a_v3f_c4n4_r4.deinit();
        p.q5_v3f_a_r4.deinit();
        p.q4a_skf_h_r1.deinit();
        p.q4a_skf_e_r1.deinit();
        p.q4a_skf_g_r2.deinit();
        p.q4a_skf_h_r3.deinit();
        p.q4a_skf_h_r4.deinit();
        p.q5_skf_c4n2_r1.deinit();
        p.q5_skf_g_r2.deinit();
        p.q5_skf_d_r2.deinit();
        for (p.q3a_v3e) |x| x.deinit();
        for (p.q4a_woa_actq) |x| x.deinit();
    }
};

fn wholeTier(rows: u32) usize {
    for (whole_tiers, 0..) |t, i| if (rows <= t) return i;
    unreachable;
}

fn tilesOf(k: u32, split: u32) u32 {
    const per: u32 = 32 / split;
    return (k / 32 + per - 1) / per;
}

fn kindFor(c: Call, launches: u32) Kind {
    const split4_ok = tilesOf(c.k, 4) <= max_tiles;
    const split2_ok = tilesOf(c.k, 2) <= max_tiles;
    if (!split4_ok) return .a;
    if (c.rows == 1) return if (c.k >= 5120 and c.k % 1024 == 0 and c.n * launches >= 2048) .e else .f;
    if (c.rows <= 6 and c.n * launches >= 2048) {
        if (c.k % 1024 == 0) return .e;
        if (split2_ok) return .g;
    }
    return .f;
}

pub fn rowBytes(bits: Bits, k: usize) usize {
    const sb = (k / 32 + 7) / 8;
    const sb_bytes: usize = switch (bits) {
        .q5 => 176,
        .q4a => 160,
        .q4 => 144,
        .q3a => 144,
    };
    return sb * sb_bytes;
}

/// Fused Q4a wo_a, act_quant and the [G][R][ol] to [R][G][ol] transpose straight into `out` (s.ob).
pub fn encodeWoAActq(p: *const Pipelines, e: mtl.ComputeEncoder, in: Ref, q: Ref, s: Ref, out: Ref, call: Call, b: Batch) !void {
    if (call.bits != .q4a or call.rows == 0 or call.rows > 4 or call.n % 32 != 0 or call.k % 32 != 0) return error.BadQ4Shape;
    const rb = rowBytes(.q4a, call.k);
    const args = WholeArgs{
        .K = call.k,
        .N = call.n,
        .R = call.rows,
        .groups = call.k / 32,
        .tiles = 4,
        .blocks = call.n / 32,
        .xs = b.xs,
        .ws = b.ws,
        .ss = b.ss,
        .ys = b.ys,
        .h_off = @intCast(rb),
        .hs = @intCast(b.n),
    };
    e.setPipeline(p.q4a_woa_actq[call.rows - 1]);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(q.buf, q.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(256, 1, 1));
}

pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, in: Ref, q: Ref, s: Ref, out: Ref, call: Call, b: Batch) !void {
    if (call.k == 0 or call.k % 32 != 0 or call.n == 0 or call.rows == 0 or call.rows > max_rows) return error.BadQ4Shape;
    if (b.n == 0) return error.BadQ4Shape;
    const rb = rowBytes(call.bits, call.k);
    const bi: usize = @backingInt(call.bits);
    const groups = call.k / 32;

    // 1. LM head (N >= 65536, f32 out, M=1..8): V3e streaming half4 K-loop (Q3a/Q4a/Q5)
    if (call.out == .f32 and call.n >= 65536 and call.n % 8 == 0 and call.rows <= 8) {
        const args = WholeArgs{
            .K = call.k,
            .N = call.n,
            .R = call.rows,
            .groups = groups,
            .tiles = 4,
            .blocks = (call.n + 7) / 8,
            .xs = b.xs,
            .ws = b.ws,
            .ss = b.ss,
            .ys = b.ys,
            .h_off = @intCast(rb),
            .hs = 0,
        };
        e.setPipeline(if (call.bits == .q3a) p.q3a_v3e[v3Tier(call.rows)] else p.v3e[bi][v3Tier(call.rows)][0]);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(q.buf, q.off, 1);
        e.setBuffer(s.buf, s.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    if (call.bits == .q3a) return error.BadQ4Shape;

    // 2. M=1..4 FP32 kernels (no bfloat to half conversion)
    if (call.out == .bf16 and call.bits == .q4a and call.rows <= 4 and call.n * b.n >= 2048) {
        // 2a. wq_b (K=1280, N=32768)
        if (call.k == 1280 and call.n % 64 == 0) {
            if (call.rows == 1) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = 1, .groups = groups, .tiles = 4, .blocks = call.n / 8, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(p.q4a_skf_h_r1);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
                return;
            } else if (call.rows == 2 or call.rows == 3) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = call.rows, .groups = groups, .tiles = 5, .blocks = call.n / 8, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(if (call.rows == 2) p.q4a_w9_c4n2_r2 else p.q4a_w9_c4n2_r3);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(160, 1, 1));
                return;
            } else if (call.rows == 4) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = 4, .groups = groups, .tiles = 4, .blocks = (call.n + 63) / 64, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(p.q4a_v3f_c4n4_r4);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        // 2b. wo_a (K=4096, N=1024, b.n=8)
        if (call.k == 4096 and call.n % 8 == 0 and b.n >= 4) {
            if (call.rows == 1) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = 1, .groups = groups, .tiles = 4, .blocks = call.n / 2, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(p.q4a_skf_e_r1);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
                return;
            } else if (call.rows == 2) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = 2, .groups = groups, .tiles = 4, .blocks = call.n / 4, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(p.q4a_skf_g_r2);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
                return;
            } else {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = call.rows, .groups = groups, .tiles = 2, .blocks = call.n / 8, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(if (call.rows == 3) p.q4a_skf_h_r3 else p.q4a_skf_h_r4);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(64, 1, 1));
                return;
            }
        }
        // 2c. wo_b (K=8192, N=5120)
        if (call.k >= 8192 and call.n % 16 == 0) {
            if (call.rows == 2 or call.rows == 3) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = call.rows, .groups = groups, .tiles = 4, .blocks = (call.n + 15) / 16, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(if (call.rows == 2) p.q4a_v3f_g_r2 else p.q4a_v3f_g_r3);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
                return;
            } else if (call.rows == 4) {
                const args = WholeArgs{ .K = call.k, .N = call.n, .R = 4, .groups = groups, .tiles = 4, .blocks = (call.n + 15) / 16, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
                e.setPipeline(p.q4a_v3f_a_r4);
                e.setBuffer(in.buf, in.off, 0);
                e.setBuffer(q.buf, q.off, 1);
                e.setBuffer(s.buf, s.off, 2);
                e.setBuffer(out.buf, out.off, 3);
                e.setValue(args, 4);
                e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
    }
    // 2d. shared_gu Q5 M=4 (v3f_a4 -4.2us/L!) and shared_dn Q5 M=1 (skf_c4n2 -5.6us/L!)
    if (call.out == .bf16 and call.bits == .q5 and call.n * b.n >= 2048) {
        if (call.rows == 4 and call.k >= 4096 and call.n % 16 == 0) {
            const args = WholeArgs{ .K = call.k, .N = call.n, .R = 4, .groups = groups, .tiles = 4, .blocks = (call.n + 15) / 16, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
            e.setPipeline(p.q5_v3f_a_r4);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(q.buf, q.off, 1);
            e.setBuffer(s.buf, s.off, 2);
            e.setBuffer(out.buf, out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (call.rows == 1 and call.k == 2304 and call.n % 8 == 0) {
            const args = WholeArgs{ .K = call.k, .N = call.n, .R = 1, .groups = groups, .tiles = 4, .blocks = call.n / 8, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
            e.setPipeline(p.q5_skf_c4n2_r1);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(q.buf, q.off, 1);
            e.setBuffer(s.buf, s.off, 2);
            e.setBuffer(out.buf, out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
            return;
        }
    }
    // 2e. Small Q5 dense M=2 (wq_a 5120x1280 skf_g4 -3.1us/L, wkv 5120x512 skf_d4 -2.6us/L!)
    if (call.out == .bf16 and call.bits == .q5 and call.rows == 2 and call.k == 5120 and b.n == 1) {
        if (call.n == 1280) {
            const args = WholeArgs{ .K = call.k, .N = call.n, .R = 2, .groups = groups, .tiles = 4, .blocks = call.n / 4, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
            e.setPipeline(p.q5_skf_g_r2);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(q.buf, q.off, 1);
            e.setBuffer(s.buf, s.off, 2);
            e.setBuffer(out.buf, out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
            return;
        } else if (call.n == 512) {
            const args = WholeArgs{ .K = call.k, .N = call.n, .R = 2, .groups = groups, .tiles = 4, .blocks = call.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .h_off = @intCast(rb), .hs = 0 };
            e.setPipeline(p.q5_skf_d_r2);
            e.setBuffer(in.buf, in.off, 0);
            e.setBuffer(q.buf, q.off, 1);
            e.setBuffer(s.buf, s.off, 2);
            e.setBuffer(out.buf, out.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(128, 1, 1));
            return;
        }
    }
    // 4. M=5..8 large dense (wq_b/wo_a/wo_b at M=5..8, shared at M=7..8): qh_j2_8 direct-reg-X MMA!
    if (call.out == .bf16 and call.rows >= 5 and call.rows <= 8 and call.n % 16 == 0 and call.n * b.n >= 2048 and
        (call.bits == .q4a or call.rows >= 7))
    {
        const sgs: u32 = @min(8, groups);
        const per: u32 = (groups + sgs - 1) / sgs;
        const args = WholeArgs{
            .K = call.k,
            .N = call.n,
            .R = call.rows,
            .groups = groups,
            .tiles = sgs,
            .blocks = per,
            .xs = b.xs,
            .ws = b.ws,
            .ss = b.ss,
            .ys = b.ys,
            .h_off = @intCast(rb),
            .hs = 0,
        };
        e.setPipeline(p.tileh[bi]);
        e.setBuffer(in.buf, in.off, 0);
        e.setBuffer(q.buf, q.off, 1);
        e.setBuffer(s.buf, s.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of((call.n + 15) / 16, b.n, 1), mtl.Size.of(32 * sgs, 1, 1));
        return;
    }

    const kind = kindFor(call, b.n);
    const tiles = tilesOf(call.k, kind.split());
    const cols = kind.columns();
    if (tiles > max_tiles or call.n % cols != 0) return error.BadQ4Shape;
    const args = WholeArgs{
        .K = call.k,
        .N = call.n,
        .R = call.rows,
        .groups = call.k / 32,
        .tiles = tiles,
        .blocks = call.n / cols,
        .xs = b.xs,
        .ws = b.ws,
        .ss = b.ss,
        .ys = b.ys,
        .h_off = @intCast(rb),
        .hs = 0,
    };
    const fam = switch (call.bits) {
        .q5 => &p.q5,
        .q4a => &p.q4a,
        .q4 => &p.q4,
        .q3a => unreachable,
    };
    e.setPipeline(fam[@backingInt(kind)][wholeTier(call.rows)][@backingInt(call.out)]);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(q.buf, q.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(args.blocks, b.n, 1), mtl.Size.of(32 * tiles, 1, 1));
}

const quant = @import("q4_quant.zig");
pub const Layout = quant.Layout;
pub const layout = quant.layout;
pub const quantizeFp8 = quant.quantizeFp8;
pub const quantizeBf16 = quant.quantizeBf16;
