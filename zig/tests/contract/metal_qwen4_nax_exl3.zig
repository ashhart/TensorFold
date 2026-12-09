//! Contract suite for Qwen4 Metal 4 EXL3 MoE NAX (4/2.5 bpw) and vectorized 2.5 bpw decode GEMV + red controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
const ExpertDesc = extern struct {
    trellis: u64,
    su: u64 = 0,
    sv: u64 = 0,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32 = 8,
    codebook: u32 = 2,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    reserved: u32 = 1,
};

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const Exl3Mode = enum { nax_p32_4bpw, nax_p32_2p5bpw, nax_m1_2p5bpw, gemv_2p5bpw };
const Exl3Control = enum { production, bad_fp16_sums, bad_2p5bpw_gemv };
const p32_shapes = [_]spec.Shape{.{ .rows = 32, .n = 128, .k = 512 }};
const r1_shapes = [_]spec.Shape{.{ .rows = 1, .n = 128, .k = 512 }};

fn mul1Half(pat: u16) f16 {
    const x: u32 = @as(u32, pat) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const s: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1EEE))));
    const b: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xC931))));
    return @floatCast(@mulAdd(f32, @floatFromInt(h), s, b));
}

fn mappedState(tile: []const u8, halves: u32, i: u32, cc: u32) u16 {
    const ring: u32 = 128 * halves;
    const m: u32 = (i & 7) >> 1;
    const n_sub: u32 = (i & 1) + 2 * ((i >> 3) & 1);
    const p: u32 = (4 * (cc & 7) + m) * 8 + 4 * (cc >> 3) + n_sub;
    const end: u32 = ((p + 1) * halves) >> 1;
    const start: u32 = (end + ring - 16) % ring;
    const wi: u32 = start >> 5;
    const off: u5 = @intCast(start & 31);
    const next: u32 = if (wi + 1 == 4 * halves) 0 else wi + 1;
    const lo: u32 = std.mem.readInt(u32, tile[4 * wi ..][0..4], .little);
    const hi: u32 = std.mem.readInt(u32, tile[4 * next ..][0..4], .little);
    const carry: u32 = if (off != 0) (hi >> @intCast(32 - @as(u6, off))) else 0;
    return @truncate(((lo << off) | carry) >> 16);
}

const Exl3NaxCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    bkt_pipe: ?mtl.Pipeline,
    gu_pipe: mtl.Pipeline,
    mode: Exl3Mode,
    control: Exl3Control,
    shape: spec.Shape = p32_shapes[0],
    x_h: std.ArrayList(f16) = .empty,
    w_full: std.ArrayList(f16) = .empty,
    x_r: rig.Ref = undefined,
    trellis_r: rig.Ref = undefined,
    desc_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    bkts_r: rig.Ref = undefined,
    bp_r: rig.Ref = undefined,
    bc_r: rig.Ref = undefined,
    p2s_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    su_r: rig.Ref = undefined,

    fn deinit(c: *Exl3NaxCase) void {
        c.w_full.deinit(c.a);
        c.x_h.deinit(c.a);
        c.rig.deinit();
        c.gu_pipe.deinit();
        if (c.bkt_pipe) |bp| bp.deinit();
    }

    pub fn prepare(c: *Exl3NaxCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const n = s.n;
        const k = s.k;
        const k_tiles = k / 16;
        const n_tiles = n / 16;
        const n_pairs = n_tiles / 2;
        const is_2p5 = c.mode != .nax_p32_4bpw;
        const halves: u32 = if (is_2p5) 5 else 8;
        const tile_b: usize = if (is_2p5) 80 else 128;
        const trellis = try c.a.alloc(u8, k_tiles * n_tiles * tile_b);
        defer c.a.free(trellis);
        c.w_full.clearRetainingCapacity();
        try c.w_full.resize(c.a, k * n);
        for (0..n_pairs) |np| for (0..k_tiles) |kt| for (0..2) |half_pair| {
            const nt = np * 2 + half_pair;
            const off = np * k_tiles * (tile_b * 2) + kt * (tile_b * 2) + half_pair * tile_b;
            const tile = trellis[off..][0..tile_b];
            if (fill == .stress) {
                @memset(tile, 0);
            } else if (is_2p5) {
                for (tile, 0..) |*byte, bi| byte.* = @truncate((kt * 17 + nt * 31 + bi * 13 + 7) & 255);
            } else {
                const nib: u16 = @intCast((kt * 3 + nt * 5) & 15);
                const pat: u16 = nib * 0x1111;
                for (0..tile_b / 2) |wi| std.mem.writeInt(u16, tile[wi * 2 ..][0..2], pat, .little);
            }
            for (0..16) |ki| for (0..16) |ni| {
                const st = mappedState(tile, halves, @intCast(ki), @intCast(ni));
                c.w_full.items[(kt * 16 + ki) * n + (nt * 16 + ni)] = mul1Half(st);
            };
        };
        c.x_h.clearRetainingCapacity();
        try c.x_h.resize(c.a, rows * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            const hk = k / 2;
            for (0..rows) |r| {
                for (0..hk) |i| {
                    c.x_h.items[r * k + i] = @floatCast(@as(f32, 32.0));
                    c.x_h.items[r * k + hk + i] = @floatCast(@as(f32, -32.0));
                }
                c.x_h.items[r * k + 0] = @floatCast(@as(f32, 48.0));
                c.x_h.items[r * k + hk + 0] = @floatCast(@as(f32, -31.875));
            }
        } else {
            for (c.x_h.items) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite) c.x_h.items[0] = std.math.nan(f16);
        }
        const picks = try c.a.alloc(i32, rows);
        defer c.a.free(picks);
        @memset(picks, 0);
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_h.items));
        c.trellis_r = try c.rig.input(trellis);
        const desc = [_]ExpertDesc{.{
            .trellis = c.trellis_r.buf.gpuAddress() + c.trellis_r.off,
            .tile_k_stride = tile_b * 2,
            .tile_n_stride = k_tiles * tile_b * 2,
            .halves = halves,
            .codebook = 2,
        }};
        c.desc_r = try c.rig.input(std.mem.sliceAsBytes(&desc));
        c.picks_r = try c.rig.input(std.mem.sliceAsBytes(picks));
        c.bkts_r = try c.rig.scratch(rows * 16 + 16);
        c.bp_r = try c.rig.scratch(rows * 4 + 16);
        c.p2s_r = try c.rig.scratch(rows * 4 + 16);
        c.bc_r = try c.rig.scratch(16);
        c.sg_r = try c.rig.output(rows * n * 4);
        c.su_r = try c.rig.scratch(rows * n * 4);
        return true;
    }

    pub fn run(c: *Exl3NaxCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const nargs: NaxArgs = .{
            .rows = @intCast(c.shape.rows),
            .hidden = @intCast(c.shape.k),
            .num_experts = 1,
            .top_k = 1,
            .moe_inter = @intCast(c.shape.n),
            .use_buckets = if (c.mode == .nax_p32_4bpw or c.mode == .nax_p32_2p5bpw) 1 else 0,
        };
        e.useResource(c.trellis_r.buf, mtl.ResourceUsage.read);
        if (c.mode == .gemv_2p5bpw) {
            e.setPipeline(c.gu_pipe);
            e.setBuffer(c.x_r.buf, c.x_r.off, 0);
            e.setBuffer(c.x_r.buf, c.x_r.off, 1);
            e.setBuffer(c.desc_r.buf, c.desc_r.off, 2);
            e.setBuffer(c.desc_r.buf, c.desc_r.off, 3);
            e.setBuffer(c.picks_r.buf, c.picks_r.off, 4);
            e.setBuffer(c.sg_r.buf, c.sg_r.off, 5);
            e.setBuffer(c.su_r.buf, c.su_r.off, 6);
            e.setBytes(std.mem.asBytes(&nargs), 7);
            e.dispatchGroups(.{ .width = (c.shape.n + 31) / 32, .height = c.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            try c.rig.finish(pass);
            return;
        }
        if (nargs.use_buckets != 0) {
            e.setPipeline(c.bkt_pipe.?);
            e.setBuffer(c.picks_r.buf, c.picks_r.off, 0);
            e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 1);
            e.setBuffer(c.bp_r.buf, c.bp_r.off, 2);
            e.setBuffer(c.bc_r.buf, c.bc_r.off, 3);
            e.setBuffer(c.p2s_r.buf, c.p2s_r.off, 4);
            e.setBytes(std.mem.asBytes(&nargs), 5);
            e.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
        }
        e.setPipeline(c.gu_pipe);
        e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        e.setBuffer(c.x_r.buf, c.x_r.off, 1);
        e.setBuffer(c.desc_r.buf, c.desc_r.off, 2);
        e.setBuffer(c.desc_r.buf, c.desc_r.off, 3);
        e.setBuffer(c.picks_r.buf, c.picks_r.off, 4);
        e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 5);
        e.setBuffer(c.bp_r.buf, c.bp_r.off, 6);
        e.setBuffer(c.bc_r.buf, c.bc_r.off, 7);
        e.setBuffer(c.sg_r.buf, c.sg_r.off, 8);
        e.setBuffer(c.su_r.buf, c.su_r.off, 9);
        e.setBytes(std.mem.asBytes(&nargs), 10);
        if (c.mode == .nax_m1_2p5bpw) {
            e.dispatchGroups(.{ .width = (c.shape.n + 31) / 32, .height = c.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            e.dispatchGroups(.{ .width = (c.shape.n + 127) / 128, .height = 1 + c.shape.rows / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *Exl3NaxCase) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Exl3NaxCase, want: []f64, mag: []f64) !void {
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_h.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_full.items[kk * c.shape.n + j]);
                const p = xv * wv;
                sum += p;
                mg += @abs(p);
            }
            want[r * c.shape.n + j] = sum;
            mag[r * c.shape.n + j] = mg;
        };
    }

    pub fn simulate(c: *Exl3NaxCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const terms = try c.a.alloc(f64, c.shape.k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_h.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_full.items[kk * c.shape.n + j]);
                terms[kk] = xv * wv;
            }
            out[r * c.shape.n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Exl3NaxCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Exl3NaxCase);
        }.v;
        const served: []const spec.Shape = if (c.mode == .nax_m1_2p5bpw or c.mode == .gemv_2p5bpw) &r1_shapes else &p32_shapes;
        return .{
            .spec = .{ .name = name, .accum = .f32, .depth = depthK, .ops = 1, .out = .f32, .served = served, .sums = .{ .f16 = 50, .bf16 = 50, .exact = true } },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_fp16_sums => .sums,
                .bad_2p5bpw_gemv => .shapes,
            },
        };
    }
};

const R1Mode = enum { mcg, mul1, mul1_8bpw, bad_shared };
const exl3_r1_shapes = [_]spec.Shape{
    .{ .rows = 1, .n = 256, .k = 512 },
};
const MoeBaseArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };

const Exl3R1FusedCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    ref_rig: rig.Rig,
    mode: R1Mode,
    gu_fused: mtl.Pipeline,
    dn_fused: mtl.Pipeline,
    gu_ref: mtl.Pipeline,
    swiglu_ref: mtl.Pipeline,
    dn_ref: mtl.Pipeline,
    comb_ref: mtl.Pipeline,
    shape: spec.Shape = exl3_r1_shapes[0],
    top_k: usize = 8,
    xrg_r: rig.Ref = undefined,
    xru_r: rig.Ref = undefined,
    slab_r: rig.Ref = undefined,
    dg_r: rig.Ref = undefined,
    du_r: rig.Ref = undefined,
    dd_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    wts_r: rig.Ref = undefined,
    sh_out_r: rig.Ref = undefined,
    sh_gate_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    su_r: rig.Ref = undefined,
    act_r: rig.Ref = undefined,
    sd_r: rig.Ref = undefined,
    cnt_r: rig.Ref = undefined,
    out_r: rig.Ref = undefined,
    ref_out_r: rig.Ref = undefined,
    ref_sg_r: rig.Ref = undefined,
    ref_su_r: rig.Ref = undefined,
    ref_act_r: rig.Ref = undefined,
    ref_sd_r: rig.Ref = undefined,
    ref_bkt_r: rig.Ref = undefined,

    fn deinit(c: *Exl3R1FusedCase) void {
        c.ref_rig.deinit();
        c.rig.deinit();
        c.comb_ref.deinit();
        c.dn_ref.deinit();
        c.swiglu_ref.deinit();
        c.gu_ref.deinit();
        c.dn_fused.deinit();
        c.gu_fused.deinit();
    }

    fn withShared(mode: R1Mode) bool {
        return mode != .mul1_8bpw;
    }

    pub fn prepare(c: *Exl3R1FusedCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.ref_rig.reset();
        c.shape = s;
        const hidden = s.k;
        const inter = s.n;
        const ne = c.top_k;
        const is_8bpw = c.mode == .mul1_8bpw;
        const halves: u32 = if (is_8bpw) 16 else 8;
        const codebook: u32 = if (c.mode == .mcg) 1 else 2;
        const tile_b: usize = halves * 16;
        const gu_tbytes = (hidden / 16) * (inter / 16) * tile_b;
        const dn_tbytes = (inter / 16) * (hidden / 16) * tile_b;
        const su_h_bytes = hidden * 2;
        const sv_i_bytes = inter * 2;
        const per_exp = gu_tbytes * 2 + dn_tbytes + (su_h_bytes + sv_i_bytes) * 3;
        const slab = try c.a.alloc(u8, ne * per_exp);
        defer c.a.free(slab);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        rng.bytes(slab);
        var dg = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(dg);
        var du = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(du);
        var dd = try c.a.alloc(ExpertDesc, ne);
        defer c.a.free(dd);
        const setScales = struct {
            fn fillScale(buf: []u8, r: std.Random) void {
                for (0..buf.len / 2) |i| {
                    const v: f16 = @floatCast((r.float(f32) * 2.0 - 1.0) * 0.5);
                    std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(v), .little);
                }
            }
        }.fillScale;
        var off: usize = 0;
        for (0..ne) |e| {
            const g_off = off;
            off += gu_tbytes;
            const g_su = off;
            setScales(slab[g_su..][0..su_h_bytes], rng);
            off += su_h_bytes;
            const g_sv = off;
            setScales(slab[g_sv..][0..sv_i_bytes], rng);
            off += sv_i_bytes;
            const u_off = off;
            off += gu_tbytes;
            const u_su = off;
            setScales(slab[u_su..][0..su_h_bytes], rng);
            off += su_h_bytes;
            const u_sv = off;
            setScales(slab[u_sv..][0..sv_i_bytes], rng);
            off += sv_i_bytes;
            const d_off = off;
            off += dn_tbytes;
            const d_su = off;
            setScales(slab[d_su..][0..sv_i_bytes], rng);
            off += sv_i_bytes;
            const d_sv = off;
            setScales(slab[d_sv..][0..su_h_bytes], rng);
            off += su_h_bytes;
            dg[e] = .{ .trellis = g_off, .su = g_su, .sv = g_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2, .halves = halves, .codebook = codebook };
            du[e] = .{ .trellis = u_off, .su = u_su, .sv = u_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2, .halves = halves, .codebook = codebook };
            dd[e] = .{ .trellis = d_off, .su = d_su, .sv = d_sv, .tile_k_stride = tile_b * 2, .tile_n_stride = (inter / 16) * tile_b * 2, .halves = halves, .codebook = codebook };
        }
        if (fill == .nonfinite) {
            const bad_off: usize = @intCast(dd[1].sv);
            const nan_bits: u16 = @bitCast(std.math.nan(f16));
            for (0..128) |j| std.mem.writeInt(u16, slab[bad_off + j * 2 ..][0..2], nan_bits, .little);
        }
        c.slab_r = try c.rig.input(slab);
        const base = c.slab_r.buf.gpuAddress() + c.slab_r.off;
        for (0..ne) |e| inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
            d.trellis += base;
            d.su += base;
            d.sv += base;
        };
        const xrg = try c.a.alloc(f16, ne * hidden);
        defer c.a.free(xrg);
        const xru = try c.a.alloc(f16, ne * hidden);
        defer c.a.free(xru);
        for (xrg) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25);
        for (xru) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25);
        const picks = try c.a.alloc(i32, ne);
        defer c.a.free(picks);
        const wts = try c.a.alloc(u16, ne);
        defer c.a.free(wts);
        for (0..ne) |i| {
            picks[i] = @intCast((i * 3 + 1) % ne);
            wts[i] = spec.toBf16(0.125);
        }
        const sh_out = try c.a.alloc(u16, hidden);
        defer c.a.free(sh_out);
        for (sh_out) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const sh_gate = [_]u16{spec.toBf16(0.75)};
        const zeros = try c.a.alloc(u8, 512);
        defer c.a.free(zeros);
        @memset(zeros, 0);
        c.xrg_r = try c.rig.input(std.mem.sliceAsBytes(xrg));
        c.xru_r = try c.rig.input(std.mem.sliceAsBytes(xru));
        c.dg_r = try c.rig.input(std.mem.sliceAsBytes(dg));
        c.du_r = try c.rig.input(std.mem.sliceAsBytes(du));
        c.dd_r = try c.rig.input(std.mem.sliceAsBytes(dd));
        c.picks_r = try c.rig.input(std.mem.sliceAsBytes(picks));
        c.wts_r = try c.rig.input(std.mem.sliceAsBytes(wts));
        c.sh_out_r = try c.rig.input(std.mem.sliceAsBytes(sh_out));
        c.sh_gate_r = try c.rig.input(std.mem.sliceAsBytes(&sh_gate));
        c.sg_r = try c.rig.scratch(ne * inter * 4);
        c.su_r = try c.rig.scratch(ne * inter * 4);
        c.act_r = try c.rig.scratch(ne * inter * 2);
        c.sd_r = try c.rig.scratch(ne * hidden * 4);
        c.cnt_r = try c.rig.scratch(zeros.len);
        @memcpy(c.cnt_r.buf.contents()[c.cnt_r.off..][0..zeros.len], zeros);
        c.out_r = try c.rig.output(hidden * 2);
        c.ref_sg_r = try c.ref_rig.scratch(ne * inter * 4);
        c.ref_su_r = try c.ref_rig.scratch(ne * inter * 4);
        c.ref_act_r = try c.ref_rig.scratch(ne * inter * 2);
        c.ref_sd_r = try c.ref_rig.scratch(ne * hidden * 4);
        c.ref_bkt_r = try c.ref_rig.scratch(256);
        c.ref_out_r = try c.ref_rig.output(hidden * 2);
        return true;
    }

    pub fn run(c: *Exl3R1FusedCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const hidden = c.shape.k;
        const inter = c.shape.n;
        const gu_args: NaxArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .use_buckets = 0 };
        const dn_args: NaxArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .use_buckets = @intFromBool(withShared(c.mode)) };
        const dn_cnt_off = std.mem.alignForward(usize, c.top_k * (inter / 128) * 4, 16);
        e.useResource(c.slab_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.gu_fused);
        inline for (.{ c.xrg_r, c.xru_r, c.dg_r, c.du_r, c.dd_r, c.picks_r, c.sg_r, c.su_r, c.act_r, c.cnt_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&gu_args), 10);
        e.dispatchGroups(.{ .width = inter / 32, .height = c.top_k, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.dn_fused);
        inline for (.{ c.act_r, c.dd_r, c.picks_r, c.wts_r, c.sh_out_r, c.sh_gate_r, c.sd_r, c.out_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBuffer(c.cnt_r.buf, c.cnt_r.off + dn_cnt_off, 8);
        e.setBytes(std.mem.asBytes(&dn_args), 9);
        e.dispatchGroups(.{ .width = hidden / 32, .height = c.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
        const cnt_words = std.mem.bytesAsSlice(u32, c.cnt_r.buf.contents()[c.cnt_r.off..][0..512]);
        for (cnt_words) |w| if (w != 0) return error.Qwen4R1CounterNotReset;
    }

    pub fn count(c: *Exl3R1FusedCase) usize {
        return c.shape.k;
    }

    pub fn reference(c: *Exl3R1FusedCase, want: []f64, mag: []f64) !void {
        const pass = c.ref_rig.begin();
        const e = pass.e;
        const hidden = c.shape.k;
        const inter = c.shape.n;
        const nargs: NaxArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .use_buckets = 0 };
        const bargs: MoeBaseArgs = .{ .rows = 1, .hidden = @intCast(hidden), .num_experts = @intCast(c.top_k), .top_k = @intCast(c.top_k), .moe_inter = @intCast(inter), .has_shared = @intFromBool(withShared(c.mode)) };
        e.useResource(c.slab_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.gu_ref);
        inline for (.{ c.xrg_r, c.xru_r, c.dg_r, c.du_r, c.picks_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_sg_r, c.ref_su_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&nargs), 10);
        e.dispatchGroups(.{ .width = inter / 32, .height = c.top_k, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.swiglu_ref);
        inline for (.{ c.ref_sg_r, c.ref_su_r, c.dg_r, c.du_r, c.dd_r, c.picks_r, c.ref_act_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&bargs), 7);
        e.setBuffer(c.ref_bkt_r.buf, c.ref_bkt_r.off, 8);
        e.dispatchGroups(.{ .width = inter / 128, .height = c.top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.dn_ref);
        inline for (.{ c.ref_act_r, c.dd_r, c.picks_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_bkt_r, c.ref_sd_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&nargs), 7);
        e.dispatchGroups(.{ .width = hidden / 32, .height = c.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.comb_ref);
        inline for (.{ c.ref_sd_r, c.dd_r, c.picks_r, c.wts_r, c.sh_out_r, c.sh_gate_r, c.ref_out_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&bargs), 7);
        e.setBuffer(c.ref_bkt_r.buf, c.ref_bkt_r.off, 8);
        e.dispatchGroups(.{ .width = hidden / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try c.ref_rig.finish(pass);
        const ref_bf16 = std.mem.bytesAsSlice(u16, try c.ref_rig.outputBytes());
        for (ref_bf16, want, mag) |v, *w, *m| {
            w.* = spec.fromBf16(v);
            m.* = 0.0;
        }
    }

    pub fn bounds(_: *Exl3R1FusedCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }

    fn kernel(c: *Exl3R1FusedCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Exl3R1FusedCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 1, .out = .bf16, .served = &exl3_r1_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad_shared) .shapes else null,
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    exl3: [6]Exl3NaxCase = undefined,
    exl3_made: usize = 0,
    r1: [4]Exl3R1FusedCase = undefined,
    r1_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const Entry = struct { label: []const u8, fn_name: []const u8, mode: Exl3Mode, control: Exl3Control, needs_nax: bool };
        const entries = [_]Entry{
            .{ .label = "metal Qwen4 moe_exl3_nax production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1", .mode = .nax_p32_4bpw, .control = .production, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3_nax bad_fp16_sums", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1", .mode = .nax_p32_4bpw, .control = .bad_fp16_sums, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3_nax p32_2p5bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw", .mode = .nax_p32_2p5bpw, .control = .production, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3_nax m1_2p5bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_m1_mul1_2p5bpw", .mode = .nax_m1_2p5bpw, .control = .production, .needs_nax = true },
            .{ .label = "metal Qwen4 moe_exl3 gemv_2p5bpw production", .fn_name = "qwen4_moe_exl3_gu_matmul", .mode = .gemv_2p5bpw, .control = .production, .needs_nax = false },
            .{ .label = "metal Qwen4 moe_exl3 gemv_2p5bpw bad_2p5bpw_gemv", .fn_name = "qwen4_moe_exl3_gu_matmul", .mode = .gemv_2p5bpw, .control = .bad_2p5bpw_gemv, .needs_nax = false },
        };
        for (entries) |item| {
            if (item.needs_nax and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const base = if (item.mode == .gemv_2p5bpw) family.metal_exl3_nax.source else family.metal_exl3_nax.nax_source;
            const src = switch (item.control) {
                .production => try a.dupe(u8, base),
                .bad_fp16_sums => blk: {
                    const needle = "*(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "*(device float4*)out = float4(half4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]));");
                },
                .bad_2p5bpw_gemv => blk: {
                    const needle = "const uint u1 = (v0 << 20) | (v1 >> 12);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "const uint u1 = 0u;");
                },
            };
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const bkt: ?mtl.Pipeline = if (item.mode == .nax_p32_4bpw or item.mode == .nax_p32_2p5bpw) try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_bucket", false) else null;
            errdefer if (bkt) |bp| bp.deinit();
            const gu = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            errdefer gu.deinit();
            const c = &s.exl3[s.exl3_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .bkt_pipe = bkt, .gu_pipe = gu, .mode = item.mode, .control = item.control };
            s.exl3_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        if (!device.tensorUnits()) return s;
        inline for (std.enums.values(R1Mode)) |mode| {
            const label = "metal Qwen4 moe_exl3_nax_r1_fused " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const sfx = switch (mode) {
                    .mcg => "mcg",
                    .mul1, .bad_shared => "mul1",
                    .mul1_8bpw => "mul1_8bpw",
                };
                const base = family.metal_exl3_nax.nax_source;
                const fsrc = if (mode != .bad_shared) try a.dupe(u8, base) else blk: {
                    const needle = "out[base + tid] = bfloat(float(bfloat(acc_hi)) + float(gated));";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "out[base + tid] = bfloat(acc_hi);");
                };
                defer a.free(fsrc);
                const flib = try mtl.Library.fromSource(device, fsrc, mtl.CompileOptions.mlx());
                defer flib.deinit();
                const rlib = try mtl.Library.fromSource(device, family.metal_exl3_nax.nax_source, mtl.CompileOptions.mlx());
                defer rlib.deinit();
                const blib = try mtl.Library.fromSource(device, family.metal_exl3_nax.source, mtl.CompileOptions.mlx());
                defer blib.deinit();
                const gu_f = try mtl.Pipeline.init(device, flib, "qwen4_moe_exl3_nax_gu_swiglu_m1_" ++ sfx, false);
                errdefer gu_f.deinit();
                const dn_f = try mtl.Pipeline.init(device, flib, "qwen4_moe_exl3_nax_down_comb_m1_" ++ sfx, false);
                errdefer dn_f.deinit();
                const gu_r = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_nax_gu_m1_" ++ sfx, false);
                errdefer gu_r.deinit();
                const sw_r = try mtl.Pipeline.init(device, blib, "qwen4_moe_exl3_swiglu_rot_in", false);
                errdefer sw_r.deinit();
                const dn_r = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_nax_down_m1_" ++ sfx, false);
                errdefer dn_r.deinit();
                const cb_r = try mtl.Pipeline.init(device, blib, "qwen4_moe_exl3_rot_out_combine", false);
                errdefer cb_r.deinit();
                const c = &s.r1[s.r1_made];
                c.* = .{
                    .a = a,
                    .rig = .{ .a = a, .device = device, .queue = queue },
                    .ref_rig = .{ .a = a, .device = device, .queue = queue },
                    .mode = mode,
                    .gu_fused = gu_f,
                    .dn_fused = dn_f,
                    .gu_ref = gu_r,
                    .swiglu_ref = sw_r,
                    .dn_ref = dn_r,
                    .comb_ref = cb_r,
                };
                s.r1_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.r1[0..s.r1_made]) |*c| c.deinit();
        for (s.exl3[0..s.exl3_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
