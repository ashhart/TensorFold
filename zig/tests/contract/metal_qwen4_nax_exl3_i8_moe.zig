//! MoE INT8 EXL3 NAX contract case helper for metal_qwen4_nax_exl3_i8.zig.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const common = @import("metal_qwen4_nax_exl3_i8.zig");

const g = ct.gates;
const spec = ct.spec;
const MoeI8Args = family.metal_int8_prefill.MoeI8Args;

const MoeBaseArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };
const Bucket = extern struct { expert: u32, offset: u32, count: u32, pad: u32 = 0 };
const ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32 = 2,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    reserved: u32 = 1,
};

const moe_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 512, .k = 512 },
    .{ .rows = 35, .n = 512, .k = 512 },
};

fn silu(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

pub const MoeCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    p_rot: mtl.Pipeline,
    p_gu: mtl.Pipeline,
    p_sw: mtl.Pipeline,
    p_dn: mtl.Pipeline,
    p_comb: mtl.Pipeline,
    halves: u16,
    control: common.Control,
    shape: spec.Shape = moe_shapes[0],
    x_host: std.ArrayList(u16) = .empty,
    sh_host: std.ArrayList(u16) = .empty,
    sg_host: std.ArrayList(u16) = .empty,
    wt_host: std.ArrayList(u16) = .empty,
    su_host: std.ArrayList(f16) = .empty,
    sv_host: std.ArrayList(f16) = .empty,
    wg_full: std.ArrayList(f64) = .empty,
    wu_full: std.ArrayList(f64) = .empty,
    wd_full: std.ArrayList(f64) = .empty,
    x_r: rig.Ref = undefined,
    sh_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    wt_r: rig.Ref = undefined,
    slab_r: rig.Ref = undefined,
    dg_r: rig.Ref = undefined,
    du_r: rig.Ref = undefined,
    dd_r: rig.Ref = undefined,
    bkts_r: rig.Ref = undefined,
    bp_r: rig.Ref = undefined,
    bc_r: rig.Ref = undefined,
    p2s_r: rig.Ref = undefined,
    xrg_r: rig.Ref = undefined,
    xru_r: rig.Ref = undefined,
    xsg_r: rig.Ref = undefined,
    xsu_r: rig.Ref = undefined,
    sg_out_r: rig.Ref = undefined,
    su_out_r: rig.Ref = undefined,
    act_r: rig.Ref = undefined,
    acts_r: rig.Ref = undefined,
    sd_r: rig.Ref = undefined,
    y_r: rig.Ref = undefined,

    pub fn deinit(c: *MoeCase) void {
        inline for (.{ "wd_full", "wu_full", "wg_full", "sv_host", "su_host", "wt_host", "sg_host", "sh_host", "x_host" }) |f| {
            @field(c, f).deinit(c.a);
        }
        c.rig.deinit();
        for ([_]mtl.Pipeline{ c.p_comb, c.p_dn, c.p_sw, c.p_gu, c.p_rot }) |p| p.deinit();
    }

    fn buildPairRepacked(trellis: []u8, w_full: []f64, k: usize, n: usize, halves: u16, salt: usize) void {
        const k_tiles = k / 16;
        const n_tiles = n / 16;
        const n_pairs = n_tiles / 2;
        const tile_b: usize = @as(usize, halves) * 16;
        for (0..n_pairs) |np| for (0..k_tiles) |kt| for (0..2) |hp| {
            const nt = np * 2 + hp;
            const off = np * k_tiles * (tile_b * 2) + kt * (tile_b * 2) + hp * tile_b;
            const tile = trellis[off..][0..tile_b];
            common.fillTile(tile, halves, salt + kt * 17 + nt * 31);
            for (0..16) |ki| for (0..16) |ni| {
                const st = common.mappedState(tile, halves, @intCast(ki), @intCast(ni));
                w_full[(kt * 16 + ki) * n + (nt * 16 + ni)] = @floatCast(common.mul1Half(st));
            };
        };
    }

    pub fn prepare(c: *MoeCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k < 512 or s.k % 512 != 0 or s.n < 512 or s.n % 512 != 0) return false;
        c.rig.reset();
        c.shape = s;
        const rows, const hidden, const inter = .{ s.rows, s.k, s.n };
        const pairs = rows;
        const tile_b: usize = @as(usize, c.halves) * 16;
        const tr_bytes = (hidden / 16) * (inter / 16) * tile_b;
        const su_bytes = hidden * 2;
        const sv_bytes = inter * 2;
        const slab = try c.a.alloc(u8, tr_bytes * 3 + su_bytes + sv_bytes);
        defer c.a.free(slab);
        try c.wg_full.resize(c.a, hidden * inter);
        try c.wu_full.resize(c.a, hidden * inter);
        try c.wd_full.resize(c.a, inter * hidden);
        buildPairRepacked(slab[0..tr_bytes], c.wg_full.items, hidden, inter, c.halves, 1);
        buildPairRepacked(slab[tr_bytes..][0..tr_bytes], c.wu_full.items, hidden, inter, c.halves, 101);
        buildPairRepacked(slab[2 * tr_bytes ..][0..tr_bytes], c.wd_full.items, inter, hidden, c.halves, 201);
        try c.su_host.resize(c.a, hidden);
        try c.sv_host.resize(c.a, inter);
        for (c.su_host.items, 0..) |*v, i| v.* = if ((i & 1) == 0) @floatCast(@as(f32, 1.0)) else @floatCast(@as(f32, -1.0));
        for (c.sv_host.items, 0..) |*v, i| v.* = if ((i & 3) == 0) @floatCast(@as(f32, -1.0)) else @floatCast(@as(f32, 1.0));
        @memcpy(slab[3 * tr_bytes ..][0..su_bytes], std.mem.sliceAsBytes(c.su_host.items));
        @memcpy(slab[3 * tr_bytes + su_bytes ..][0..sv_bytes], std.mem.sliceAsBytes(c.sv_host.items));
        try c.x_host.resize(c.a, rows * hidden);
        try c.sh_host.resize(c.a, rows * hidden);
        try c.sg_host.resize(c.a, rows);
        try c.wt_host.resize(c.a, pairs);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.x_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
        for (c.sh_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.2);
        for (c.sg_host.items) |*v| v.* = spec.toBf16(0.5);
        for (c.wt_host.items) |*v| v.* = spec.toBf16(1.0);
        if (fill == .nonfinite) {
            c.x_host.items[0] = spec.toBf16(std.math.nan(f32));
            if (rows > 1) c.x_host.items[hidden + 3] = spec.toBf16(std.math.inf(f32));
        }
        const picks = try c.a.alloc(u32, pairs);
        defer c.a.free(picks);
        @memset(picks, 0);
        const bp = try c.a.alloc(u32, pairs);
        defer c.a.free(bp);
        for (bp, 0..) |*p, i| p.* = @intCast(i);
        const bkts = [_]Bucket{.{ .expert = 0, .offset = 0, .count = @intCast(pairs) }};
        const bc = [_]u32{1};
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.sh_r = try c.rig.input(std.mem.sliceAsBytes(c.sh_host.items));
        c.sg_r = try c.rig.input(std.mem.sliceAsBytes(c.sg_host.items));
        c.picks_r = try c.rig.input(std.mem.sliceAsBytes(picks));
        c.wt_r = try c.rig.input(std.mem.sliceAsBytes(c.wt_host.items));
        c.slab_r = try c.rig.input(slab);
        const base = c.slab_r.buf.gpuAddress() + c.slab_r.off;
        const su_addr = base + 3 * tr_bytes;
        const sv_addr = su_addr + su_bytes;
        const dg = [_]ExpertDesc{.{ .trellis = base, .su = su_addr, .sv = sv_addr, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2, .halves = c.halves }};
        const du = [_]ExpertDesc{.{ .trellis = base + tr_bytes, .su = su_addr, .sv = sv_addr, .tile_k_stride = tile_b * 2, .tile_n_stride = (hidden / 16) * tile_b * 2, .halves = c.halves }};
        const dd = [_]ExpertDesc{.{ .trellis = base + 2 * tr_bytes, .su = sv_addr, .sv = su_addr, .tile_k_stride = tile_b * 2, .tile_n_stride = (inter / 16) * tile_b * 2, .halves = c.halves }};
        c.dg_r = try c.rig.input(std.mem.sliceAsBytes(&dg));
        c.du_r = try c.rig.input(std.mem.sliceAsBytes(&du));
        c.dd_r = try c.rig.input(std.mem.sliceAsBytes(&dd));
        c.bkts_r = try c.rig.input(std.mem.sliceAsBytes(&bkts));
        c.bp_r = try c.rig.input(std.mem.sliceAsBytes(bp));
        c.bc_r = try c.rig.input(std.mem.sliceAsBytes(&bc));
        c.p2s_r = try c.rig.input(std.mem.sliceAsBytes(bp));
        c.xrg_r = try c.rig.scratch(pairs * hidden);
        c.xru_r = try c.rig.scratch(pairs * hidden);
        c.xsg_r = try c.rig.scratch(pairs * 4);
        c.xsu_r = try c.rig.scratch(pairs * 4);
        c.sg_out_r = try c.rig.scratch(pairs * inter * 4);
        c.su_out_r = try c.rig.scratch(pairs * inter * 4);
        c.act_r = try c.rig.scratch(pairs * inter);
        c.acts_r = try c.rig.scratch(pairs * 4);
        c.sd_r = try c.rig.scratch(pairs * hidden * 4);
        c.y_r = try c.rig.output(rows * hidden * 2);
        return true;
    }

    pub fn run(c: *MoeCase) !void {
        const rows, const hidden, const inter = .{ c.shape.rows, c.shape.k, c.shape.n };
        const ma: MoeI8Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = 1, .top_k = 1, .moe_inter = @intCast(inter) };
        const ba: MoeBaseArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = 1, .top_k = 1, .moe_inter = @intCast(inter), .has_shared = 3 };
        const pass = c.rig.begin();
        const e = pass.e;
        e.useResource(c.slab_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.p_rot);
        inline for (.{ c.x_r, c.dg_r, c.du_r, c.picks_r, c.bp_r, c.xrg_r, c.xru_r, c.xsg_r, c.xsu_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&ma), 9);
        e.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.p_gu);
        inline for (.{ c.xrg_r, c.xru_r, c.xsg_r, c.xsu_r, c.dg_r, c.du_r, c.bkts_r, c.bc_r, c.sg_out_r, c.su_out_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&ma), 10);
        e.dispatchGroups(.{ .width = (inter + 63) / 64, .height = 1, .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.p_sw);
        inline for (.{ c.sg_out_r, c.su_out_r, c.dg_r, c.du_r, c.dd_r, c.picks_r, c.bp_r, c.act_r, c.acts_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&ma), 9);
        e.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.p_dn);
        inline for (.{ c.act_r, c.acts_r, c.dd_r, c.bkts_r, c.bc_r, c.sd_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&ma), 6);
        e.dispatchGroups(.{ .width = (hidden + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.p_comb);
        inline for (.{ c.sd_r, c.dd_r, c.picks_r, c.wt_r, c.sh_r, c.sg_r, c.y_r }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBytes(std.mem.asBytes(&ba), 7);
        e.setBuffer(c.p2s_r.buf, c.p2s_r.off, 8);
        e.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *MoeCase) usize {
        return c.shape.rows * c.shape.k;
    }

    pub fn reference(_: *MoeCase, _: []f64, _: []f64) !void {}

    pub fn check(c: *MoeCase, gate: g.Gate) !?[]const u8 {
        const rows, const hidden, const inter = .{ c.shape.rows, c.shape.k, c.shape.n };
        const y_bytes = c.rig.bytes(c.y_r, rows * hidden * 2);
        if (gate == .nonfinite) {
            for (0..@min(rows, 2)) |r| for (0..hidden) |j| {
                const v = spec.fromBf16(std.mem.readInt(u16, y_bytes[(r * hidden + j) * 2 ..][0..2], .little));
                if (std.math.isFinite(v)) return "nonfinite X did not propagate to MoE Y";
            };
            if (rows > 2) for (0..hidden) |j| {
                const v = spec.fromBf16(std.mem.readInt(u16, y_bytes[(2 * hidden + j) * 2 ..][0..2], .little));
                if (!std.math.isFinite(v)) return "clean row became nonfinite in MoE Y";
            };
            return null;
        }
        const x_rot = try c.a.alloc(f64, hidden);
        defer c.a.free(x_rot);
        const g_mid = try c.a.alloc(f64, inter);
        defer c.a.free(g_mid);
        const u_mid = try c.a.alloc(f64, inter);
        defer c.a.free(u_mid);
        const a_rot = try c.a.alloc(f64, inter);
        defer c.a.free(a_rot);
        const d_mid = try c.a.alloc(f64, hidden);
        defer c.a.free(d_mid);
        var err_sq: f64 = 0;
        var ref_sq: f64 = 0;
        for ([_]usize{ 0, rows / 2, rows - 1 }) |r| {
            var kb: usize = 0;
            while (kb < hidden) : (kb += 128) {
                var bv: [128]f64 = undefined;
                for (0..128) |j| bv[j] = spec.fromBf16(c.x_host.items[r * hidden + kb + j]) * @as(f64, @floatCast(c.su_host.items[kb + j]));
                common.hadamard128(&bv);
                for (0..128) |j| x_rot[kb + j] = bv[j] * common.hscale;
            }
            for (0..inter) |j| {
                var sg: f64 = 0;
                var su: f64 = 0;
                for (0..hidden) |kk| {
                    sg += x_rot[kk] * c.wg_full.items[kk * inter + j];
                    su += x_rot[kk] * c.wu_full.items[kk * inter + j];
                }
                g_mid[j] = sg;
                u_mid[j] = su;
            }
            var nb: usize = 0;
            while (nb < inter) : (nb += 128) {
                var bg: [128]f64 = undefined;
                var bu: [128]f64 = undefined;
                for (0..128) |j| {
                    bg[j] = g_mid[nb + j];
                    bu[j] = u_mid[nb + j];
                }
                common.hadamard128(&bg);
                common.hadamard128(&bu);
                var ba: [128]f64 = undefined;
                for (0..128) |j| {
                    const sv = @as(f64, @floatCast(c.sv_host.items[nb + j]));
                    const gv = bg[j] * common.hscale * sv;
                    const uv = bu[j] * common.hscale * sv;
                    ba[j] = silu(gv) * uv * sv;
                }
                common.hadamard128(&ba);
                for (0..128) |j| a_rot[nb + j] = ba[j] * common.hscale;
            }
            for (0..hidden) |j| {
                var sd: f64 = 0;
                for (0..inter) |kk| sd += a_rot[kk] * c.wd_full.items[kk * hidden + j];
                d_mid[j] = sd;
            }
            const sgate = 1.0 / (1.0 + @exp(-@as(f64, spec.fromBf16(c.sg_host.items[r]))));
            kb = 0;
            while (kb < hidden) : (kb += 128) {
                var bd: [128]f64 = undefined;
                for (0..128) |j| bd[j] = d_mid[kb + j];
                common.hadamard128(&bd);
                for (0..128) |j| {
                    const want = bd[j] * common.hscale * @as(f64, @floatCast(c.su_host.items[kb + j])) +
                        sgate * spec.fromBf16(c.sh_host.items[r * hidden + kb + j]);
                    const got = spec.fromBf16(std.mem.readInt(u16, y_bytes[(r * hidden + kb + j) * 2 ..][0..2], .little));
                    const d = got - want;
                    err_sq += d * d;
                    ref_sq += want * want;
                }
            }
        }
        const rel = @sqrt(err_sq / @max(ref_sq, 1e-12));
        if (!(rel < 0.04)) return "exl3_int8 moe relative L2 exceeded 4% INT8 bound";
        return null;
    }

    pub fn kernel(c: *MoeCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(MoeCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = common.depthZero, .out = .raw, .served = &moe_shapes },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_shapes => .shapes,
            },
        };
    }
};
