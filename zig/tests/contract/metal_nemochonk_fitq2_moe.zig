//! NemoChonk FITQ 2.0 prefill routed-MoE probe over the FP16 NAX hybrid chain.
const std = @import("std");
const metal = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const nc = @import("nc_fitq2");
const common = @import("metal_nemochonk_fitq2_common.zig");
const mref = @import("metal_nemochonk_fitq2_moe_ref.zig");
const dref = @import("metal_nemochonk_fitq2_dense.zig");
const rig_ = @import("rig.zig");

const kf = nc.kf;
const kex = nc.kex;
const k16m = nc.k16m;
const Desc = @import("tensorfold").fitq2_moe_metal.ExpertDesc;

pub const base = "nemochonk fitq2 ";
pub const name = base ++ "prefill moe";

const served = [_]c.Shape{
    .{ .rows = 64, .n = 256, .k = 512 },
    .{ .rows = 128, .n = 256, .k = 512 },
};

fn depthOf(sh: c.Shape) usize {
    return @max(@max(sh.k, sh.n), 128);
}

pub const MoeProbe = struct {
    a: std.mem.Allocator,
    shared: *common.Shared,
    rig: rig_.Rig,
    rows: u32 = 0,
    topk: u32 = 0,
    cur_shape: c.Shape = .{ .rows = 64, .n = 256, .k = 512 },
    latent: u32 = 256,
    inter: u32 = 512,
    experts: u32 = 4,
    clamp_scale: f32 = 16.0,
    mf: mref.MoeFixture = undefined,
    have_mf: bool = false,
    decoded: mref.DecodedMoe = undefined,
    have_dec: bool = false,
    h_x: []u16 = &.{},
    h_tids: []u32 = &.{},
    x_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,
    tids_ref: rig_.Ref = undefined,
    w_ref: rig_.Ref = undefined,
    s_ref: rig_.Ref = undefined,
    sign_ref: rig_.Ref = undefined,
    gu_buf: ?metal.Buffer = null,
    dn_buf: ?metal.Buffer = null,
    mw: kf.MoeW = undefined,
    es: kex.ExactScratch = undefined,
    layout: k16m.Layout = undefined,

    fn clear(p: *MoeProbe) void {
        if (p.have_dec) {
            p.decoded.deinit();
            p.have_dec = false;
        }
        if (p.have_mf) {
            p.mf.deinit();
            p.have_mf = false;
        }
        if (p.gu_buf) |b| b.deinit();
        if (p.dn_buf) |b| b.deinit();
        p.gu_buf = null;
        p.dn_buf = null;
        if (p.h_x.len > 0) p.a.free(p.h_x);
        if (p.h_tids.len > 0) p.a.free(p.h_tids);
        p.h_x = &.{};
        p.h_tids = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *MoeProbe) void {
        p.clear();
        p.rig.deinit();
    }

    pub fn prepare(p: *MoeProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.clear();
        p.rows = if (shape.rows >= 128) 128 else 64;
        p.topk = if (p.rows >= 128) 2 else 4;
        p.cur_shape = .{ .rows = p.rows, .n = p.latent, .k = p.inter };
        const pairs = p.rows * p.topk;
        const seed32: u32 = @truncate(seed);
        p.mf = try mref.makeMoe(p.a, p.experts, p.latent, p.inter, 9, seed32 ^ 0x2477c0de);
        p.have_mf = true;
        p.decoded = try mref.decodeWeights(p.a, &p.mf);
        p.have_dec = true;
        p.h_tids = try p.a.alloc(u32, pairs);
        const hot: usize = if (p.rows >= 128) 150 else 200;
        for (0..pairs) |i| p.h_tids[i] = if (i < hot) 0 else 1;
        p.h_x = try dref.fillX(p.a, p.rows, p.latent, fill, seed32 ^ 0x13579bdf);
        p.x_ref = try p.rig.input(std.mem.sliceAsBytes(p.h_x));
        p.tids_ref = try p.rig.input(std.mem.sliceAsBytes(p.h_tids));
        p.w_ref = try p.rig.input(p.mf.w_slab);
        p.s_ref = try p.rig.input(p.mf.s_slab);
        p.sign_ref = try p.rig.input(p.mf.shared_sign);
        p.gu_buf = try p.shared.device.buffer(@as(usize, p.experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
        p.dn_buf = try p.shared.device.buffer(@as(usize, p.experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
        const gd = p.gu_buf.?.slice(Desc, @intCast(p.experts));
        const dd = p.dn_buf.?.slice(Desc, @intCast(p.experts));
        for (0..p.experts) |i| {
            gd[i] = .{
                .w_off = p.w_ref.off + p.mf.gu_w_off[i],
                .s_off = p.s_ref.off + p.mf.gu_s_off[i],
                .sin_off = 0,
                .sout_off = p.s_ref.off + p.mf.gu_sout_off[i],
                .slab_idx = 0,
            };
            dd[i] = .{
                .w_off = p.w_ref.off + p.mf.dn_w_off[i],
                .s_off = p.s_ref.off + p.mf.dn_s_off[i],
                .sin_off = p.s_ref.off + p.mf.dn_sin_off[i],
                .sout_off = p.s_ref.off + p.mf.dn_sout_off[i],
                .slab_idx = 0,
            };
        }
        p.mw = .{
            .w_slab0 = p.w_ref.buf,
            .w_slab1 = p.w_ref.buf,
            .s_slab = p.s_ref.buf,
            .gu_descs = p.gu_buf.?,
            .dn_descs = p.dn_buf.?,
            .shared_gu_sign_in = common.ref(p.sign_ref),
            .inter = p.inter,
            .latent = p.latent,
            .experts = p.experts,
            .code = 9,
        };
        p.out_ref = try p.rig.output(@as(usize, pairs) * p.latent * 2);
        p.es = try common.exactScratch(&p.rig);
        p.layout = k16m.layout(p.es, p.rows, p.topk, p.inter, p.latent);
        return k16m.canMoe(&p.shared.moe, &p.mw, p.rows, p.topk, p.es);
    }

    pub fn run(p: *MoeProbe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        k16m.bucketOnly(&p.shared.exact, e, &p.mw, p.layout, common.ref(p.tids_ref), p.topk, p.es);
        k16m.splitOnly(&p.shared.moe, e, &p.mw, p.layout, p.topk);
        k16m.moeChunk(&p.shared.fp16, &p.shared.moe, &p.shared.exact, e, &p.mw, common.ref(p.x_ref), common.ref(p.tids_ref), common.ref(p.out_ref), p.rows, p.topk, p.clamp_scale, p.es);
        try p.rig.finish(pass);
    }

    pub fn count(p: *MoeProbe) usize {
        return @as(usize, p.rows) * p.topk * p.latent;
    }

    pub fn reference(p: *MoeProbe, want: []f64, mag: []f64) !void {
        try mref.canonicalMoe(p.a, &p.mf, &p.decoded, p.h_x, @intCast(p.rows), @intCast(p.topk), p.h_tids, p.clamp_scale, want, mag);
    }

    pub fn simulate(p: *MoeProbe, acc: c.Accum, order: g.Order, out: []f64) !void {
        _ = acc;
        _ = order;
        try mref.canonicalMoe(p.a, &p.mf, &p.decoded, p.h_x, @intCast(p.rows), @intCast(p.topk), p.h_tids, p.clamp_scale, out, null);
    }

    fn spec() c.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = depthOf,
            .ops = 16,
            .mids = 4,
            .out = .bf16,
            .nan = .{ .stated = "clamped ReLU2 maps non-finite expert sums to finite zero" },
            .served = &served,
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "routed nonlinear activation: f32 sums are the checked claim", .exact = false },
        };
    }

    pub fn check(p: *MoeProbe, at: g.Gate) anyerror!?[]const u8 {
        const out = try p.rig.outputBytes();
        if (at == .nonfinite) {
            for (0..p.count()) |i| {
                if (c.classOf(c.read(.bf16, out, i)) != .finite) return "routed output is non-finite";
            }
            return null;
        }
        if (at != .shapes) return null;
        const sp = spec();
        const n = p.count();
        const want = try p.a.alloc(f64, n);
        defer p.a.free(want);
        const mag = try p.a.alloc(f64, n);
        defer p.a.free(mag);
        try p.reference(want, mag);
        for (0..n) |i| {
            const got = c.read(.bf16, out, i);
            const allow = c.bound(sp, p.cur_shape, want[i], mag[i]);
            if (!(got == want[i] or (allow > 0 and @abs(got - want[i]) <= allow))) return "routed MoE output leaves the FP64 bound";
        }
        return null;
    }

    const vt = g.hooks(MoeProbe);

    pub fn kernel(p: *MoeProbe) g.Kernel {
        return .{ .spec = spec(), .ctx = p, .vt = &vt };
    }
};
