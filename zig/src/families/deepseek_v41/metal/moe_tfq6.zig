//! DeepSeek-V4.1 native Metal 4 TFQ routed MoE dispatch (decode, DSpark verify, and prompt).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const tfq6w = @import("weights_tfq6.zig");
const pipelines = @import("pipelines.zig");
const moe = @import("moe.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const cv = ctx_.cv;

pub const ks_gu_max: u32 = 8;
pub const ks_dn_max: u32 = 6;

pub const Args = extern struct {
    K: u32,
    N: u32,
    topk: u32,
    n_pairs: u32,
    ks_gu: u32,
    ks_dn: u32,
    swiglu_lim: f32,
    pad0: u32 = 0,
};

pub const Pipelines = struct {
    prep_x: mtl.Pipeline,
    gu_m1: mtl.Pipeline,
    gu_8sg_m1: mtl.Pipeline,
    gu_8sg_m2: mtl.Pipeline,
    gu_8sg_m23: mtl.Pipeline,
    gu_8sg_mu: mtl.Pipeline,
    gu_reduce: mtl.Pipeline,
    down_m1: mtl.Pipeline,
    down_tr8_ks3_m1: mtl.Pipeline,
    down_tr8_ks3_mu: mtl.Pipeline,
    down_tr8_ks6_m1: mtl.Pipeline,
    down_tr8_ks6_m2: mtl.Pipeline,
    down_tr8_ks6_m23: mtl.Pipeline,
    down_tr8_ks6_mu: mtl.Pipeline,
    down_ks1: mtl.Pipeline,
    down_ks2: mtl.Pipeline,
    down_multi: mtl.Pipeline,
    down_reduce: mtl.Pipeline,
    down_combpost: mtl.Pipeline,
    pf_tiles: ?mtl.Pipeline = null,
    pf_gu_nax: ?mtl.Pipeline = null,
    pf_down_nax: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.tfq6, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.prep_x = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_prep_x", false);
        errdefer p.prep_x.deinit();
        p.gu_m1 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_gu_1sg_m1", false);
        errdefer p.gu_m1.deinit();
        p.gu_8sg_m1 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_gu_8sg_ks8_m1", false);
        errdefer p.gu_8sg_m1.deinit();
        p.gu_8sg_m2 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_gu_8sg_ks8_m2", false);
        errdefer p.gu_8sg_m2.deinit();
        p.gu_8sg_m23 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_gu_8sg_ks8_m23", false);
        errdefer p.gu_8sg_m23.deinit();
        p.gu_8sg_mu = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_gu_8sg_ks8_mu", false);
        errdefer p.gu_8sg_mu.deinit();
        p.gu_reduce = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_gu_reduce_swiglu_prep_dn", false);
        errdefer p.gu_reduce.deinit();
        p.down_m1 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_1sg_m1", false);
        errdefer p.down_m1.deinit();
        p.down_tr8_ks3_m1 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_tr8_ks3_m1", false);
        errdefer p.down_tr8_ks3_m1.deinit();
        p.down_tr8_ks3_mu = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_tr8_ks3_mu", false);
        errdefer p.down_tr8_ks3_mu.deinit();
        p.down_tr8_ks6_m1 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_tr8_ks6_m1", false);
        errdefer p.down_tr8_ks6_m1.deinit();
        p.down_tr8_ks6_m2 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_tr8_ks6_m2", false);
        errdefer p.down_tr8_ks6_m2.deinit();
        p.down_tr8_ks6_m23 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_tr8_ks6_m23", false);
        errdefer p.down_tr8_ks6_m23.deinit();
        p.down_tr8_ks6_mu = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_tr8_ks6_mu", false);
        errdefer p.down_tr8_ks6_mu.deinit();
        p.down_ks1 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_8sg_ks1", false);
        errdefer p.down_ks1.deinit();
        p.down_ks2 = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_16sg_ks2", false);
        errdefer p.down_ks2.deinit();
        p.down_multi = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_24sg_ks3", false);
        errdefer p.down_multi.deinit();
        p.down_reduce = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_reduce_out", false);
        errdefer p.down_reduce.deinit();
        p.down_combpost = try mtl.Pipeline.init(device, lib, "tfq6_dsv41_down_reduce_combpost", false);
        p.pf_tiles = loadOptionalNax(mtl.Pipeline, device, lib, "tfq6_dsv41_pf_tiles");
        p.pf_gu_nax = loadOptionalNax(mtl.Pipeline, device, lib, "tfq6_dsv41_pf_gu_nax");
        p.pf_down_nax = loadOptionalNax(mtl.Pipeline, device, lib, "tfq6_dsv41_pf_down_nax");
        return p;
    }

    fn loadOptionalNax(comptime Pipe: type, device: anytype, lib: anytype, name: []const u8) ?Pipe {
        if (!device.tensorUnits()) return null;
        return Pipe.init(device, lib, name, false) catch null;
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names, @typeInfo(Pipelines).@"struct".field_types) |name, T| {
            if (T == mtl.Pipeline) @field(p, name).deinit();
            if (T == ?mtl.Pipeline) if (@field(p, name)) |x| x.deinit();
        }
    }
};

pub const ScratchRefs = struct {
    x_rot_g: ctx_.Ref = undefined,
    x_rot_u: ctx_.Ref = undefined,
    part_gu: ctx_.Ref = undefined,
    act_rot: ctx_.Ref = undefined,
    part_dn: ctx_.Ref = undefined,
};

/// Bytes needed for TFQ routed scratch up to `max_rows` (aligned to 256 bytes per buffer).
pub fn layoutScratch(buf: mtl.Buffer, off: *usize, max_rows: usize, topk: usize, hidden: usize, width: usize) ScratchRefs {
    const take = struct {
        fn f(b: mtl.Buffer, o: *usize, len: usize) ctx_.Ref {
            const at = std.mem.alignForward(usize, o.*, 256);
            o.* = at + @max(len, 4);
            return .{ .buf = b, .off = at };
        }
    }.f;
    const pairs = max_rows * topk;
    return .{
        .x_rot_g = take(buf, off, 2 * pairs * hidden),
        .x_rot_u = take(buf, off, 2 * pairs * hidden),
        .part_gu = take(buf, off, 4 * 2 * @max(pairs, 16 * topk) * width),
        .act_rot = take(buf, off, 2 * pairs * width),
        .part_dn = take(buf, off, 4 * @max(pairs, 16 * topk) * hidden),
    };
}

inline fn makeArgs(call: ex.Call, swiglu_lim: f32) Args {
    const n_pairs = call.rows * call.topk;
    // Decode split-K defaults for M=1 and multi-row MoE launches.
    const ks_gu: u32 = 1;
    const ks_dn: u32 = 1;
    return .{
        .K = call.k,
        .N = call.n,
        .topk = call.topk,
        .n_pairs = n_pairs,
        .ks_gu = ks_gu,
        .ks_dn = ks_dn,
        .swiglu_lim = swiglu_lim,
    };
}

/// Dispatches `prep_x` so callers can overlap it with shared SwiGLU and `mixFinish`.
pub fn encodePrepX(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    m: *const tfq6w.Layer,
    hn2: ctx_.Ref,
    route: ex.Route,
    sc: ScratchRefs,
    call: ex.Call,
    swiglu_lim: f32,
) void {
    const args = makeArgs(call, swiglu_lim);
    const max_slots = @min(args.n_pairs, call.experts);
    e.setPipeline(p.prep_x);
    e.setBuffer(hn2.buf, hn2.off, 0);
    e.setBuffer(route.slots.buf, route.slots.off, 1);
    e.setBuffer(route.nslots.buf, route.nslots.off, 2);
    e.setBuffer(route.pairs.buf, route.pairs.off, 3);
    e.setBuffer(m.desc_buf, 0, 4);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 5);
    e.setBuffer(sc.x_rot_g.buf, sc.x_rot_g.off, 6);
    e.setBuffer(sc.x_rot_u.buf, sc.x_rot_u.off, 7);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(call.k / 128, max_slots, 1), mtl.Size.of(32, 1, 1));
}

/// Dispatches Gate/Up (split `m1` + concurrent `multi` when `rows > 1`) -> Reduce/SwiGLU -> Down -> Reduce!
pub fn encodeAfterPrepX(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    m: *const tfq6w.Layer,
    route: ex.Route,
    sc: ScratchRefs,
    eout: ctx_.Ref,
    call: ex.Call,
    swiglu_lim: f32,
) void {
    const args = makeArgs(call, swiglu_lim);
    const max_slots = @min(args.n_pairs, call.experts);

    // 2. Wave 14: Lean m2 (rows==2), lean m23 (rows==3, zero n_tok==4 bloat!), mu (rows>=4) before m1!
    const gu_pipes: []const mtl.Pipeline = if (call.rows == 1)
        &.{p.gu_8sg_m1}
    else if (call.rows == 2)
        &.{ p.gu_8sg_m2, p.gu_8sg_m1 }
    else if (call.rows == 3)
        &.{ p.gu_8sg_m23, p.gu_8sg_m1 }
    else
        &.{ p.gu_8sg_mu, p.gu_8sg_m1 };
    for (gu_pipes) |pipe| {
        e.setPipeline(pipe);
        e.setBuffer(m.shard_buf, @intCast(m.off_weights), 0);
        e.setBuffer(m.shard_buf, @intCast(m.off_scales), 1);
        e.setBuffer(m.desc_buf, 0, 2);
        e.setBuffer(route.slots.buf, route.slots.off, 3);
        e.setBuffer(route.nslots.buf, route.nslots.off, 4);
        e.setBuffer(sc.x_rot_g.buf, sc.x_rot_g.off, 5);
        e.setBuffer(sc.x_rot_u.buf, sc.x_rot_u.off, 6);
        e.setBuffer(sc.part_gu.buf, sc.part_gu.off, 7);
        e.setValue(args, 8);
        e.dispatchGroups(mtl.Size.of(call.n / 16, 1, 2 * max_slots), mtl.Size.of(256, 1, 1));
    }
    e.barrier();

    // 3. Fused Split-K reduce + FWHT-128 (*sv) + clamped SwiGLU * route_w + BF16 + (*su_d) + Down FWHT-128!
    const n_rb_n = call.n / 128;
    e.setPipeline(p.gu_reduce);
    e.setBuffer(sc.part_gu.buf, sc.part_gu.off, 0);
    e.setBuffer(route.pairs.buf, route.pairs.off, 1);
    e.setBuffer(route.ids.buf, route.ids.off, 2);
    e.setBuffer(route.weights.buf, route.weights.off, 3);
    e.setBuffer(m.desc_buf, 0, 4);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 5);
    e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(n_rb_n, args.n_pairs, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    // 4. Wave 14: Lean m2 (rows==2), lean m23 (rows==3), mu (rows>=4) before m1!
    const dn_pipes: []const mtl.Pipeline = if (call.rows == 1)
        &.{p.down_tr8_ks6_m1}
    else if (call.rows == 2)
        &.{ p.down_tr8_ks6_m2, p.down_tr8_ks6_m1 }
    else if (call.rows == 3)
        &.{ p.down_tr8_ks6_m23, p.down_tr8_ks6_m1 }
    else
        &.{ p.down_tr8_ks6_mu, p.down_tr8_ks6_m1 };
    for (dn_pipes) |pipe| {
        e.setPipeline(pipe);
        e.setBuffer(m.shard_buf, @intCast(m.off_weights), 0);
        e.setBuffer(m.shard_buf, @intCast(m.off_scales), 1);
        e.setBuffer(m.desc_buf, 0, 2);
        e.setBuffer(route.slots.buf, route.slots.off, 3);
        e.setBuffer(route.nslots.buf, route.nslots.off, 4);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 5);
        e.setBuffer(sc.part_dn.buf, sc.part_dn.off, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(call.k / 16, 1, max_slots), mtl.Size.of(192, 1, 1));
    }
    e.barrier();
    const n_rb_k = call.k / 128;
    e.setPipeline(p.down_reduce);
    e.setBuffer(sc.part_dn.buf, sc.part_dn.off, 0);
    e.setBuffer(route.pairs.buf, route.pairs.off, 1);
    e.setBuffer(route.ids.buf, route.ids.off, 2);
    e.setBuffer(m.desc_buf, 0, 3);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 4);
    e.setBuffer(eout.buf, eout.off, 5);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(n_rb_k, args.n_pairs, 1), mtl.Size.of(32, 1, 1));
}

const Tfq6CombArgs = extern struct {
    K: u32,
    rows: u32,
    topk: u32,
    per_group: u32,
    n_pairs: u32,
    ks_dn: u32,
};

/// Wave 9 fused path: gate/up -> swiglu -> down_tr8_ks6 -> fused down_reduce_combpost (kills eout + combpost + 1
pub fn encodeAfterPrepXJoined(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    m: *const tfq6w.Layer,
    route: ex.Route,
    sc: ScratchRefs,
    sout: ctx_.Ref,
    j: moe.Join,
    call: ex.Call,
    swiglu_lim: f32,
) void {
    const max_slots = @min(call.experts, call.rows * call.topk);
    const args = Args{
        .K = call.k,
        .N = call.n,
        .topk = call.topk,
        .n_pairs = call.rows * call.topk,
        .ks_gu = 1,
        .ks_dn = 1,
        .swiglu_lim = swiglu_lim,
    };

    const gu_pipes: []const mtl.Pipeline = if (call.rows == 1)
        &.{p.gu_8sg_m1}
    else if (call.rows == 2)
        &.{ p.gu_8sg_m2, p.gu_8sg_m1 }
    else if (call.rows == 3)
        &.{ p.gu_8sg_m23, p.gu_8sg_m1 }
    else
        &.{ p.gu_8sg_mu, p.gu_8sg_m1 };
    for (gu_pipes) |pipe| {
        e.setPipeline(pipe);
        e.setBuffer(m.shard_buf, @intCast(m.off_weights), 0);
        e.setBuffer(m.shard_buf, @intCast(m.off_scales), 1);
        e.setBuffer(m.desc_buf, 0, 2);
        e.setBuffer(route.slots.buf, route.slots.off, 3);
        e.setBuffer(route.nslots.buf, route.nslots.off, 4);
        e.setBuffer(sc.x_rot_g.buf, sc.x_rot_g.off, 5);
        e.setBuffer(sc.x_rot_u.buf, sc.x_rot_u.off, 6);
        e.setBuffer(sc.part_gu.buf, sc.part_gu.off, 7);
        e.setValue(args, 8);
        e.dispatchGroups(mtl.Size.of(call.n / 16, 1, 2 * max_slots), mtl.Size.of(256, 1, 1));
    }
    e.barrier();

    const n_rb_n = call.n / 128;
    e.setPipeline(p.gu_reduce);
    e.setBuffer(sc.part_gu.buf, sc.part_gu.off, 0);
    e.setBuffer(route.pairs.buf, route.pairs.off, 1);
    e.setBuffer(route.ids.buf, route.ids.off, 2);
    e.setBuffer(route.weights.buf, route.weights.off, 3);
    e.setBuffer(m.desc_buf, 0, 4);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 5);
    e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(n_rb_n, args.n_pairs, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    const dn_pipes: []const mtl.Pipeline = if (call.rows == 1)
        &.{p.down_tr8_ks6_m1}
    else if (call.rows == 2)
        &.{ p.down_tr8_ks6_m2, p.down_tr8_ks6_m1 }
    else if (call.rows == 3)
        &.{ p.down_tr8_ks6_m23, p.down_tr8_ks6_m1 }
    else
        &.{ p.down_tr8_ks6_mu, p.down_tr8_ks6_m1 };
    for (dn_pipes) |pipe| {
        e.setPipeline(pipe);
        e.setBuffer(m.shard_buf, @intCast(m.off_weights), 0);
        e.setBuffer(m.shard_buf, @intCast(m.off_scales), 1);
        e.setBuffer(m.desc_buf, 0, 2);
        e.setBuffer(route.slots.buf, route.slots.off, 3);
        e.setBuffer(route.nslots.buf, route.nslots.off, 4);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 5);
        e.setBuffer(sc.part_dn.buf, sc.part_dn.off, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(call.k / 16, 1, max_slots), mtl.Size.of(192, 1, 1));
    }
    e.barrier();

    const cargs = Tfq6CombArgs{
        .K = call.k,
        .rows = call.rows,
        .topk = call.topk,
        .per_group = ex.perGroup(call),
        .n_pairs = args.n_pairs,
        .ks_dn = 1,
    };
    e.setPipeline(p.down_combpost);
    e.setBuffer(sc.part_dn.buf, sc.part_dn.off, 0);
    e.setBuffer(route.where.buf, route.where.off, 1);
    e.setBuffer(route.ids.buf, route.ids.off, 2);
    e.setBuffer(m.desc_buf, 0, 3);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 4);
    e.setBuffer(sout.buf, sout.off, 5);
    e.setBuffer(j.res.buf, j.res.off, 6);
    e.setBuffer(j.post.buf, j.post.off, 7);
    e.setBuffer(j.comb.buf, j.comb.off, 8);
    e.setBuffer(j.out.buf, j.out.off, 9);
    e.setValue(cargs, 10);
    e.dispatchGroups(mtl.Size.of(call.k / 128, call.rows, 1), mtl.Size.of(192, 1, 1));
}

/// Dispatches all TFQ routed-expert kernels for `call.rows` tokens -> `eout`.
pub fn encodeRouted(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    m: *const tfq6w.Layer,
    hn2: ctx_.Ref,
    route: ex.Route,
    sc: ScratchRefs,
    eout: ctx_.Ref,
    call: ex.Call,
    swiglu_lim: f32,
) void {
    encodePrepX(p, e, m, hn2, route, sc, call, swiglu_lim);
    e.barrier();
    encodeAfterPrepX(p, e, m, route, sc, eout, call, swiglu_lim);
}

/// Full decode/DSpark MoE layer over TFQ routed experts, native FP8 shared expert, and fused join.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, m: *const tfq6w.Layer, sh: moe.Shape, j: moe.Join, fin: ?f.Mix) !void {
    const tp = if (x.p.tfq6) |*q| q else return error.TfqPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const rt: g.Route = .{ .logits = s.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = s.image, .picks = s.picks, .weights = s.wts };

    if (sh.plan) |pp| {
        // Wave 1: gate+route+plan concurrently with shared FP8 w1+w3
        if (sh.plan_256 != null and sh.experts <= 512 and R <= 64) {
            g.gatePlan256(sh.plan_256.?, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        } else {
            g.gatePlan(pp, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        }
        try moe.sharedUp(x, e, w, s.hq2);
        e.barrier();
        // Wave 2: shared SwiGLU concurrently with TFQ prep_x (mixFinish runs in Wave 3).
        f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
        encodePrepX(tp, e, m, s.hq2, route, s.tfq6, call, c.swiglu_limit);
        e.barrier();
        // Wave 3+: mixFinish and shared w2 concurrently with TFQ gate/up, SwiGLU, down, and fused combpost.
        if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
        try x.proj(e, s.sactq, w.shared[1], s.sout, false);
        encodeAfterPrepXJoined(tp, e, m, route, s.tfq6, s.sout, j, call, c.swiglu_limit);
        return;
    }

    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try moe.sharedUp(x, e, w, s.hq2);
    e.barrier();
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    e.barrier();
    ex.plan(&x.p.experts, e, route, call);
    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
    e.barrier();
    encodeRouted(tp, e, m, s.hq2, route, s.tfq6, s.eout, call, c.swiglu_limit);
    e.barrier();
    moe.join(x, e, sh, j, call);
}

const Tfq6PfArgs = extern struct {
    k: u32,
    n: u32,
    topk: u32,
    n_pairs: u32,
    max_tiles: u32,
    swiglu_lim: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub fn hasPrefillNax(p: *const Pipelines) bool {
    return p.pf_tiles != null and p.pf_gu_nax != null and p.pf_down_nax != null;
}

/// Selects the A8 NAX prefill path only when the layer uses A8 activations, rows > 64, and NAX pipes exist.
pub fn canUsePrefillNax(m: *const tfq6w.Layer, rows: u32, p: *const Pipelines) bool {
    return m.all_a8 and rows > 64 and hasPrefillNax(p);
}

/// Metal 4 NAX grouped A8 TFQ MoE prefill: tiles -> fused GU+SwiGLU+ActQ -> Down -> eout.
pub fn encodePrefillTiles(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    route: ex.Route,
    tiles: ctx_.Ref,
) void {
    e.setPipeline(p.pf_tiles.?);
    e.setBuffer(route.slots.buf, route.slots.off, 0);
    e.setBuffer(route.nslots.buf, route.nslots.off, 1);
    e.setBuffer(tiles.buf, tiles.off, 2);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodePrefillGuNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    m: *const tfq6w.Layer,
    x_bf16: ctx_.Ref,
    route: ex.Route,
    tiles: ctx_.Ref,
    act_buf: ctx_.Ref,
    call: ex.Call,
    swiglu_lim: f32,
) void {
    const n_pairs = call.rows * call.topk;
    const max_tiles = n_pairs / 64 + @min(call.experts, n_pairs);
    const act_sc_off = act_buf.off + std.mem.alignForward(usize, @as(usize, n_pairs) * call.n, 256);
    const args = Tfq6PfArgs{
        .k = call.k,
        .n = call.n,
        .topk = call.topk,
        .n_pairs = n_pairs,
        .max_tiles = max_tiles,
        .swiglu_lim = swiglu_lim,
    };
    e.setPipeline(p.pf_gu_nax.?);
    e.setBuffer(m.shard_buf, @intCast(m.off_weights), 0);
    e.setBuffer(m.shard_buf, @intCast(m.off_scales), 1);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 2);
    e.setBuffer(m.desc_buf, 0, 3);
    e.setBuffer(tiles.buf, tiles.off, 4);
    e.setBuffer(route.pairs.buf, route.pairs.off, 5);
    e.setBuffer(route.weights.buf, route.weights.off, 6);
    e.setBuffer(x_bf16.buf, x_bf16.off, 7);
    e.setBuffer(act_buf.buf, act_buf.off, 8);
    e.setBuffer(act_buf.buf, act_sc_off, 9);
    e.setValue(args, 10);
    e.dispatchGroups(mtl.Size.of(call.n / 128, max_tiles, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodePrefillDownNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    m: *const tfq6w.Layer,
    tiles: ctx_.Ref,
    act_buf: ctx_.Ref,
    eout: ctx_.Ref,
    call: ex.Call,
    swiglu_lim: f32,
) void {
    const n_pairs = call.rows * call.topk;
    const max_tiles = n_pairs / 64 + @min(call.experts, n_pairs);
    const act_sc_off = act_buf.off + std.mem.alignForward(usize, @as(usize, n_pairs) * call.n, 256);
    const args = Tfq6PfArgs{
        .k = call.k,
        .n = call.n,
        .topk = call.topk,
        .n_pairs = n_pairs,
        .max_tiles = max_tiles,
        .swiglu_lim = swiglu_lim,
    };
    e.setPipeline(p.pf_down_nax.?);
    e.setBuffer(m.shard_buf, @intCast(m.off_weights), 0);
    e.setBuffer(m.shard_buf, @intCast(m.off_scales), 1);
    e.setBuffer(m.shard_buf, @intCast(m.off_su_sv), 2);
    e.setBuffer(m.desc_buf, 0, 3);
    e.setBuffer(tiles.buf, tiles.off, 4);
    e.setBuffer(act_buf.buf, act_buf.off, 5);
    e.setBuffer(act_buf.buf, act_sc_off, 6);
    e.setBuffer(eout.buf, eout.off, 7);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(call.k / 128, max_tiles, 1), mtl.Size.of(256, 1, 1));
}

test "dsv41 tfq moe: Args ABI and scratch layout sizing" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Tfq6PfArgs));
    var off: usize = 0;
    const refs = layoutScratch(undefined, &off, 4, 8, 5120, 2304);
    try std.testing.expect(refs.x_rot_g.off % 256 == 0);
    try std.testing.expect(refs.part_dn.off > refs.part_gu.off);
    try std.testing.expect(off > refs.part_dn.off);
    var dummy_obj: u8 = 0;
    const dummy_pipe: mtl.Pipeline = .{ .id = @ptrCast(&dummy_obj) };
    var pipes: Pipelines = undefined;
    pipes.pf_tiles = dummy_pipe;
    pipes.pf_gu_nax = dummy_pipe;
    pipes.pf_down_nax = dummy_pipe;
    var a16_layer: tfq6w.Layer = undefined;
    a16_layer.all_a8 = false;
    var a8_layer: tfq6w.Layer = undefined;
    a8_layer.all_a8 = true;
    try std.testing.expect(!canUsePrefillNax(&a16_layer, 256, &pipes) and !canUsePrefillNax(&a8_layer, 64, &pipes));
    try std.testing.expect(canUsePrefillNax(&a8_layer, 65, &pipes));
    inline for (.{ "pf_tiles", "pf_gu_nax", "pf_down_nax" }) |field| {
        @field(pipes, field) = null;
        try std.testing.expect(!canUsePrefillNax(&a8_layer, 65, &pipes));
        @field(pipes, field) = dummy_pipe;
    }
    const Dev = struct {
        ok: bool,
        pub fn tensorUnits(s: @This()) bool {
            return s.ok;
        }
    };
    const Fake = struct {
        pub fn init(_: Dev, _: void, _: []const u8, _: bool) !@This() {
            return .{};
        }
    };
    try std.testing.expect(Pipelines.loadOptionalNax(Fake, Dev{ .ok = false }, {}, "nax") == null);
    try std.testing.expect(Pipelines.loadOptionalNax(Fake, Dev{ .ok = true }, {}, "nax") != null);
}
