//! One GLM-5.3 layer for a window of lane rows on one Mac: attention with its indexer, then the MLP or the experts.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const op = @import("../../core/exlr8_projection.zig");
const dg = @import("../../core/exlr8_dense_gpu.zig");
pub const pp = @import("../../core/exlr8_prompt.zig");
const exl3_proj = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const wt = @import("weights.zig");
const w_exl3 = @import("weights_exl3.zig");
const pack = ex.pack;
const Ref = kn.Ref;

pub const Kernels = struct {
    k: kn.Pipelines,
    op: op.Pipelines,
    dg: dg.Pipelines,
    pp: pp.Pipelines,
    exl3: exl3_proj.Pipelines,
    /// The rope's 32 inverse frequencies, fp32.
    inv: mtl.Buffer,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, c: *const cfg.Config) !Kernels {
        const inv = try device.buffer(c.rope / 2 * 4, mtl.ResourceOptions.shared);
        for (inv.slice(f32, c.rope / 2), 0..) |*v, i| {
            v.* = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.rope))));
        }
        return .{ .k = try kn.Pipelines.load(gpa, device, c.experts, c.hidden, c.topk), .op = try op.Pipelines.load(device), .dg = try dg.Pipelines.load(device), .pp = try pp.Pipelines.load(gpa, device), .exl3 = try exl3_proj.Pipelines.load(device), .inv = inv };
    }

    pub fn deinit(k: *Kernels) void {
        k.k.deinit();
        k.op.deinit();
        k.dg.deinit();
        k.pp.deinit();
        k.exl3.deinit();
        k.inv.deinit();
    }
};

/// A layer on the GPU with its dense dispatch groups and its caches (latent and rope keys; index keys when full).
pub const Layer = struct {
    w: wt.Layer,
    k: gpu.Packed,
    groups: [10]gpu.Groups,
    cache: mtl.Buffer,
    index_cache: ?mtl.Buffer,
    /// The experts' tables for the jobs kernel (EXLR8 MoE layers).
    desc: ?mtl.Buffer = null,
    /// Resident EXL3 routed experts and descriptor tables (EXL3 MoE layers).
    exl3: ?w_exl3.Exl3Experts = null,
    /// When true, `cache` stores 648 B/row FP8 latent + BF16 RoPE and `index_cache` stores 132 B/row FP8 keys.
    kv_fp8: bool = false,

    pub const kv_row_bf16: usize = 576 * 2;
    pub const kv_row_fp8: usize = 648;
    pub const idx_row_bf16: usize = 128 * 2;
    pub const idx_row_fp8: usize = 132;

    pub const x_g = 0;
    pub const uv_g = 1;
    pub const q_b_g = 2;
    pub const wq_b_g = 3;
    pub const o_g = 4;
    pub const router_g = 5;
    pub const eh_g = 6;
    pub const mlp_gate_g = 7;
    pub const mlp_up_g = 8;
    pub const mlp_down_g = 9;

    fn one(r: anytype) pack.Range {
        return switch (r) {
            .rows => |x| .{ .lo = x.job, .hi = x.job + 1 },
            .trellis => .{ .lo = 0, .hi = 0 },
        };
    }

    /// `storage`: private for serving; shared lets a check read the caches back.
    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, w: wt.Layer, p: *const pack.Pack, slots: u32, context: u32, storage: usize) !Layer {
        return initWithExl3(gpa, device, w, null, p, slots, context, storage, false);
    }

    pub fn initWithExl3(gpa: std.mem.Allocator, device: mtl.Device, w: wt.Layer, exl3_experts: ?w_exl3.Exl3Experts, p: *const pack.Pack, slots: u32, context: u32, storage: usize, kv_fp8: bool) !Layer {
        const a = w.attn;
        var d: [10]pack.Range = @splat(.{ .lo = 0, .hi = 0 });
        d[x_g] = a.x_jobs;
        d[uv_g] = a.uv_jobs;
        d[q_b_g] = one(a.q_b);
        if (a.wq_b) |r| d[wq_b_g] = .{ .lo = r.job, .hi = r.job + 1 };
        d[o_g] = one(a.o);
        switch (w.mlp) {
            .dense => |m| {
                d[mlp_gate_g] = one(m.gate);
                d[mlp_up_g] = one(m.up);
                d[mlp_down_g] = one(m.down);
            },
            .moe => |m| d[router_g] = .{ .lo = m.router.job, .hi = m.router.job + 1 },
            .exl3_moe => |m| {
                d[router_g] = .{ .lo = m.router.job, .hi = m.router.job + 1 };
                d[mlp_gate_g] = .{ .lo = m.shared_gate.job, .hi = m.shared_gate.job + 1 };
                d[mlp_up_g] = .{ .lo = m.shared_up.job, .hi = m.shared_up.job + 1 };
                d[mlp_down_g] = .{ .lo = m.shared_down.job, .hi = m.shared_down.job + 1 };
            },
        }
        if (w.mtp) |t| d[eh_g] = one(t.eh);
        var l: Layer = .{ .w = w, .k = undefined, .groups = undefined, .cache = undefined, .index_cache = null, .exl3 = exl3_experts, .kv_fp8 = kv_fp8 };
        l.k = try gpu.Packed.init(gpa, device, p, &d, &l.groups);
        const kv_row = if (kv_fp8) kv_row_fp8 else kv_row_bf16;
        const idx_row = if (kv_fp8) idx_row_fp8 else idx_row_bf16;
        l.cache = try device.buffer(@as(usize, slots) * context * kv_row, storage);
        if (w.full) l.index_cache = try device.buffer(@as(usize, slots) * context * idx_row, storage);
        if (w.mlp == .moe) l.desc = try descs(device, w.mlp.moe);
        return l;
    }

    fn descs(device: mtl.Device, m: wt.Moe) !mtl.Buffer {
        const b = try device.buffer(m.experts.len * @sizeOf(kn.ExpertDesc), mtl.ResourceOptions.shared);
        for (b.slice(kn.ExpertDesc, m.experts.len), m.experts) |*d, x| {
            d.* = .{ .down_k = x.down[0].k, .down_base = x.down_base, .down_suh = x.down_suh, .down_block = x.down[0].block };
            for (0..wt.max_halves) |h| {
                d.gate_k[h] = x.gate[h].k;
                d.gate_base[h] = x.gate_base[h];
                d.gate_chan[h] = x.gate[h].chan;
                d.gate_block[h] = x.gate[h].block;
                d.up_k[h] = x.up[h].k;
                d.up_base[h] = x.up_base[h];
                d.up_chan[h] = x.up[h].chan;
                d.up_block[h] = x.up[h].block;
            }
        }
        return b;
    }

    pub fn deinit(l: *Layer, gpa: std.mem.Allocator) void {
        if (l.w.mlp == .moe) gpa.free(l.w.mlp.moe.experts);
        l.k.deinit(gpa);
        l.cache.deinit();
        if (l.index_cache) |b| b.deinit();
        if (l.desc) |b| b.deinit();
        if (l.exl3) |*x| x.deinit();
    }
};

fn ref(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

fn rowsOf(s: *const gpu.Scratch) Ref {
    return .{ .buf = s.rows, .off = s.rows_off };
}

/// Dispatch dense projection via M5 NAX split-K when available (and not overridden by GLM_DENSE_LEGACY), else EXLR8 dense.
pub fn projectDense(K: *const Kernels, e: mtl.ComputeEncoder, x: Ref, k: *const gpu.Packed, g: gpu.Groups, y: Ref, rows: u32, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (K.k.dense_m5_1 != null and rows <= 16 and @import("sys").c.getenv("GLM_DENSE_LEGACY") == null) {
        kn.denseM5(&K.k, e, x, k.dense(g), y, rows, x_stride, y_stride, y_f32);
        return;
    }
    try dg.encodeProject(&K.dg, e, x, k.denseFor(g, rows), y, rows, x_stride, y_stride, y_f32);
}

/// y (y_stride apart) = x (x_stride apart) times the linear's slice; a trellis one rotates x into `rot` first.
pub fn linear(K: *const Kernels, L: *const Layer, e: mtl.ComputeEncoder, l: pack.Linear, g: gpu.Groups, x: Ref, x_stride: usize, rot: Ref, y: Ref, y_stride: usize, rows: u32) !void {
    switch (l) {
        .rows => try projectDense(K, e, x, &L.k, g, y, rows, x_stride, y_stride, true),
        .trellis => |t| {
            try op.encodeRotate(&K.op, e, x, L.k.signs, L.k.halves, rot, .{ .rows = rows, .x_stride = @intCast(x_stride), .x_f32 = 1, .r_stride = t.in, .sign = t.sign, .scale = t.scale }, t.in / 128, 1, null);
            e.barrier();
            try op.encodeProject(&K.op, e, rot, L.k.trellis(t), y, rows, t.in, y_stride, true, null);
        },
    }
}

/// h += y's `parts`, s.x = rms(h) w_in (parts null: `x` is normed), attention into `out`; full layers list keys.
pub fn attention(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, last_pos: u32, parts: ?u32, x: Ref, out: Ref) !void {
    const nh = c.localHeads();
    const a = L.w.attn;
    const hid = c.hidden;
    if (parts) |n| {
        kn.addRms(&K.k, e, ref(s.h), ref(s.y), L.k.at(L.w.in_norm), .{ .width = hid, .x_stride = hid, .y_stride = hid, .parts = n, .part_stride = gpu.max_rows * hid, .eps = c.eps }, ref(s.x), rows);
        e.barrier();
    }
    try projectDense(K, e, if (parts != null) ref(s.x) else x, &L.k, L.groups[Layer.x_g], ref(s.proj), rows, hid, wt.proj_width, true);
    e.barrier();
    const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = nh * c.qHead(), .kvb_bf16 = @intFromBool(a.kvb_bf16), .kv_fp8 = @intFromBool(L.kv_fp8), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
    var mp = ma;
    mp.q_stride = c.q_lora;
    kn.prep(&K.k, e, ref(s.proj), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(K.inv), rowsOf(s), mp, ref(s.q_resid), ref(L.cache));
    const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s.context, .proj_stride = wt.proj_width, .k_col = wt.wk_col, .w_col = wt.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s.context, .kv_fp8 = @intFromBool(L.kv_fp8), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    if (L.w.full) kn.indexKey(&K.k, e, ref(s.proj), L.k.at(a.k_norm), L.k.at(a.k_bias), ref(K.inv), rowsOf(s), ia, ref(L.index_cache.?));
    e.barrier();
    try linear(K, L, e, a.q_b, L.groups[Layer.q_b_g], ref(s.q_resid), c.q_lora, ref(s.rot), ref(s.q), nh * c.qHead(), rows);
    if (L.w.full) try projectDense(K, e, ref(s.q_resid), &L.k, L.groups[Layer.wq_b_g], ref(s.qidx), rows, c.q_lora, c.i_heads * c.i_dim, true);
    e.barrier();
    if (L.w.full) kn.indexTopk(&K.k, e, ref(s.qidx), ref(s.proj), ref(L.index_cache.?), rowsOf(s), ia, ref(s.score), ref(K.inv), ref(s.keys), last_pos);
    kn.absorb(&K.k, e, ref(s.q), L.k.bytes, rowsOf(s), ma, ref(s.qlat), ref(s.qrope), ref(K.inv));
    e.barrier();
    kn.attend(&K.k, e, ref(s.qlat), ref(s.qrope), rowsOf(s), ref(s.keys), ref(L.cache), ma, ref(s.partial), ref(s.olat));
    e.barrier();
    try projectDense(K, e, ref(s.olat), &L.k, L.groups[Layer.uv_g], ref(s.o), rows, nh * c.kv_lora, nh * c.v_dim, true);
    e.barrier();
    try linear(K, L, e, a.o, L.groups[Layer.o_g], ref(s.o), nh * c.v_dim, ref(s.rot), out, hid, rows);
}

/// h += y's `parts` (attention's partial sums, in rank order), x = rms(h) w_post.
pub fn postNorm(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, parts: u32) void {
    const hid = c.hidden;
    kn.addRms(&K.k, e, ref(s.h), ref(s.y), L.k.at(L.w.post_norm), .{ .width = hid, .x_stride = hid, .y_stride = hid, .parts = parts, .part_stride = gpu.max_rows * hid, .eps = c.eps }, ref(s.x), rows);
}

/// The dense MLP (layers before the first MoE layer) of x into `out`: this Mac's gate and up rows, its down inputs.
pub fn denseMlp(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const m = L.w.mlp.dense;
    const n = c.localDense();
    try linear(K, L, e, m.gate, L.groups[Layer.mlp_gate_g], x, c.hidden, ref(s.rot), ref(s.gu), 2 * n, rows);
    try linear(K, L, e, m.up, L.groups[Layer.mlp_up_g], x, c.hidden, ref(s.rot), .{ .buf = s.gu, .off = n * 4 }, 2 * n, rows);
    e.barrier();
    kn.siluMul(&K.k, e, ref(s.gu), .{ .width = n, .x_stride = 2 * n, .y_stride = n }, ref(s.act), rows);
    e.barrier();
    try linear(K, L, e, m.down, L.groups[Layer.mlp_down_g], ref(s.act), n, ref(s.rot), out, c.hidden, rows);
}

/// The router's logits of x (1-16 rows), the top-k with weights into `pick` and `wts` (null: the scratch's route).
pub fn route(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, pick: ?Ref, wts: ?Ref) !void {
    const bias = switch (L.w.mlp) {
        .moe => |m| m.bias,
        .exl3_moe => |m| m.bias,
        .dense => unreachable,
    };
    try projectDense(K, e, x, &L.k, L.groups[Layer.router_g], ref(s.logits), rows, c.hidden, c.experts, true);
    e.barrier();
    const r = s.route;
    kn.route_select(e, K.k.select, ref(s.logits), L.k.at(bias), c.routed_scale, rows, .{ 0, c.experts }, kn.RouteOutputs(Ref){ .pick = pick orelse ref(r[0]), .wts = wts orelse ref(r[1]), .ids = ref(r[2]), .members = ref(r[3]), .count = ref(r[4]), .mine = ref(r[5]), .theirs = ref(r[6]), .counts = ref(r[7]), .word = ref(r[8]) });
}

/// The experts of x into s.y from jobs already in s.moe_jobs (gate/up first, then down) and their tables.
pub fn experts(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, gu_jobs: usize, down_jobs: usize, out: Ref) !void {
    const m = L.w.mlp.moe;
    const hid = c.hidden;
    const loc = c.localHalves() * 128;
    const P = rows * gpu.slots;
    const job_size = @sizeOf(ex.job.Job);
    try op.encodeRotate(&K.op, e, ref(s.x), L.k.signs, L.k.halves, ref(s.rot), .{ .rows = rows, .x_stride = hid, .x_f32 = 1, .r_stride = hid, .sign = m.signs }, hid / 128, 1, null);
    e.barrier();
    const t: op.Tables = .{ .weights = L.k.bytes, .bases = L.k.bases, .halves = L.k.halves, .signs = L.k.signs, .jobs = s.moe_jobs, .count = gu_jobs };
    try op.encodeProject(&K.op, e, ref(s.rot), t, ref(s.gu), rows, hid, 2 * loc, true, ref(s.members));
    e.barrier();
    kn.siluMul(&K.k, e, ref(s.gu), .{ .width = loc, .x_stride = 2 * loc, .y_stride = loc }, ref(s.act), P);
    e.barrier();
    try op.encodeRotate(&K.op, e, ref(s.act), L.k.signs, L.k.halves, ref(s.arot), .{ .rows = rows, .x_stride = gpu.slots * loc, .x_f32 = 1, .r_stride = gpu.slots * loc, .slot_cols = loc, .scales = 1, .row_slots = gpu.slots }, loc / 128, gpu.slots, ref(s.suh));
    e.barrier();
    var td = t;
    td.count = down_jobs;
    td.jobs_off = gu_jobs * job_size;
    try op.encodeProject(&K.op, e, ref(s.arot), td, ref(s.z), rows, loc, hid, true, ref(s.members));
    e.barrier();
    try op.encodeCombine(&K.op, e, ref(s.z), ref(s.wts), ref(s.sv), L.k.halves, L.k.signs, out, .{ .rows = rows, .slots = gpu.slots, .z_stride = gpu.slots * hid, .y_stride = hid, .y_f32 = 1, .sign = m.signs + hid, .z_slot = hid, .per_row = 1 }, hid / 128);
}

/// The experts of x into s.y with jobs the GPU writes from the route (after `route`, on the same encoder).
pub fn expertsGpu(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, out: Ref) !void {
    const m = L.w.mlp.moe;
    const hid = c.hidden;
    const loc = c.localHalves() * 128;
    const P = rows * gpu.slots;
    e.barrier();
    kn.moeJobs(&K.k, e, s.route, .{ .buf = L.desc.? }, .{ .rows = rows, .halves = c.localHalves(), .topk = c.topk, .slots = gpu.slots, .gu_cap = gpu.gu_cap }, ref(s.moe_jobs), ref(s.members), ref(s.wts), ref(s.sv), ref(s.suh), ref(s.dispatch));
    try op.encodeRotate(&K.op, e, ref(s.x), L.k.signs, L.k.halves, ref(s.rot), .{ .rows = rows, .x_stride = hid, .x_f32 = 1, .r_stride = hid, .sign = m.signs }, hid / 128, 1, null);
    e.barrier();
    // The split rule's count: at most each pick its own expert, the shared one too, gate and up, this Mac's halves.
    const gu_most = (@min(rows * c.topk, c.experts) + 1) * 2 * c.localHalves();
    const t: op.Tables = .{ .weights = L.k.bytes, .bases = L.k.bases, .halves = L.k.halves, .signs = L.k.signs, .jobs = s.moe_jobs, .count = gu_most, .blocks = hid / 128 };
    try op.encodeProjectIndirect(&K.op, e, ref(s.rot), t, ref(s.gu), rows, hid, 2 * loc, true, ref(s.members), ref(s.dispatch));
    e.barrier();
    kn.siluMul(&K.k, e, ref(s.gu), .{ .width = loc, .x_stride = 2 * loc, .y_stride = loc }, ref(s.act), P);
    e.barrier();
    try op.encodeRotate(&K.op, e, ref(s.act), L.k.signs, L.k.halves, ref(s.arot), .{ .rows = rows, .x_stride = gpu.slots * loc, .x_f32 = 1, .r_stride = gpu.slots * loc, .slot_cols = loc, .scales = 1, .row_slots = gpu.slots }, loc / 128, gpu.slots, ref(s.suh));
    e.barrier();
    var td = t;
    td.jobs_off = gpu.gu_cap * @sizeOf(ex.job.Job);
    td.blocks = loc / 128;
    try op.encodeProjectIndirect(&K.op, e, ref(s.arot), td, ref(s.z), rows, loc, hid, true, ref(s.members), .{ .buf = s.dispatch, .off = 16 });
    e.barrier();
    try op.encodeCombine(&K.op, e, ref(s.z), ref(s.wts), ref(s.sv), L.k.halves, L.k.signs, out, .{ .rows = rows, .slots = gpu.slots, .z_stride = gpu.slots * hid, .y_stride = hid, .y_f32 = 1, .sign = m.signs + hid, .z_slot = hid, .per_row = 1 }, hid / 128);
}

/// Fused router + shared MLP + M5 NAX EXL3 routed experts for 1-16 decode rows.
pub fn routeAndExpertsExl3(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const exm = &(L.exl3 orelse return error.MissingGlmExperts);
    const use_m5 = exm.fast_m5 and K.k.exl3_gu2_m5 != null and c.experts <= 256 and @import("sys").c.getenv("GLM_EXL3_LEGACY") == null;
    if (!use_m5) {
        try route(K, L, s, e, c, rows, x, null, null);
        return expertsExl3(K, L, s, e, c, rows, out);
    }

    const hid = c.hidden;
    const inter = c.moe_inter;
    const pairs: u32 = rows * c.topk;
    const bias = L.w.mlp.exl3_moe.bias;
    exm.useResources(e);

    // Stage 1: Router logits + shared gate + shared up (all read x, no barriers between them)
    try projectDense(K, e, x, &L.k, L.groups[Layer.router_g], ref(s.logits), rows, hid, c.experts, true);
    try projectDense(K, e, x, &L.k, L.groups[Layer.mlp_gate_g], ref(s.gu), rows, hid, 2 * inter, true);
    try projectDense(K, e, x, &L.k, L.groups[Layer.mlp_up_g], .{ .buf = s.gu, .off = inter * 4 }, rows, hid, 2 * inter, true);
    e.barrier();

    // Stage 2: Route select + shared SwiGLU (independent, run together)
    const r = s.route;
    kn.route_select(e, K.k.select, ref(s.logits), L.k.at(bias), c.routed_scale, rows, .{ 0, c.experts }, kn.RouteOutputs(Ref){ .pick = ref(r[0]), .wts = ref(r[1]), .ids = ref(r[2]), .members = ref(r[3]), .count = ref(r[4]), .mine = ref(r[5]), .theirs = ref(r[6]), .counts = ref(r[7]), .word = ref(r[8]) });
    kn.siluMul(&K.k, e, ref(s.gu), .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, ref(s.act), rows);
    e.barrier();

    // Stage 3: EXL3 expert grouping + EXL3 gate/up rotate_in (independent)
    kn.exl3Group256(&K.k, e, ref(r[0]), ref(s.exl3_counts), ref(s.exl3_members), ref(s.exl3_meta), .{
        .pairs = pairs,
        .cap = gpu.max_rows,
        .experts = c.experts,
        .gu_tiles = inter / 32,
        .down_tiles = hid / 32,
    });
    kn.exl3RotateInGu(&K.k, e, x, ref(r[0]), ref(exm.descs[0]), ref(exm.descs[1]), ref(s.exl3_rot_g), ref(s.exl3_rot_u), .{
        .k = hid,
        .pairs = pairs,
        .topk = c.topk,
    });
    e.barrier();

    // Stage 4: Fused M5 NAX gate + up matmul AND shared_down concurrently (both finish before down_combine)
    try projectDense(K, e, ref(s.act), &L.k, L.groups[Layer.mlp_down_g], ref(s.exl3_shared), rows, inter, hid, true);
    kn.exl3MatmulGu2M5(&K.k, e, ref(s.exl3_rot_g), ref(s.exl3_rot_u), ref(exm.descs[0]), ref(exm.descs[1]), ref(s.exl3_counts), ref(s.exl3_members), s.exl3_meta, ref(s.exl3_gate), ref(s.exl3_up), .{
        .k = hid,
        .n = inter,
        .cap = gpu.max_rows,
        .experts = c.experts,
    }, rows);
    e.barrier();

    // Stage 5: Fused gate/up rotate_out + unclamped SwiGLU + down rotate_in
    kn.exl3SwigluRot(&K.k, e, ref(s.exl3_gate), ref(s.exl3_up), ref(exm.descs[0]), ref(exm.descs[1]), ref(exm.descs[2]), ref(r[0]), ref(s.exl3_rot_d), .{
        .inter = inter,
        .pairs = pairs,
    });
    e.barrier();

    // Stage 6: M5 NAX down matmul (indirect dispatch over active experts)
    kn.exl3MatmulDownM5(&K.k, e, ref(s.exl3_rot_d), ref(exm.descs[2]), ref(s.exl3_counts), ref(s.exl3_members), s.exl3_meta, ref(s.exl3_down), .{
        .k = inter,
        .n = hid,
        .cap = gpu.max_rows,
        .experts = c.experts,
    }, rows);
    e.barrier();

    // Stage 7: Fused down rotate_out + weighted combine + shared expert add
    kn.exl3DownCombine(&K.k, e, ref(s.exl3_down), ref(exm.descs[2]), ref(r[0]), ref(r[1]), ref(s.exl3_shared), out, .{
        .hidden = hid,
        .rows = rows,
        .topk = c.topk,
    });
}

/// EXL3 routed experts + BF16 shared expert for 1-16 decode rows (after `route`, on the same encoder).
pub fn expertsExl3(K: *const Kernels, L: *const Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, out: Ref) !void {
    const exm = &(L.exl3 orelse return error.MissingGlmExperts);
    const hid = c.hidden;
    const inter = c.moe_inter;
    const count: usize = @as(usize, rows) * c.topk;
    e.barrier();
    exm.useResources(e);

    // 1. Shared expert (BF16 dense kernels) -> s.exl3_shared
    try dg.encodeProject(&K.dg, e, ref(s.x), L.k.denseFor(L.groups[Layer.mlp_gate_g], rows), ref(s.gu), rows, hid, 2 * inter, true);
    try dg.encodeProject(&K.dg, e, ref(s.x), L.k.denseFor(L.groups[Layer.mlp_up_g], rows), .{ .buf = s.gu, .off = inter * 4 }, rows, hid, 2 * inter, true);
    kn.f32ToBf16(&K.k, e, ref(s.x), .{ .width = hid, .x_stride = hid, .y_stride = hid }, ref(s.exl3_x_bf16), rows);
    e.barrier();
    kn.siluMul(&K.k, e, ref(s.gu), .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, ref(s.act), rows);
    e.barrier();
    try dg.encodeProject(&K.dg, e, ref(s.act), L.k.denseFor(L.groups[Layer.mlp_down_g], rows), ref(s.exl3_shared), rows, inter, hid, true);
    e.barrier();

    // 2. Routed EXL3 gate & up projections
    const pick_view: exl3_proj.View = .{ .buffer = s.route[0] };
    const scratch_view: exl3_proj.View = .{ .buffer = s.exl3_scratch };
    try exl3_proj.encodeIndexedRoute32(&K.exl3, e, exm.gate(), .{ .buffer = s.exl3_x_bf16 }, .{ .buffer = s.exl3_gate }, scratch_view, .{
        .count = count,
        .x_stride = hid,
        .y_stride = inter,
        .output = .f32,
        .routes = .{ .ids = pick_view, .repeat = c.topk },
    });
    try exl3_proj.encodeIndexedRoute32(&K.exl3, e, exm.up(), .{ .buffer = s.exl3_x_bf16 }, .{ .buffer = s.exl3_up }, scratch_view, .{
        .count = count,
        .x_stride = hid,
        .y_stride = inter,
        .output = .f32,
        .routes = .{ .ids = pick_view, .repeat = c.topk },
    });

    // 3. Unclamped SwiGLU -> BF16 activations for EXL3 down
    kn.exl3SiluMulBf16(&K.k, e, ref(s.exl3_gate), ref(s.exl3_up), .{ .width = inter, .x_stride = inter, .y_stride = inter }, ref(s.exl3_act_bf16), @intCast(count));
    e.barrier();

    // 4. Routed EXL3 down projection
    try exl3_proj.encodeIndexedRoute32(&K.exl3, e, exm.down(), .{ .buffer = s.exl3_act_bf16 }, .{ .buffer = s.exl3_down }, scratch_view, .{
        .count = count,
        .x_stride = inter,
        .y_stride = hid,
        .output = .f32,
        .routes = .{ .ids = pick_view, .repeat = 1 },
    });

    // 5. Weighted combine of routed outputs + shared expert output -> out
    kn.exl3Combine(&K.k, e, ref(s.exl3_down), ref(s.route[1]), ref(s.exl3_shared), .{ .width = hid, .x_stride = hid, .y_stride = hid, .parts = c.topk }, out, rows);
}
