//! Gemma 4 26B-A4B MoE CUDA kernels, scratch, layer dispatch, fused head argmax, and Blackwell sm_120 flags.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));
const solo = @import("cuda_solo.zig");
const layer_input = @import("cuda_layer_input.zig");

const Affine4 = cuda.qlinear.Affine4;
const Plan = cuda.grouped.Plan;

/// Dynamic shared memory for Pre64 prompt expert kernels (3 stages * 816 uint4 = 39,168 B).
pub const prefill_smem: u32 = 39_168;
/// Dynamic shared memory for fused head + softcap + argmax Stage 1 (LaneTile<64, 16, 64, 1, 4, 8>).
pub const head_smem: u32 = cuda.qlinear.group_smem;
/// Upper bound on persistent CTAs for Stage 1 of fused head + argmax (caps head_picks scratch bytes).
pub const max_head_blocks: usize = 512;
/// sizeof(tf_gemma4_head::PartPick) = { float val, u32 token, u32 nonfinite }.
pub const part_pick_bytes: usize = 12;

/// Blackwell capability flags: GB10 (sm_121) keeps cluster PDL; RTX 5090 (sm_120) unlocks split-K PDL + 2048 solo.
pub const BlackwellFlags = struct {
    gb10: bool,
    sm120: bool,
    half_prompt: bool,
    wide_verify: bool,
    pdl_split: bool,
    default_chunk_solo: usize,
};

pub fn blackwellFlags(cap: u32) BlackwellFlags {
    const gb10 = cap == 121;
    const sm120 = cap == 120;
    return .{
        .gb10 = gb10,
        .sm120 = sm120,
        .half_prompt = sm120,
        .wide_verify = sm120,
        .pdl_split = sm120,
        .default_chunk_solo = solo.defaultRows(cap),
    };
}

/// BF16-rounded hidden_size ** -0.5 router pre-scale scalar matching MLX / HF Gemma4TextRouter.
pub fn rootSize(hidden: usize) f32 {
    return layer_input.scalar(1.0 / @sqrt(@as(f64, @floatFromInt(hidden))));
}

/// Decode expert warp-per-CTA selector: 1 warp/CTA when units <= 4*SMs (saturates RTX 5090 at M=1), else 4 warps/CTA.
pub fn selectDecodeWarps(max_items: usize, nb: usize, sms: usize) usize {
    return if (max_items * nb <= 4 * @max(sms, 1)) 1 else 4;
}

fn int(v: usize) c_int {
    return @intCast(v);
}

fn u(v: usize) u32 {
    return @intCast(v);
}

/// Device scratch owned by Model for MoE layers (all zero when !geo.isMoe()).
pub const Scratch = struct {
    router_in: u64 = 0,
    router_xs: u64 = 0,
    moe_in: u64 = 0,
    scores: u64 = 0,
    picks: u64 = 0,
    wts: u64 = 0,
    mid: u64 = 0,
    out: u64 = 0,
    plan: Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 },
};

/// Allocate (or plan-count) all MoE scratch buffers for up to `r` rows.
pub fn allocScratch(m: anytype, r: usize) !Scratch {
    const geo = m.geo;
    const h = geo.hidden;
    const e = geo.num_experts;
    const k = geo.top_k_experts;
    const ni = geo.moe_intermediate;
    const pairs = r * k;
    const max_it = cuda.grouped.maxItems(pairs, e, 16);
    const nblk = (pairs + cuda.grouped.small - 1) / cuda.grouped.small;
    return .{
        .router_in = try m.alloc(r * h * 2),
        .router_xs = try m.alloc(r * (h / 64) * 4),
        .moe_in = try m.alloc(r * h * 2),
        .scores = try m.alloc(r * e * 2),
        .picks = try m.alloc(pairs * 4),
        .wts = try m.alloc(pairs * 4),
        .mid = try m.alloc(pairs * ni * 2),
        .out = try m.alloc(pairs * h * 2),
        .plan = .{
            .members = try m.alloc(pairs * 4),
            .items = try m.alloc(max_it * 3 * 4),
            .counts = try m.alloc(8),
            .rank = try m.alloc(pairs * 4),
            .hist = try m.alloc(nblk * e * 4),
        },
    };
}

/// Loaded CUDA modules and functions for Gemma 4 26B-A4B MoE and Wave 3 fused head + argmax.
pub const MoeKernels = struct {
    mods: [3]cuda.Module,
    prep_fn: cuda.Function,
    router_bf16_fn: cuda.Function,
    topk_fn: cuda.Function,
    up_w1_fn: cuda.Function,
    up_w4_fn: cuda.Function,
    down_w1_fn: cuda.Function,
    down_w4_fn: cuda.Function,
    pre_up_fn: cuda.Function,
    pre_down_fn: cuda.Function,
    combine_tail_fn: cuda.Function,
    head_part_fn: cuda.Function,
    head_reduce_fn: cuda.Function,
    pack_fn: cuda.Function,
    plan: cuda.grouped.Router,
    sms: usize,
    resident_w1: [2]usize,
    resident_w4: [2]usize,
    head_blocks: usize,

    pub fn load(d: *const cuda.Driver, sms: usize) !MoeKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: MoeKernels = undefined;
        const images = [_][]const u8{ cuda.kernels.gemma4_moe, cuda.kernels.experts, cuda.kernels.experts_pack };
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*mod| mod.unload();
        for (images, 0..) |img, i| {
            k.mods[i] = try cuda.Module.load(d, img);
            loaded += 1;
        }
        k.prep_fn = try k.mods[0].function("tf_gemma4_moe_prep");
        k.router_bf16_fn = try k.mods[0].function("tf_gemma4_router_bf16");
        k.topk_fn = try k.mods[0].function("tf_gemma4_router_topk");
        k.up_w1_fn = try k.mods[0].function("tf_gemma4_moe_up_w1");
        k.up_w4_fn = try k.mods[0].function("tf_gemma4_moe_up_w4");
        k.down_w1_fn = try k.mods[0].function("tf_gemma4_moe_down_w1");
        k.down_w4_fn = try k.mods[0].function("tf_gemma4_moe_down_w4");
        k.pre_up_fn = try k.mods[0].function("tf_gemma4_moe_pre_up");
        k.pre_down_fn = try k.mods[0].function("tf_gemma4_moe_pre_down");
        k.combine_tail_fn = try k.mods[0].function("tf_gemma4_moe_combine_tail");
        k.head_part_fn = try k.mods[0].function("tf_gemma4_head_argmax_part");
        k.head_reduce_fn = try k.mods[0].function("tf_gemma4_head_argmax_reduce");
        k.pack_fn = try k.mods[2].function(cuda.experts.Affine4Experts.symbols.pack);
        k.plan = try cuda.grouped.Router.resolve(k.mods[1]);
        try k.pre_up_fn.allowDynamicShared(prefill_smem);
        try k.pre_down_fn.allowDynamicShared(prefill_smem);
        try k.head_part_fn.allowDynamicShared(head_smem);
        k.sms = sms;
        k.resident_w1 = .{ @max(1, try k.up_w1_fn.occupancy(32, 0)) * sms, @max(1, try k.down_w1_fn.occupancy(32, 0)) * sms };
        k.resident_w4 = .{ @max(1, try k.up_w4_fn.occupancy(128, 0)) * sms, @max(1, try k.down_w4_fn.occupancy(128, 0)) * sms };
        k.head_blocks = @min(max_head_blocks, @max(1, try k.head_part_fn.occupancy(128, head_smem)) * sms);
        return k;
    }

    pub fn unload(k: *MoeKernels) void {
        for (&k.mods) |*mod| mod.unload();
    }

    /// Pack 3D MLX 4-bit g64 expert weights into [E][n/32][k/64][m][288] u32 interleaved blocks.
    pub fn packInto(k: *const MoeKernels, s: cuda.Stream, words: u64, scales: u64, biases: u64, out: u64, count: usize, n: usize, kk: usize, m: usize, mi: usize) !void {
        const kg = kk / 64;
        const nb = n / 32;
        var a: cuda.Args = .{};
        for ([_]u64{ words, scales, biases, out }) |v| a.add(v);
        for ([_]usize{ n, kk / 8, kg, nb, m, mi }) |v| a.add(int(v));
        try cuda.launch.launch(k.pack_fn, .{ .grid = .{ .x = u(kg), .y = u(nb), .z = u(count) }, .block = .{ .x = 288 } }, s, &a);
    }

    /// Fused unweighted RMSNorm + root_size * router.scale (+ 64-group sums) and pre_feedforward_layernorm_2.
    pub fn prep(k: *const MoeKernels, s: cuda.Stream, h: u64, w_rscale: u64, w_pre2: u64, router_in: u64, router_xs: u64, moe_in: u64, rows: usize, width: usize, root_size: f32, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ h, w_rscale, w_pre2, router_in, router_xs, moe_in }) |v| a.add(v);
        a.add(int(width));
        a.add(root_size);
        a.add(eps);
        try cuda.launch.launch(k.prep_fn, .{ .grid = .{ .x = u(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Exact BF16 router matmul fallback when router.proj is unquantized BF16.
    pub fn routerBf16(k: *const MoeKernels, s: cuda.Stream, x: u64, w: u64, scores: u64, rows: usize, width: usize, experts: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, scores }) |v| a.add(v);
        for ([_]usize{ rows, width, experts }) |v| a.add(int(v));
        try cuda.launch.launch(k.router_bf16_fn, .{ .grid = .{ .x = u((experts + 3) / 4), .y = u(rows) }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Exact fp32 softmax + top-K (ties to lower id) + renorm * per_expert_scale (+ fused M=1 routing plan).
    pub fn topk(k: *const MoeKernels, s: cuda.Stream, scores: u64, per_expert_scale: u64, picks: u64, wts: u64, plan: ?Plan, rows: usize, experts: usize, top_k: usize) !void {
        const fuse = rows == 1 and plan != null;
        var a: cuda.Args = .{};
        for ([_]u64{
            scores,
            per_expert_scale,
            picks,
            wts,
            if (fuse) plan.?.members else 0,
            if (fuse) plan.?.items else 0,
            if (fuse) plan.?.counts else 0,
        }) |v| a.add(v);
        for ([_]usize{ rows, experts, top_k }) |v| a.add(int(v));
        try cuda.launch.launch(k.topk_fn, .{ .grid = .{ .x = u((rows + 3) / 4) }, .block = .{ .x = 128 } }, s, &a);
    }

    fn expertArgs(x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize) cuda.Args {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(int(x_stride));
        a.add(int(slots));
        a.add(w);
        a.add(int(kg));
        a.add(int(nb));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(int(n));
        return a;
    }

    /// Grouped 4-bit g64 GeGLU up experts (decode w1/w4 or 64-pair prompt tile, 0-ULP row-invariant).
    pub fn expertsUp(k: *const MoeKernels, s: cuda.Stream, prompt: bool, x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, max_items: usize) !void {
        if (max_items == 0) return;
        var a = expertArgs(x, x_stride, slots, w, kg, nb, p, out, n);
        if (prompt) {
            const grid = max_items * ((nb + 1) / 2);
            return cuda.launch.launch(k.pre_up_fn, .{ .grid = .{ .x = u(grid) }, .block = .{ .x = 256 }, .shared = prefill_smem }, s, &a);
        }
        const warps = selectDecodeWarps(max_items, nb, k.sms);
        const f = if (warps == 1) k.up_w1_fn else k.up_w4_fn;
        const res = if (warps == 1) k.resident_w1[0] else k.resident_w4[0];
        const grid = @min((max_items * nb + warps - 1) / warps, res);
        try cuda.launch.launch(f, .{ .grid = .{ .x = u(grid) }, .block = .{ .x = u(warps * 32) } }, s, &a);
    }

    /// Grouped 4-bit g64 BF16 down experts (decode w1/w4 or 64-pair prompt tile, 0-ULP row-invariant).
    pub fn expertsDown(k: *const MoeKernels, s: cuda.Stream, prompt: bool, x: u64, x_stride: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, max_items: usize) !void {
        if (max_items == 0) return;
        var a = expertArgs(x, x_stride, 0, w, kg, nb, p, out, n);
        if (prompt) {
            const grid = max_items * ((nb + 3) / 4);
            return cuda.launch.launch(k.pre_down_fn, .{ .grid = .{ .x = u(grid) }, .block = .{ .x = 256 }, .shared = prefill_smem }, s, &a);
        }
        const warps = selectDecodeWarps(max_items, nb, k.sms);
        const f = if (warps == 1) k.down_w1_fn else k.down_w4_fn;
        const res = if (warps == 1) k.resident_w1[1] else k.resident_w4[1];
        const grid = @min((max_items * nb + warps - 1) / warps, res);
        try cuda.launch.launch(f, .{ .grid = .{ .x = u(grid) }, .block = .{ .x = u(warps * 32) } }, s, &a);
    }

    /// Fused expert weighted combine + post_ff_norm_1/2 + add + post_ff_norm + residual + scalar + next input_norm.
    pub fn combineTail(k: *const MoeKernels, s: cuda.Stream, y_dense: u64, y_moe: u64, wts: u64, res: u64, w_post1: u64, w_post2: u64, w_post: u64, scalar: u64, w_next: u64, h_out: u64, y_next: u64, xs_next: u64, rows: usize, width: usize, top_k: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ y_dense, y_moe, wts, res, w_post1, w_post2, w_post, scalar, w_next, h_out, y_next, xs_next }) |v| a.add(v);
        a.add(int(width));
        a.add(int(top_k));
        a.add(eps);
        try cuda.launch.launch(k.combine_tail_fn, .{ .grid = .{ .x = u(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Fused V=262,144 affine-4 lm_head + softcap + argmax (zero logit buffer write/read, sk == 1 0-ULP bit-exact).
    pub fn headArgmax(k: *const MoeKernels, s: cuda.Stream, x: u64, xs: u64, head: Affine4, parts: u64, picks: u64, rows: usize, cap: f32, pdl: bool) !void {
        if (rows == 0 or rows > 16 or cuda.qlinear.splitK(head.n, head.k) != 1) return error.WindowTooWide;
        const tiles = (head.n + 63) / 64;
        const grid = @min(tiles, @max(1, @min(k.head_blocks, max_head_blocks)));
        var a: cuda.Args = .{};
        for ([_]u64{ x, xs, head.w, head.s, head.b, parts }) |v| a.add(v);
        for ([_]usize{ rows, head.n, head.k, head.npad }) |v| a.add(int(v));
        a.add(cap);
        try cuda.launch.launch(k.head_part_fn, .{ .grid = .{ .x = u(grid) }, .block = .{ .x = 128 }, .shared = head_smem, .pdl = pdl }, s, &a);
        var b: cuda.Args = .{};
        b.add(parts);
        b.add(picks);
        b.add(int(grid));
        try cuda.launch.launch(k.head_reduce_fn, .{ .grid = .{ .x = u(rows) }, .block = .{ .x = 256 } }, s, &b);
    }
};

/// Execute Gemma 4 26B-A4B's routed MoE branch and parallel dense+MoE residual tail after dense mlp.down_proj.
pub fn runLayer(m: anytype, k: anytype, s: cuda.Stream, l: anytype, next_norm: u64, rows: usize, prompt: bool) !void {
    const ml = l.moe.?;
    const geo = m.geo;
    const h = geo.hidden;
    const e = geo.num_experts;
    const top_k = geo.top_k_experts;
    const ni = geo.moe_intermediate;
    const x = m.s;
    const ms = x.moe;
    try k.moe.prep(s, x.h[1], ml.router_scale, ml.pre_ff_2, ms.router_in, ms.router_xs, ms.moe_in, rows, h, rootSize(h), cfg.eps);
    if (ml.router == .bf) {
        try k.moe.routerBf16(s, ms.router_in, ml.router.bf.w, ms.scores, rows, h, e);
    } else try m.project(k, s, ml.router, ms.router_in, ms.router_xs, ms.scores, rows, prompt);
    try k.moe.topk(s, ms.scores, ml.per_expert_scale, ms.picks, ms.wts, if (rows == 1) ms.plan else null, rows, e, top_k);
    const pairs = rows * top_k;
    const tile: usize = if (prompt) 64 else 16;
    if (rows > 1) try k.moe.plan.route(s, ms.picks, pairs, e, tile, ms.plan);
    const max_items = if (rows == 1) top_k else cuda.grouped.maxItems(pairs, e, tile);
    try k.moe.expertsUp(s, prompt, ms.moe_in, h, top_k, ml.experts_up, h / 64, ni / 32, ms.plan, ms.mid, ni, max_items);
    try k.moe.expertsDown(s, prompt, ms.mid, ni, ml.experts_down, ni / 64, h / 32, ms.plan, ms.out, h, max_items);
    try k.moe.combineTail(s, x.y, ms.out, ms.wts, x.h[1], ml.post_ff_1, ml.post_ff_2, l.post_feedforward, l.scalar, next_norm, x.h[0], x.n, x.xs, rows, h, top_k, cfg.eps);
}

/// Host reference for Gemma 4 top-K routing: fp32 softmax, top-K (ties to lower id), renorm * per_expert_scale.
pub fn routeHost(scores: []const f32, per_expert_scale: []const f32, picks: []i32, weights: []f32) void {
    std.debug.assert(scores.len == per_expert_scale.len and picks.len == weights.len and picks.len <= scores.len);
    var mx: f32 = -std.math.inf(f32);
    for (scores) |v| mx = @max(mx, v);
    var probs: [cfg.moe26b.num_experts]f32 = undefined;
    std.debug.assert(scores.len <= probs.len);
    var sum: f32 = 0;
    for (scores, 0..) |v, i| {
        probs[i] = @exp(v - mx);
        sum += probs[i];
    }
    for (probs[0..scores.len]) |*p| p.* /= sum;
    var top_sum: f32 = 0;
    for (picks, weights) |*id_out, *w_out| {
        var bv: f32 = -std.math.inf(f32);
        var bi: usize = std.math.maxInt(usize);
        for (probs[0..scores.len], 0..) |p, i| {
            if (bi == std.math.maxInt(usize) or p > bv) {
                bv = p;
                bi = i;
            }
        }
        id_out.* = @intCast(bi);
        w_out.* = bv;
        top_sum += bv;
        probs[bi] = -std.math.inf(f32);
    }
    for (picks, weights) |id, *w| w.* = (w.* / top_sum) * per_expert_scale[@intCast(id)];
}
