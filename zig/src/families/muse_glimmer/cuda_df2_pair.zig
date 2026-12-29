//! Two streams' DFlash-2 draft trees or chains in one 32-row pass, for a ModelOpt NVFP4 target and assistant.
const std = @import("std");
const cuda = @import("cuda");
const be = @import("lanes").backend;
const df2 = @import("cuda_dflash2.zig");
const df2k = @import("cuda_df2_kernels.zig");
const mat = @import("cuda_df2_mat.zig");
const wts = @import("cuda_weights.zig");
const tree_mod = @import("cuda_tree.zig");
const backend = @import("cuda_backend.zig");

const DConfig = df2.DConfig;
const Drafter = df2.Drafter;

/// Streams a shared pass drafts for, and the draft block each brings.
pub const width: u32 = 2;
pub const block: u32 = 16;
const drafts: u32 = block - 1;

/// One stream's side of a pass: its KV ring slot, pending token, that token's position and its tree (null: a chain).
pub const Side = struct { slot: u32, anchor: u32, pos0: u64, tree: ?tree_mod.TreeParams = null };
/// What a replayed graph reads fresh, uploaded in one copy before each pass.
pub const Inputs = extern struct { pos0: [width]i64, anchor: [width]u32, tree: [width]tree_mod.TreeParams };
/// What the walks write: each stream's tokens, and a tree walk's parents with its node count in the last word.
pub const Outputs = extern struct { tokens: [width][drafts]u32, parents: [width][block]i32 };
/// What a side drafted: a tree's `count` nodes with their parents, or (0) the chain of every token.
pub const Drafted = struct { count: usize = 0, tokens: [drafts]u32 = @splat(0), parents: [drafts]i32 = @splat(-1) };
pub const Drafts = [width]Drafted;

/// The pass's own buffers: device addresses, or each one's bytes in sizes().
const Scratch = struct {
    in_dev: u64,
    x: u64,
    h: u64,
    dyn: u64,
    c16: u64,
    q: u64,
    k: u64,
    v: u64,
    attn_out: u64,
    o: u64,
    mlp_gate: u64,
    mlp_up: u64,
    mlp_act: u64,
    logits: u64,
    sg_h: u64,
    p1_v: u64,
    p1_i: u64,
    uv: u64,
    ui: u64,
    out: u64,
};
const buffers = @typeInfo(Scratch).@"struct".field_names;

fn sizes(c: DConfig) Scratch {
    const rows: u64 = width * block;
    const heads: u64 = width * drafts;
    const h = rows * c.hidden * 2;
    const inter = rows * c.intermediate * 2;
    const part = heads * df2k.topk_chunks * df2k.topk_k * 4;
    const top = heads * df2k.topk_k * 4;
    return .{
        .in_dev = @sizeOf(Inputs),
        .x = h,
        .h = h,
        .dyn = rows * c.convDynDim() * 2,
        .c16 = h,
        .q = rows * c.qDim() * 2,
        .k = rows * c.kvDim() * 2,
        .v = rows * c.kvDim() * 2,
        .attn_out = rows * c.qDim() * 2,
        .o = h,
        .mlp_gate = inter,
        .mlp_up = inter,
        .mlp_act = inter,
        .logits = heads * c.vocab * 4,
        .sg_h = heads * c.sel_rank * 2,
        .p1_v = part,
        .p1_i = part,
        .uv = top,
        .ui = top,
        .out = @sizeOf(Outputs),
    };
}

/// Device bytes a Pair holds.
pub fn scratchBytes(c: DConfig) u64 {
    const s = sizes(c);
    var total: u64 = 0;
    inline for (buffers) |f| total += std.mem.alignForward(u64, @field(s, f), 256);
    return total;
}

/// Whether two streams' drafts may share a pass: NVFP4 rows keep their bits at any row count, cuBLASLt's may not.
pub fn takes(clusters: bool, target_nvfp4: bool, c: DConfig) bool {
    return clusters and target_nvfp4 and c.quant == .modelopt_nvfp4 and c.block_size == block;
}

pub const Pair = struct {
    buf: cuda.DeviceBuffer,
    sc: Scratch,
    host: Inputs = undefined,
    passes: u64 = 0,

    pub fn init(d: *const cuda.Driver, c: DConfig) !Pair {
        var p: Pair = .{ .buf = try cuda.DeviceBuffer.alloc(d, scratchBytes(c)), .sc = sizes(c) };
        var next = p.buf.ptr;
        inline for (buffers) |f| {
            const at_ = next;
            next += std.mem.alignForward(u64, @field(p.sc, f), 256);
            @field(p.sc, f) = at_;
        }
        return p;
    }

    pub fn deinit(p: *Pair) void {
        p.buf.free();
        p.* = undefined;
    }

    /// The 32-row pass. NVFP4 projections, norms and glue take both blocks; what reads a stream's own state runs apart.
    fn encode(p: *const Pair, dr: *const Drafter, s: cuda.Stream, w: *const wts.Weights, slots: [width]u32, trees: bool) !void {
        const c = dr.c;
        const sc = p.sc;
        const rows = width * block;
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const DYN = c.convDynDim();
        const groups = c.convGroups();
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        for (0..width) |i| try dr.block.run(s, &dr.mats, w, p.anchor(i), at(sc.x, i, block, H, 2), H, block, c.mask_token_id);
        for (dr.layers, dr.kc, dr.vc) |ly, kc, vc| {
            try dr.base_ops.launchPlainRmsNorm(s, rows, sc.x, false, ly.in_norm, sc.h, H, c.rms_norm_eps, .bf16);
            // the kernels' own `block` starts each stream's causal convolution afresh at its row 0
            try dense(dr, s, sc.h, ly.aconv_proj, sc.dyn, block, DYN, H);
            try dr.df_ops.launchConvPrep(s, sc.h, sc.dyn, ly.aconv_base, sc.c16, rows, H, block, groups, c.conv_k);
            try dr.mats.run(s, sc.c16, ly.q_proj, sc.q, rows, Q, H, false);
            try dr.mats.run(s, sc.c16, ly.k_proj, sc.k, rows, KV, H, false);
            try dr.mats.run(s, sc.c16, ly.v_proj, sc.v, rows, KV, H, false);
            for (slots, 0..) |slot, i| {
                const q = at(sc.q, i, block, Q, 2);
                try dr.df_ops.launchQkNormRopeKv(s, q, at(sc.k, i, block, KV, 2), at(sc.v, i, block, KV, 2), ly.q_norm, ly.k_norm, kc, vc, p.pos0(i), block, c.n_heads, c.n_kv, slot, dr.ring_size, 1, c.rms_norm_eps, c.rope_theta);
                try dr.df_ops.launchAttn(s, q, kc, vc, at(sc.attn_out, i, block, Q, 2), p.pos0(i), block, c.n_heads, c.n_kv, slot, c.sliding_window, dr.ring_size, sm_scale);
            }
            try dr.mats.run(s, sc.attn_out, ly.o_proj, sc.o, rows, H, Q, false);
            try dr.df_ops.launchConvFinishAdd(s, sc.x, sc.o, sc.dyn, ly.aconv_base, rows, H, block, groups, c.conv_k);

            try dr.base_ops.launchPlainRmsNorm(s, rows, sc.x, false, ly.post_norm, sc.h, H, c.rms_norm_eps, .bf16);
            try dense(dr, s, sc.h, ly.mconv_proj, sc.dyn, block, DYN, H);
            try dr.df_ops.launchConvPrep(s, sc.h, sc.dyn, ly.mconv_base, sc.c16, rows, H, block, groups, c.conv_k);
            const nv = dr.mats.nv_ops orelse return error.BuiltWithoutKernels;
            try nv.linear().decodeMany(s, &.{ ly.mlp_gate.nv, ly.mlp_up.nv }, .{ .x = sc.c16, .part = dr.mats.part }, &.{ sc.mlp_gate, sc.mlp_up }, rows);
            try dr.base_ops.launchSwiglu(s, sc.mlp_gate, sc.mlp_up, sc.mlp_act, @as(u64, rows) * I, .bf16);
            try dr.mats.run(s, sc.mlp_act, ly.mlp_down, sc.o, rows, H, I, false);
            try dr.df_ops.launchConvFinishAdd(s, sc.x, sc.o, sc.dyn, ly.mconv_base, rows, H, block, groups, c.conv_k);
        }
        // each stream's 15 mask rows, packed so the head and the top-k take 30 rows without the anchors'
        for (0..width) |i| {
            const masks = at(sc.x, i, block, H, 2) + @as(u64, H) * 2;
            try dr.base_ops.launchPlainRmsNorm(s, drafts, masks, false, dr.norm, at(sc.h, i, drafts, H, 2), H, c.rms_norm_eps, .bf16);
        }
        const head: mat.MatRef = .{ .nv = (w.nvfp4 orelse return error.UnsupportedDtype).lm_head };
        try dr.mats.run(s, sc.h, head, sc.logits, width * drafts, c.vocab, H, true);
        try dense(dr, s, sc.h, dr.sel_proj, sc.sg_h, drafts, c.sel_rank, H);
        try dr.df_ops.launchTopk(s, sc.logits, sc.p1_v, sc.p1_i, sc.uv, sc.ui, c.vocab, width * drafts, dr.out_mult, dr.softcap);
        for (0..width) |i| try p.walk(dr, s, i, trees);
    }

    /// Stream `i`'s walk over its own candidates and selector rows, which stay until the next pass.
    fn walk(p: *const Pair, dr: *const Drafter, s: cuda.Stream, i: usize, tree: bool) !void {
        const c = dr.c;
        const uv = at(p.sc.uv, i, drafts, df2k.topk_k, 4);
        const ui = at(p.sc.ui, i, drafts, df2k.topk_k, 4);
        const sg_h = at(p.sc.sg_h, i, drafts, c.sel_rank, 2);
        const out = p.sc.out + @offsetOf(Outputs, "tokens") + i * @sizeOf([drafts]u32);
        if (!tree) return dr.df_ops.launchWalk(s, uv, ui, sg_h, dr.pred_cb, dr.succ_cb, p.anchor(i), out, drafts, c.sel_rank, c.sel_top_k, c.vocab);
        const params = p.sc.in_dev + @offsetOf(Inputs, "tree") + i * @sizeOf(tree_mod.TreeParams);
        const parents = p.sc.out + @offsetOf(Outputs, "parents") + i * @sizeOf([block]i32);
        try tree_mod.launchTreeWalk(dr.df_ops.tree_walk, s, uv, ui, sg_h, dr.pred_cb, dr.succ_cb, p.anchor(i), params, out, parents, drafts, c.sel_rank, c.sel_top_k, c.vocab);
    }

    fn pos0(p: *const Pair, i: usize) u64 {
        return p.sc.in_dev + @offsetOf(Inputs, "pos0") + i * @sizeOf(i64);
    }

    fn anchor(p: *const Pair, i: usize) u64 {
        return p.sc.in_dev + @offsetOf(Inputs, "anchor") + i * @sizeOf(u32);
    }

    /// Run one shared pass, through its slots' captured graph when graphs are on, and read what each side drafted.
    pub fn run(p: *Pair, dr: *Drafter, s: cuda.Stream, w: *const wts.Weights, sides: [width]Side, use_graph: bool) !Drafts {
        const slots = [width]u32{ sides[0].slot, sides[1].slot };
        if (slots[0] == slots[1] or @max(slots[0], slots[1]) >= dr.slots) return error.BadWindow;
        const trees = sides[0].tree != null or sides[1].tree != null;
        for (sides, 0..) |side, i| {
            p.host.pos0[i] = @intCast(side.pos0);
            p.host.anchor[i] = side.anchor;
            // beside a tree, a side without one walks no node and takes its chain below
            p.host.tree[i] = side.tree orelse .{ .max_nodes = 0 };
        }
        try dr.d.check(dr.d.api.cuMemcpyHtoDAsync_v2(p.sc.in_dev, &p.host, @sizeOf(Inputs), s.handle), "cuMemcpyHtoDAsync");
        try p.launch(dr, s, w, slots, trees, use_graph);
        var got = try p.read(dr, s);
        var out: Drafts = @splat(.{});
        if (trees) {
            for (&out, p.host.tree, got.parents) |*o, tr, words| o.count = @intCast(std.math.clamp(words[drafts], 0, @min(tr.max_nodes, drafts)));
            // an empty walk's chain comes from the candidates this pass left, without a second pass
            for (out, 0..) |o, i| if (o.count == 0) try p.walk(dr, s, i, false);
            if (out[0].count == 0 or out[1].count == 0) got = try p.read(dr, s);
        }
        for (&out, got.tokens, got.parents) |*o, tokens, words| {
            const n = if (o.count > 0) o.count else drafts;
            @memcpy(o.tokens[0..n], tokens[0..n]);
            @memcpy(o.parents[0..o.count], words[0..o.count]);
        }
        p.passes += 1;
        return out;
    }

    fn read(p: *const Pair, dr: *const Drafter, s: cuda.Stream) !Outputs {
        var got: Outputs = undefined;
        try s.synchronize();
        try cuda.memory.download(dr.d, p.sc.out, std.mem.asBytes(&got));
        return got;
    }

    /// As the stock drafter: a new slot pair runs eagerly, which also makes the cuBLASLt plans, and is then captured.
    fn launch(p: *const Pair, dr: *Drafter, s: cuda.Stream, w: *const wts.Weights, slots: [width]u32, trees: bool, use_graph: bool) !void {
        const graphs = &dr.draft_graphs;
        if (!use_graph or !graphs.enabled) return p.encode(dr, s, w, slots, trees);
        const key: df2.DraftGraphKey = .{ .slot = slots[0], .beside = slots[1], .verify_ids = 0, .verify_pos = 0, .use_tree = trees };
        graphs.tick += 1;
        if (graphs.find(key)) |hit| {
            hit.used = graphs.tick;
            graphs.replays += 1;
            return hit.exec.launchOn(s);
        }
        try p.encode(dr, s, w, slots, trees);
        try s.synchronize();
        const exec = p.capture(dr, s, w, slots, trees) catch |err| {
            if (err != error.GraphNotPermitted) return err;
            graphs.enabled = false;
            return;
        };
        graphs.allocVictim().* = .{ .valid = true, .key = key, .exec = exec, .used = graphs.tick };
        graphs.captures += 1;
    }

    fn capture(p: *const Pair, dr: *const Drafter, s: cuda.Stream, w: *const wts.Weights, slots: [width]u32, trees: bool) !cuda.graph.Exec {
        try cuda.graph.beginCapture(s, .relaxed);
        p.encode(dr, s, w, slots, trees) catch |err| {
            var aborted = cuda.graph.endCapture(s) catch null;
            if (aborted) |*g| g.deinit();
            return err;
        };
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        return g.instantiate();
    }
};

/// A BF16 projection by the stock pass's own cuBLASLt plan, once a stream: another row count may round differently.
fn dense(dr: *const Drafter, s: cuda.Stream, x: u64, w: u64, out: u64, rows: u32, n: u32, k: u32) !void {
    for (0..width) |i| try dr.lin.project(s, rows, at(x, i, rows, k, 2), w, at(out, i, rows, n, 2), n, k, false);
}

/// The address of stream `i`'s first row in a buffer of `rows` rows a stream, `cols` elements of `elem` bytes each.
fn at(base: u64, i: usize, rows: u32, cols: u32, elem: u64) u64 {
    return base + @as(u64, i) * rows * cols * elem;
}

const Planned = struct { lanes: [width]*backend.Lane, sides: [width]Side };

/// The shared pass for exactly two drafting requests with no other live stream; null leaves them to the stock loop.
fn plan(x: *backend.MuseGlimmer, requests: []const be.DraftRequest) ?Planned {
    if (requests.len != width or x.lanes_map.count() != width) return null;
    var got: Planned = undefined;
    for (requests, &got.lanes, &got.sides) |r, *l, *side| {
        // whatever the stock loop would refuse is left for it to refuse
        if (r.depth == 0 or r.lanes != null) return null;
        l.* = x.lanes_map.getPtr(r.stream) orelse return null;
        const anchor = x.draftAnchor(r) catch return null;
        side.* = .{ .slot = @intCast(l.*.slot), .anchor = anchor, .pos0 = r.position - 1 };
        const nodes = x.engine.treeNodes(side.pos0, @min(r.depth, drafts), drafts);
        if (nodes > 0) side.tree = tree_mod.makeParams(side.pos0, r.stream.sampling, nodes);
    }
    return if (got.lanes[0] == got.lanes[1]) null else got;
}

/// Draft both requests in one shared pass; false, with nothing touched, leaves them to the stock loop.
pub fn draft(x: *backend.MuseGlimmer, dr: *Drafter, requests: []const be.DraftRequest) !bool {
    const p = if (dr.pair) |*p| p else return false;
    const two = plan(x, requests) orelse return false;
    // both streams' kept rows first: they read the taps and positions of the last verify, which no draft writes
    for (two.lanes) |l| l.held_count = 0;
    for (two.lanes, requests) |l, r| if (r.rows) |rows| try x.applyKept(l, rows);
    for (two.lanes) |l| {
        x.invalidateSlot(l.slot);
        l.held_is_tree = false;
    }
    errdefer x.engine.drain(); // a failed pass may still be reading its inputs
    const out = try p.run(dr, x.engine.s, x.engine.w, two.sides, x.engine.use_graphs);
    for (two.lanes, requests, &out) |l, r, *o| {
        const d: usize = if (o.count > 0) o.count else @min(r.depth, drafts);
        @memcpy(l.held[0..d], o.tokens[0..d]);
        @memcpy(l.held_parents[0..o.count], o.parents[0..o.count]);
        l.held_count = d;
        l.held_is_tree = o.count > 0;
    }
    return true;
}
