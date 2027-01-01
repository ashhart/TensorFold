//! Encode one verified ingest chunk or a pass over disjoint proposal lanes.
const mtl = @import("metal");
const abi = @import("semiar_abi.zig");
const batch = @import("semiar_batch.zig");
const buffers = @import("semiar_buffers.zig");
const c = @import("../semiar_config.zig");
const kernels = @import("semiar_kernels.zig");
const policy = @import("semiar_policy.zig");

const storage = @import("semiar_storage.zig");

pub const Ref = kernels.Ref;
const E = mtl.ComputeEncoder;
const kv_row_bytes: usize = c.kv_width * 2;
const hidden_bytes: usize = c.hidden * 2;
/// Continue on raw reach; trim the resulting hold on calibrated reach.
const gate_on_calibration: bool = false;

/// One stream of a pass: its lane, the token its rows draft after, how deep it may draft and its sampled key.
pub const Proposal = struct {
    lane: *buffers.Lane,
    pending: u32,
    depth: u32,
    key: ?abi.DraftKey = null,
};

/// What the encoders read of the drafter: its weights where they lie, its pipelines, its head and the target's tables.
pub const Context = struct {
    queue: mtl.Queue,
    embed: Ref,
    embed_norm: Ref,
    embed_eps: f32,
    unembed: Ref,
    loaded: *const buffers.Loaded,
    pipelines: *const kernels.Pipelines,
    policy: policy.Policy = .{},
    calibration: *const policy.Calibration,
    /// Whether the first pass's first draft takes its candidates' raw scores, as the checkpoint's config asks.
    bypass_slot0: bool = false,
    hot: ?*const buffers.HotHead = null,

    /// Rows a drafted row is scored against: the hot vocabulary's, or every live token's through the target's own head.
    pub fn headRows(ctx: *const Context) u32 {
        return if (ctx.hot) |h| h.head.rows else c.valid_vocab;
    }

    fn headRef(ctx: *const Context) Ref {
        return if (ctx.hot) |h| h.weightsRef() else ctx.unembed;
    }
};

/// `r` moved to its `first` row of `stride` bytes.
pub fn row(r: Ref, first: usize, stride: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + first * stride };
}

/// One BF16 projection.
fn project(ctx: *const Context, e: E, rows: u32, cols: u32, depth: u32, x: Ref, w: Ref, y: Ref) void {
    kernels.gemm(E, ctx.pipelines, e, rows, cols, depth, x, w, y);
}

/// Only verified taps enter the live context.
pub fn ingestChunk(ctx: *const Context, e: E, s: *const buffers.Scratch, rings: []const batch.RingDesc, dest: []const *buffers.Lane, feat: Ref, rows: u32) void {
    const w = ctx.loaded;
    const taps: u32 = c.taps.len * c.hidden;
    project(ctx, e, rows, c.hidden, taps, feat, w.ref(w.bundle.globals.fc), s.ref(.x));
    e.barrier();
    kernels.norm(E, ctx.pipelines, e, rows, s.ref(.x), w.ref(w.bundle.globals.hidden_norm), s.ref(.y));
    e.barrier();
    for (w.bundle.layers, 0..) |lw, li| {
        const layer: u32 = @intCast(li);
        const y = s.ref(.y);
        project(ctx, e, rows, c.kv_width, c.hidden, y, w.ref(lw.k_proj), s.ref(.k_raw));
        project(ctx, e, rows, c.kv_width, c.hidden, y, w.ref(lw.v_proj), s.ref(.v_raw));
        e.barrier();
        const keys = s.ref(.k_raw);
        const values = s.ref(.v_raw);
        const norm = w.ref(lw.k_norm);
        for (rings, dest) |r, l| {
            const k = row(keys, r.first, kv_row_bytes);
            const v = row(values, r.first, kv_row_bytes);
            kernels.ctxKv(E, ctx.pipelines, e, r.rows, r.pos, layer, k, v, norm, l.ref(.ring));
        }
        e.barrier();
    }
}

/// A conv side of the pass: the first pass's over its eight-row blocks, a later pass's across the carry.
fn conv(ctx: *const Context, e: E, s: *const buffers.Scratch, group: []const Proposal, pass: u32, layer: u32, side: u32, base: Ref) void {
    const add = side % 2 != 0;
    const z = s.ref(if (add) .a else .y);
    const out = s.ref(if (add) .x else .y2);
    const w = row(base, side % 2, 2 * hidden_bytes);
    if (pass == 0) {
        kernels.conv(E, ctx.pipelines, e, @intCast(group.len * c.block_size), z, s.ref(.dyn), w, out, side % 2, add);
    } else {
        const args = abi.carryArgs(layer, side, pass, ctx.policy.blocks, @intCast(storage.carryWords()));
        for (group, 0..) |prop, i| {
            const first = i * 2 * c.block_size;
            kernels.convCarry(E, ctx.pipelines, e, 1, row(z, first, hidden_bytes), row(s.ref(.dyn), first, c.conv_projection * 2), w, row(out, first, hidden_bytes), prop.lane.ref(.carry), args);
        }
    }
    e.barrier();
}

/// BF16 block-causal attention over the stream's rolling context window and carry.
fn attention(ctx: *const Context, e: E, s: *const buffers.Scratch, group: []const Proposal, rings: []const batch.RingDesc, pass: u32, layer: u32, saves: bool) void {
    for (group, rings) |prop, r| {
        const args = kernels.AttnArgs.forPass(pass, r.pos, prop.lane.from, layer, saves);
        const q = row(s.ref(.q), r.first, c.query_width * 2);
        const kb = row(s.ref(.kb), r.first, kv_row_bytes);
        const vb = row(s.ref(.vb), r.first, kv_row_bytes);
        const part = c.q_heads * storage.attn_chunks * 4;
        const pm = row(s.ref(.pm), r.first, part);
        const pl = row(s.ref(.pl), r.first, part);
        const acc = row(s.ref(.pacc), r.first, part * c.head_dim);
        const window = prop.lane.ref(.ring);
        const carry = prop.lane.ref(.carry);
        if (pass == 0) {
            kernels.attnPart(E, ctx.pipelines, e, q, kb, vb, window, pm, pl, acc, args);
        } else {
            kernels.attnBlock(E, ctx.pipelines, e, q, kb, vb, window, carry, pm, pl, acc, args);
        }
    }
}

/// Fill each stream's ids, positions, sampling key and landing header.
fn prepare(s: *const buffers.Scratch, ctx: *const Context, group: []const Proposal, rings: []const batch.RingDesc, pass: u32) void {
    const drafts = group.len * c.block_size;
    const ids = s.words(i32, .ids, drafts);
    const positions = s.words(i32, .pos, if (pass == 0) drafts else 2 * drafts);
    const keys = s.words(abi.DraftKey, .key, group.len);
    for (group, rings, 0..) |prop, r, i| {
        const lane = prop.lane;
        r.inputs(prop.pending, if (pass == 0) &.{} else lane.walk(), pass, ids, positions);
        keys[i] = prop.key orelse abi.DraftKey{};
        const header = lane.header();
        if (pass == 0) {
            header.* = ctx.policy.header(group.len, prop.depth, 0, prop.key != null, ctx.calibration);
        } else {
            header.pass = pass;
            header.continues = 0;
        }
    }
}

/// All layers over the shared batch, then one walk per stream.
fn encodePass(ctx: *const Context, e: E, s: *const buffers.Scratch, group: []const Proposal, rings: []const batch.RingDesc, pass: u32, rows: u32) void {
    const w = ctx.loaded;
    const p = ctx.pipelines;
    const drafts: u32 = @intCast(group.len * c.block_size);
    const x = s.ref(.x);
    const y = s.ref(.y);
    const y2 = s.ref(.y2);
    const dyn = s.ref(.dyn);
    const saves = pass == 1 and ctx.policy.blocks >= c.max_blocks;
    kernels.embed(E, p, e, drafts, ctx.embed, ctx.embed_norm, s.ref(.ids), s.ref(if (pass == 0) .x else .semi_emb), ctx.embed_eps);
    e.barrier();
    if (pass != 0) {
        project(ctx, e, drafts, c.hidden, c.hidden, s.ref(.semi_emb), w.ref(w.bundle.globals.tok_proj), s.ref(.semi_proj));
        e.barrier();
        kernels.tokInject(E, p, e, @intCast(group.len), s.ref(.mask_emb), s.ref(.semi_emb), s.ref(.semi_proj), w.ref(w.bundle.globals.tok_gate), w.ref(w.bundle.globals.mask_gate), x, pass == 1);
        e.barrier();
    }
    for (w.bundle.layers, 0..) |lw, li| {
        const layer: u32 = @intCast(li);
        kernels.norm(E, p, e, rows, x, w.ref(lw.input_norm), y);
        e.barrier();
        project(ctx, e, rows, c.conv_projection, c.hidden, y, w.ref(lw.attn_conv_proj), dyn);
        e.barrier();
        conv(ctx, e, s, group, pass, layer, 0, w.ref(lw.attn_conv_base));
        project(ctx, e, rows, c.query_width, c.hidden, y2, w.ref(lw.q_proj), s.ref(.q_raw));
        project(ctx, e, rows, c.kv_width, c.hidden, y2, w.ref(lw.k_proj), s.ref(.k_raw));
        project(ctx, e, rows, c.kv_width, c.hidden, y2, w.ref(lw.v_proj), s.ref(.v_raw));
        e.barrier();
        kernels.blockQkv(E, p, e, rows, s.ref(.q_raw), s.ref(.k_raw), s.ref(.v_raw), w.ref(lw.q_norm), w.ref(lw.k_norm), s.ref(.pos), s.ref(.q), s.ref(.kb), s.ref(.vb));
        e.barrier();
        attention(ctx, e, s, group, rings, pass, layer, saves);
        e.barrier();
        kernels.attnMerge(E, p, e, rows, s.ref(.pm), s.ref(.pl), s.ref(.pacc), s.ref(.att));
        e.barrier();
        project(ctx, e, rows, c.hidden, c.query_width, s.ref(.att), w.ref(lw.o_proj), s.ref(.a));
        e.barrier();
        conv(ctx, e, s, group, pass, layer, 1, w.ref(lw.attn_conv_base));
        kernels.norm(E, p, e, rows, x, w.ref(lw.post_norm), y);
        e.barrier();
        project(ctx, e, rows, c.conv_projection, c.hidden, y, w.ref(lw.mlp_conv_proj), dyn);
        e.barrier();
        conv(ctx, e, s, group, pass, layer, 2, w.ref(lw.mlp_conv_base));
        project(ctx, e, rows, c.intermediate, c.hidden, y2, w.ref(lw.gate_proj), s.ref(.gate));
        project(ctx, e, rows, c.intermediate, c.hidden, y2, w.ref(lw.up_proj), s.ref(.up));
        e.barrier();
        kernels.swiglu(E, p, e, rows, c.intermediate, s.ref(.gate), s.ref(.up), s.ref(.act));
        e.barrier();
        project(ctx, e, rows, c.hidden, c.intermediate, s.ref(.act), w.ref(lw.down_proj), s.ref(.a));
        e.barrier();
        conv(ctx, e, s, group, pass, layer, 3, w.ref(lw.mlp_conv_base));
    }
    if (pass == 0) {
        kernels.norm(E, p, e, rows, x, w.ref(w.bundle.globals.norm), y);
    } else {
        kernels.normSlice(E, p, e, @intCast(group.len), x, w.ref(w.bundle.globals.norm), y, 2 * c.block_size, c.block_size, c.block_size);
    }
    e.barrier();
    const head_rows = ctx.headRows();
    const logits = s.ref(.logits);
    kernels.gemm(E, p, e, drafts, head_rows, c.hidden, y, ctx.headRef(), logits);
    kernels.gemmF32(E, p, e, drafts, c.rank, c.hidden, y, w.ref(w.bundle.globals.selector_hproj), s.ref(.g));
    e.barrier();
    const hot_ids: Ref = if (ctx.hot) |h| h.idsRef() else s.ref(.dummy_hot);
    kernels.top16(E, p, e, drafts, head_rows, logits, s.ref(.pv), s.ref(.pi), hot_ids, ctx.hot != null, s.ref(.cand));
    e.barrier();
    for (group, 0..) |prop, i| {
        const first = i * c.block_size;
        kernels.select(E, p, e, 1, row(s.ref(.ids), first, 4), row(s.ref(.cand), first, 2 * c.top_k * 4), row(s.ref(.g), first, c.rank * 4), w.ref(w.bundle.globals.selector_pred), w.ref(w.bundle.globals.selector_succ), prop.lane.ref(.walk), row(s.ref(.key), i, @sizeOf(abi.DraftKey)), abi.selectorArgs(pass, prop.key != null, ctx.bypass_slot0));
    }
    e.barrier();
    for (group) |prop| {
        kernels.land(E, p, e, 1, prop.lane.ref(.walk), prop.lane.ref(.header), prop.lane.ref(.chances), gate_on_calibration);
    }
}

/// One command buffer for a pass over `group`: its GPU time in ms, once every kernel has completed.
pub fn runPass(ctx: *const Context, s: *const buffers.Scratch, group: []const Proposal, pass: u32) !f64 {
    var held: [batch.max_streams]batch.RingDesc = undefined;
    const rings = held[0..group.len];
    for (group, rings, 0..) |prop, *r, i| r.* = batch.RingDesc.hold(i, prop.lane.end, pass);
    const rows: u32 = if (pass == 0) @intCast(group.len * c.block_size) else @intCast(2 * group.len * c.block_size);
    prepare(s, ctx, group, rings, pass);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = ctx.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    encodePass(ctx, e, s, group, rings, pass, rows);
    e.end();
    cb.commit();
    try buffers.checked(cb, "hold");
    // Warm-up runs the next pass regardless of reach. Never embed a failed walk's sentinel.
    for (group) |prop| try validateBlock(prop.lane.walk(), pass);
    return cb.gpuSeconds() * 1e3;
}

fn validateBlock(walk: []const u32, pass: u32) !void {
    const start = if (pass == 0) 1 else pass * c.block_size;
    for (walk[start .. (pass + 1) * c.block_size]) |token| {
        if (token >= c.valid_vocab) return error.SemiARTokenOutOfRange;
    }
}

test "Semi-AR invalid walk stops before embedding a later block, even past the requested depth" {
    const t = @import("std").testing;
    var walk: [abi.proposal_rows]u32 = @splat(1);
    walk[7] = 0xffffffff;
    try t.expectError(error.SemiARTokenOutOfRange, validateBlock(&walk, 0));
    walk[7] = 1;
    walk[8] = c.valid_vocab;
    try validateBlock(&walk, 0);
    try t.expectError(error.SemiARTokenOutOfRange, validateBlock(&walk, 1));
}
