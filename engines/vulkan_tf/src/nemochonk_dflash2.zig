//! Native Vulkan NemoChonk Tree-DFlash2 Drafter (100% exact BF16, zero lossy quant,
//! 64K UTF-8 shortlist, 16x64 WMMA projections, bidirectional GQA, Top-32 best-first tree walk,
//! single-CB fused gather+absorb+draft, cost-optimal prefix M*, and lossless KV-ring snapshots!).
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const nc_common = @import("nemochonk_kernels_common.zig");
const df_dec = @import("nemochonk_dflash2_decode.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_fwd = @import("nemochonk_forward.zig");
const nc_tree_plan = @import("nemochonk_tree_plan.zig");
const model_mod = @import("model.zig");
const df_cfg = @import("nemochonk_dflash2_config.zig");
const df_w = @import("nemochonk_dflash2_weights.zig");
const nc_state = @import("nemochonk_state.zig");
const kdf = @import("nemochonk_kernels_dflash2.zig");
const ksel = @import("nemochonk_kernels_dflash2_sel.zig");
const ktree = @import("nemochonk_kernels_dflash2_tree.zig");

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Encoder = gpu.Encoder;
const Pipeline = gpu.Pipeline;
const NemochonkModel = nc_model.NemochonkModel;
const GenStats = nc_fwd.GenStats;

pub const ABSORB_MAX: u32 = 256;

pub const DFlash2Pipes = struct {
    tap: Pipeline,
    embed_norm: Pipeline,
    norm16: Pipeline,
    conv: Pipeline,
    conv_add_norm: Pipeline,
    silu: Pipeline,
    prep: Pipeline,
    attend: Pipeline,
    attend_merge: Pipeline,
    topk32_part: Pipeline,
    topk32_join: Pipeline,
    walk: Pipeline,
    gather_taps: Pipeline,
    tree_walk: Pipeline,

    fn mk(ctx: *gpu.Context, a: std.mem.Allocator, spv: []u32, name: []const u8) !Pipeline {
        defer a.free(spv);
        return ctx.createPipeline(spv, name, true);
    }

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context) !DFlash2Pipes {
        return .{
            .tap = try mk(ctx, a, try kdf.buildNcTap(a), "nc_tap"),
            .embed_norm = try mk(ctx, a, try kdf.buildDf2EmbedNorm(a), "nc_df2_embn"),
            .norm16 = try mk(ctx, a, try kdf.buildDf2Norm16(a), "nc_df2_n16"),
            .conv = try mk(ctx, a, try kdf.buildDf2Conv(a), "nc_df2_conv"),
            .conv_add_norm = try mk(ctx, a, try kdf.buildDf2ConvAddNorm(a), "nc_df2_can"),
            .silu = try mk(ctx, a, try kdf.buildDf2Silu(a), "nc_df2_silu"),
            .prep = try mk(ctx, a, try kdf.buildDf2Prep(a), "nc_df2_prep"),
            .attend = try mk(ctx, a, try ksel.buildDf2Attend(a), "nc_df2_att"),
            .attend_merge = try mk(ctx, a, try ksel.buildDf2AttendMerge(a), "nc_df2_mrg"),
            .topk32_part = try mk(ctx, a, try ksel.buildDf2Topk32Part(a), "nc_df2_t32p"),
            .topk32_join = try mk(ctx, a, try ksel.buildDf2Topk32Join(a), "nc_df2_t32j"),
            .walk = try mk(ctx, a, try ksel.buildDf2Walk(a), "nc_df2_walk"),
            .gather_taps = try mk(ctx, a, try ktree.buildDf2GatherTaps(a), "nc_df2_gtap"),
            .tree_walk = try mk(ctx, a, try ktree.buildDf2TreeWalk(a), "nc_df2_twalk"),
        };
    }

    pub fn deinit(self: *DFlash2Pipes, ctx: *gpu.Context) void {
        inline for (@typeInfo(DFlash2Pipes).@"struct".field_names) |f| {
            ctx.destroyPipeline(@field(self, f));
        }
    }
};

pub const DFlash2Drafter = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    loaded: df_w.Loaded,
    pipes: DFlash2Pipes,
    // Per-layer KV rings
    k_ring: [df_cfg.max_layers]Buffer = undefined,
    v_ring: [df_cfg.max_layers]Buffer = undefined,
    ring_layers: usize = 0,
    // Target tap capture buffer: [max_tap_rows, tap_count, hidden] bf16
    taps_buf: Buffer,
    max_tap_rows: u32,
    // Scratch buffers
    fcx: Buffer, // [ABSORB_MAX, H] bf16
    hctx: Buffer, // [ABSORB_MAX, H] bf16
    kv_abs: Buffer, // [layers, ABSORB_MAX, 2*kvw] bf16
    ids: Buffer, // [16] u32 host
    resid: Buffer, // [16, H] f32
    x: Buffer, // [16, H] bf16
    xc: Buffer, // [16, H] bf16
    dyn: Buffer, // [16, dyn] bf16
    qkv: Buffer, // [16, qw+2*kvw] bf16
    q: Buffer, // [16, qw] bf16
    pm: Buffer, // [heads, 16, max_blocks] f32
    pl: Buffer, // [heads, 16, max_blocks] f32
    po: Buffer, // [heads, 16, max_blocks, 128] f32
    attn: Buffer, // [16, qw] bf16
    y: Buffer, // [16, H] bf16
    gu: Buffer, // [16, 2*ffn] bf16
    act: Buffer, // [16, ffn] bf16
    logits: Buffer, // [15, head_v] bf16
    hid: Buffer, // [15, rank] bf16
    pval: Buffer, // [15, chunks, top] f32
    pid: Buffer, // [15, chunks, top] u32
    tval: Buffer, // [15, top] f32
    tid: Buffer, // [15, top] u32
    tap_gather: Buffer, // [16, tap_width] bf16
    gather_idx: Buffer, // [16] u32 host
    seq: Buffer, // [16] u32 host
    probs: Buffer, // [15] f32 host
    tree_parents: Buffer, // [16] u32 host ([0..14]=parents, [15]=emitted)
    head_vocab: u32,
    use_shortlist: bool,
    tree_mode: bool = true,
    // Live stream position tracking
    from: u32 = 0,
    end: u32 = 0,
    block_ms: f64 = 10.0,
    total_vram_bytes: u64 = 0,

    pub fn init(a: std.mem.Allocator, model: *const NemochonkModel, dir: []const u8) !*DFlash2Drafter {
        const ctx = model.ctx;
        const d = try a.create(DFlash2Drafter);
        errdefer a.destroy(d);

        var loaded = try df_w.Loaded.load(a, ctx, dir, &model.w.c);
        errdefer loaded.deinit();
        var pipes = try DFlash2Pipes.init(a, ctx);
        errdefer pipes.deinit(ctx);

        const c = &loaded.config;
        const use_short = model.w.head.draft_lm_head != null and model.w.head.draft_to_vocab != null;
        const head_v: u32 = if (use_short) model.w.head.draft_lm_head.?.N else c.vocab;
        const chunks: usize = (head_v + 2047) / 2048;
        const H: usize = c.hidden;
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const max_blk: usize = c.maxKeyBlocks();
        const max_tap_rows: u32 = model.sc.rows_max;

        d.* = .{
            .a = a,
            .ctx = ctx,
            .loaded = loaded,
            .pipes = pipes,
            .taps_buf = try ctx.allocDeviceBuffer(@as(usize, max_tap_rows) * c.tapWidth() * 2),
            .max_tap_rows = max_tap_rows,
            .fcx = try ctx.allocDeviceBuffer(@as(usize, ABSORB_MAX) * H * 2),
            .hctx = try ctx.allocDeviceBuffer(@as(usize, ABSORB_MAX) * H * 2),
            .kv_abs = try ctx.allocDeviceBuffer(@as(usize, c.layers) * ABSORB_MAX * 2 * kvw * 2),
            .ids = try ctx.allocHostBuffer(16 * 4),
            .resid = try ctx.allocDeviceBuffer(16 * H * 4),
            .x = try ctx.allocDeviceBuffer(16 * H * 2),
            .xc = try ctx.allocDeviceBuffer(16 * H * 2),
            .dyn = try ctx.allocDeviceBuffer(16 * @as(usize, c.dyn()) * 2),
            .qkv = try ctx.allocDeviceBuffer(16 * (qw + 2 * kvw) * 2),
            .q = try ctx.allocDeviceBuffer(16 * qw * 2),
            .pm = try ctx.allocDeviceBuffer(@as(usize, c.heads) * 16 * max_blk * 4),
            .pl = try ctx.allocDeviceBuffer(@as(usize, c.heads) * 16 * max_blk * 4),
            .po = try ctx.allocDeviceBuffer(@as(usize, c.heads) * 16 * max_blk * 128 * 4),
            .attn = try ctx.allocDeviceBuffer(16 * qw * 2),
            .y = try ctx.allocDeviceBuffer(16 * H * 2),
            .gu = try ctx.allocDeviceBuffer(16 * 2 * @as(usize, c.ffn) * 2),
            .act = try ctx.allocDeviceBuffer(16 * @as(usize, c.ffn) * 2),
            .logits = try ctx.allocDeviceBuffer(15 * @as(usize, head_v) * 2),
            .hid = try ctx.allocDeviceBuffer(15 * @as(usize, c.rank) * 2),
            .pval = try ctx.allocDeviceBuffer(15 * chunks * @as(usize, c.top) * 4),
            .pid = try ctx.allocDeviceBuffer(15 * chunks * @as(usize, c.top) * 4),
            .tval = try ctx.allocDeviceBuffer(15 * @as(usize, c.top) * 4),
            .tid = try ctx.allocDeviceBuffer(15 * @as(usize, c.top) * 4),
            .tap_gather = try ctx.allocDeviceBuffer(16 * @as(usize, c.tapWidth()) * 2),
            .gather_idx = try ctx.allocHostBuffer(16 * 4),
            .seq = try ctx.allocHostBuffer(16 * 4),
            .probs = try ctx.allocHostBuffer(15 * 4),
            .tree_parents = try ctx.allocHostBuffer(16 * 4),
            .head_vocab = head_v,
            .use_shortlist = use_short,
        };

        var total: u64 = d.loaded.total_vram_bytes;
        for (0..c.layers) |i| {
            const rb = @as(usize, c.ring(i)) * kvw * 2;
            d.k_ring[i] = try ctx.allocDeviceBuffer(rb);
            d.v_ring[i] = try ctx.allocDeviceBuffer(rb);
            d.ring_layers = i + 1;
            total += 2 * rb;
        }
        inline for (@typeInfo(DFlash2Drafter).@"struct".field_names, @typeInfo(DFlash2Drafter).@"struct".field_types) |fnm, FT| {
            if (FT == Buffer) total += @field(d, fnm).len;
        }
        d.total_vram_bytes = total;
        try d.warm(model);
        return d;
    }

    pub fn deinit(self: *DFlash2Drafter) void {
        for (0..self.ring_layers) |i| {
            self.ctx.freeBuffer(self.k_ring[i]);
            self.ctx.freeBuffer(self.v_ring[i]);
        }
        inline for (@typeInfo(DFlash2Drafter).@"struct".field_names, @typeInfo(DFlash2Drafter).@"struct".field_types) |fnm, FT| {
            if (FT == Buffer) self.ctx.freeBuffer(@field(self, fnm));
        }
        self.pipes.deinit(self.ctx);
        self.loaded.deinit();
        self.a.destroy(self);
    }

    pub fn reset(self: *DFlash2Drafter) void {
        self.from = 0;
        self.end = 0;
    }

    pub fn encodeTap(self: *const DFlash2Drafter, enc: *Encoder, src: BufferRef, rows: u32, block_idx: usize) void {
        const c = &self.loaded.config;
        const slot = c.slotOf(block_idx) orelse return;
        enc.setPipeline(self.pipes.tap);
        enc.setRef(src, 0);
        enc.setBuffer(self.taps_buf, 0, 1);
        enc.setU32Pair(rows, c.hidden, 2);
        enc.setU32Pair(c.tap_count, slot, 3);
        enc.dispatchGroups(nc_common.ceilDiv(c.hidden / 8, 64), rows, 1);
        enc.barrier();
    }

    pub fn encodeGatherTaps(self: *const DFlash2Drafter, enc: *Encoder, rows: u32) void {
        const w = self.loaded.config.tapWidth();
        enc.setPipeline(self.pipes.gather_taps);
        enc.setBuffer(self.taps_buf, 0, 0);
        enc.setBuffer(self.gather_idx, 0, 1);
        enc.setBuffer(self.tap_gather, 0, 2);
        enc.setU32Pair(rows, w, 3);
        enc.dispatchGroups(nc_common.ceilDiv(w / 8, 64), rows, 1);
        enc.barrier();
    }

    pub fn encodeAbsorbRows(
        self: *const DFlash2Drafter,
        model: *const NemochonkModel,
        enc: *Encoder,
        taps_ref: BufferRef,
        start: u32,
        rows: u32,
    ) void {
        const c = &self.loaded.config;
        const w = &self.loaded.weights;
        const kvw = c.kvWidth();
        df_dec.encodeDf2Dense(self, model, enc, taps_ref, w.fc, self.fcx.view(0), rows, c.tapWidth(), c.hidden);
        enc.barrier();

        enc.setPipeline(self.pipes.norm16);
        enc.setBuffer(self.fcx, 0, 0);
        enc.setRef(w.hidden_norm, 1);
        enc.setBuffer(self.hctx, 0, 2);
        enc.setU32Pair(rows, c.hidden, 3);
        enc.setF32U32(c.eps, 0, 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        const kv_layer_bytes: usize = @as(usize, ABSORB_MAX) * 2 * kvw * 2;
        for (0..c.layers) |i| {
            df_dec.encodeDf2Dense(self, model, enc, self.hctx.view(0), w.layers[i].kv_fused, self.kv_abs.view(i * kv_layer_bytes), rows, c.hidden, 2 * kvw);
        }
        enc.barrier();

        enc.setPipeline(self.pipes.prep);
        for (0..c.layers) |i| {
            const L = &w.layers[i];
            enc.setBuffer(self.kv_abs, i * kv_layer_bytes, 0);
            enc.setRef(L.q_norm, 1);
            enc.setRef(L.k_norm, 2);
            enc.setBuffer(self.q, 0, 3);
            enc.setBuffer(self.k_ring[i], 0, 4);
            enc.setBuffer(self.v_ring[i], 0, 5);
            enc.setU32Pair(rows, 0, 6);
            enc.setU32Pair(c.kv_heads, start, 7);
            enc.setU32Pair(2 * kvw, 0, 8);
            enc.setU32Pair(0, kvw, 9);
            enc.setU32Pair(c.ring(i), @intFromBool(c.rope[i]), 10);
            enc.setF32Pair(c.eps, c.theta, 11);
            enc.dispatchGroups(c.kv_heads, rows, 1);
        }
        enc.barrier();
    }

    pub fn absorbChunk(self: *DFlash2Drafter, model: *const NemochonkModel, start: u32, total_rows: u32) !void {
        const c = &self.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        var done: u32 = 0;
        while (done < total_rows) {
            const r = @min(ABSORB_MAX, total_rows - done);
            self.encodeAbsorbRows(model, &enc, self.taps_buf.view(@as(usize, done) * row_bytes), start + done, r);
            done += r;
        }
        try cb.commit();
        try self.ctx.waitIdle();
        self.end = start + total_rows;
    }

    pub fn encodeBlock(
        self: *DFlash2Drafter,
        model: *const NemochonkModel,
        enc: *Encoder,
        pending: u32,
        anchor: u32,
        inv_t: f32,
    ) void {
        const c = &self.loaded.config;
        const w = &self.loaded.weights;
        const n = c.block;
        const h = c.hidden;
        const qw = c.qWidth();
        const kvw = c.kvWidth();
        const stride = qw + 2 * kvw;

        const id_sl = self.ids.slice(u32, n);
        id_sl[0] = pending;
        @memset(id_sl[1..n], c.mask);
        self.ctx.flushMapped(self.ids, 0, n * 4);
        self.seq.slice(u32, 1)[0] = pending;
        self.ctx.flushMapped(self.seq, 0, 4);

        // 1. Embed + RMSNorm(layers[0].in_norm)
        enc.setPipeline(self.pipes.embed_norm);
        enc.setBuffer(self.ids, 0, 0);
        enc.setBuffer(model.w.head.tok_emb, 0, 1);
        enc.setRef(w.layers[0].in_norm, 2);
        enc.setBuffer(self.resid, 0, 3);
        enc.setBuffer(self.x, 0, 4);
        enc.setU32Pair(n, h, 5);
        enc.setF32U32(c.eps, 0, 6);
        enc.dispatchGroups(n, 1, 1);
        enc.barrier();

        const hi = anchor + n;
        for (0..c.layers) |i| {
            const L = &w.layers[i];
            // Attention conv(side=0) + QKV + Prep + Bidirectional Block GQA + O_proj + conv_add_norm(side=1)
            df_dec.encodeDf2Dense(self, model, enc, self.x.view(0), L.attn_conv.proj, self.dyn.view(0), n, h, c.dyn());
            enc.barrier();

            enc.setPipeline(self.pipes.conv);
            enc.setBuffer(self.x, 0, 0);
            enc.setBuffer(self.dyn, 0, 1);
            enc.setRef(L.attn_conv.base, 2);
            enc.setBuffer(self.xc, 0, 3);
            enc.setU32Pair(n, h, 4);
            enc.setU32Pair(n, c.convGroups(), 5);
            enc.setU32Pair(0, c.conv, 6);
            enc.dispatchGroups(nc_common.ceilDiv(h / 4, 256), n, 1);
            enc.barrier();

            df_dec.encodeDf2Dense(self, model, enc, self.xc.view(0), L.qkv_fused, self.qkv.view(0), n, h, stride);
            enc.barrier();

            enc.setPipeline(self.pipes.prep);
            enc.setBuffer(self.qkv, 0, 0);
            enc.setRef(L.q_norm, 1);
            enc.setRef(L.k_norm, 2);
            enc.setBuffer(self.q, 0, 3);
            enc.setBuffer(self.k_ring[i], 0, 4);
            enc.setBuffer(self.v_ring[i], 0, 5);
            enc.setU32Pair(n, c.heads, 6);
            enc.setU32Pair(c.kv_heads, anchor, 7);
            enc.setU32Pair(stride, 0, 8);
            enc.setU32Pair(qw, qw + kvw, 9);
            enc.setU32Pair(c.ring(i), @intFromBool(c.rope[i]), 10);
            enc.setF32Pair(c.eps, c.theta, 11);
            enc.dispatchGroups(c.heads + c.kv_heads, n, 1);
            enc.barrier();

            const span = c.span(i);
            const lo = @max((anchor + 1) -| span, self.from);
            const first = lo / df_cfg.key_block;
            const blocks = (hi - 1) / df_cfg.key_block - first + 1;
            const ap = ksel.Df2AttendParams{
                .rows = n,
                .pos0 = anchor,
                .heads = c.heads,
                .groups = c.kv_heads,
                .blocks = blocks,
                .chunk = df_cfg.key_block,
                .first = first,
                .scale = 1.0 / @sqrt(@as(f32, df_cfg.head_dim)),
                .hi = hi,
                .window = span,
                .ring = c.ring(i),
                .floor = self.from,
            };
            enc.setPipeline(self.pipes.attend);
            enc.setBuffer(self.q, 0, 0);
            enc.setBuffer(self.k_ring[i], 0, 1);
            enc.setBuffer(self.v_ring[i], 0, 2);
            enc.setBuffer(self.pm, 0, 3);
            enc.setBuffer(self.pl, 0, 4);
            enc.setBuffer(self.po, 0, 5);
            enc.setBuffer(self.attn, 0, 6);
            enc.setValue(ap, 7);
            enc.dispatchGroups(c.heads, n, blocks);
            enc.barrier();

            if (blocks > 1) {
                enc.setPipeline(self.pipes.attend_merge);
                enc.setBuffer(self.pm, 0, 0);
                enc.setBuffer(self.pl, 0, 1);
                enc.setBuffer(self.po, 0, 2);
                enc.setBuffer(self.attn, 0, 3);
                enc.setU32Pair(n, c.heads, 4);
                enc.setU32Pair(blocks, 0, 5);
                enc.dispatchGroups(c.heads, n, 1);
                enc.barrier();
            }

            df_dec.encodeDf2Dense(self, model, enc, self.attn.view(0), L.o_proj, self.y.view(0), n, qw, h);
            enc.barrier();

            enc.setPipeline(self.pipes.conv_add_norm);
            enc.setBuffer(self.resid, 0, 0);
            enc.setBuffer(self.y, 0, 1);
            enc.setBuffer(self.dyn, 0, 2);
            enc.setRef(L.attn_conv.base, 3);
            enc.setRef(L.post_norm, 4);
            enc.setBuffer(self.x, 0, 5);
            enc.setU32Pair(n, h, 6);
            enc.setU32Pair(n, c.convGroups(), 7);
            enc.setU32Pair(1, c.conv, 8);
            enc.setF32U32(c.eps, 0, 9);
            enc.dispatchGroups(n, 1, 1);
            enc.barrier();

            // MLP conv(side=0) + gate_up + SwiGLU + down_proj + conv_add_norm(side=1)
            df_dec.encodeDf2Dense(self, model, enc, self.x.view(0), L.mlp_conv.proj, self.dyn.view(0), n, h, c.dyn());
            enc.barrier();

            enc.setPipeline(self.pipes.conv);
            enc.setBuffer(self.x, 0, 0);
            enc.setBuffer(self.dyn, 0, 1);
            enc.setRef(L.mlp_conv.base, 2);
            enc.setBuffer(self.xc, 0, 3);
            enc.setU32Pair(n, h, 4);
            enc.setU32Pair(n, c.convGroups(), 5);
            enc.setU32Pair(0, c.conv, 6);
            enc.dispatchGroups(nc_common.ceilDiv(h / 4, 256), n, 1);
            enc.barrier();

            df_dec.encodeDf2Dense(self, model, enc, self.xc.view(0), L.gate_up_fused, self.gu.view(0), n, h, 2 * c.ffn);
            enc.barrier();

            enc.setPipeline(self.pipes.silu);
            enc.setBuffer(self.gu, 0, 0);
            enc.setBuffer(self.act, 0, 1);
            enc.setU32Pair(n, c.ffn, 2);
            enc.dispatchGroups(nc_common.ceilDiv(c.ffn / 4, 256), n, 1);
            enc.barrier();

            df_dec.encodeDf2Dense(self, model, enc, self.act.view(0), L.down_proj, self.y.view(0), n, c.ffn, h);
            enc.barrier();

            const next_nw = if (i + 1 < c.layers) w.layers[i + 1].in_norm else w.norm;
            enc.setPipeline(self.pipes.conv_add_norm);
            enc.setBuffer(self.resid, 0, 0);
            enc.setBuffer(self.y, 0, 1);
            enc.setBuffer(self.dyn, 0, 2);
            enc.setRef(L.mlp_conv.base, 3);
            enc.setRef(next_nw, 4);
            enc.setBuffer(self.x, 0, 5);
            enc.setU32Pair(n, h, 6);
            enc.setU32Pair(n, c.convGroups(), 7);
            enc.setU32Pair(1, c.conv, 8);
            enc.setF32U32(c.eps, 0, 9);
            enc.dispatchGroups(n, 1, 1);
            enc.barrier();
        }

        // 2. Concurrent Draft LMHead (32K exact BF16) + Selector Hidden Projection on x[1..16] (15 rows!)
        const slots = n - 1;
        const x_draft = self.x.view(@as(usize, h) * 2);
        const head_w = if (self.use_shortlist) model.w.head.draft_lm_head.? else model.w.head.lm_head;
        df_dec.encodeDf2Dense(self, model, enc, x_draft, head_w, self.logits.view(0), slots, h, self.head_vocab);
        df_dec.encodeDf2Dense(self, model, enc, x_draft, w.hproj, self.hid.view(0), slots, h, c.rank);
        enc.barrier();

        // 3. Exact Top-32 per slot + 32-wave parallel CandidateSelector greedy walk!
        const chunks: u32 = (self.head_vocab + 2047) / 2048;
        const lut_buf = if (self.use_shortlist) model.w.head.draft_to_vocab.? else self.ids;
        enc.setPipeline(self.pipes.topk32_part);
        enc.setBuffer(self.logits, 0, 0);
        enc.setBuffer(self.pval, 0, 1);
        enc.setBuffer(self.pid, 0, 2);
        enc.setBuffer(lut_buf, 0, 3);
        enc.setU32Pair(slots, self.head_vocab, 4);
        enc.setU32Pair(c.top, chunks, 5);
        enc.setU32Pair(@intFromBool(self.use_shortlist), 0, 6);
        enc.dispatchGroups(chunks, slots, 1);
        enc.barrier();

        enc.setPipeline(self.pipes.topk32_join);
        enc.setBuffer(self.pval, 0, 0);
        enc.setBuffer(self.pid, 0, 1);
        enc.setBuffer(self.tval, 0, 2);
        enc.setBuffer(self.tid, 0, 3);
        enc.setU32Pair(slots, c.top, 4);
        enc.setU32Pair(chunks, 0, 5);
        enc.dispatchGroups(slots, 1, 1);
        enc.barrier();

        if (self.tree_mode) {
            const tp = ktree.Df2TreeWalkParams{
                .slots = slots,
                .rank = c.rank,
                .top = c.top,
                .vocab = c.vocab,
                .max_nodes = 15,
                .root_branch = 8,
                .deep_branch = 4,
                .softcap = c.softcap,
                .inv_t = inv_t,
                .min_prob = 0.01,
            };
            enc.setPipeline(self.pipes.tree_walk);
            enc.setBuffer(self.tval, 0, 0);
            enc.setBuffer(self.tid, 0, 1);
            enc.setBuffer(self.hid, 0, 2);
            enc.setRef(w.pred_cb, 3);
            enc.setRef(w.succ_cb, 4);
            enc.setBuffer(self.seq, 0, 5);
            enc.setBuffer(self.probs, 0, 6);
            enc.setBuffer(self.tree_parents, 0, 7);
            enc.setValue(tp, 8);
        } else {
            enc.setPipeline(self.pipes.walk);
            enc.setBuffer(self.tval, 0, 0);
            enc.setBuffer(self.tid, 0, 1);
            enc.setBuffer(self.hid, 0, 2);
            enc.setRef(w.pred_cb, 3);
            enc.setRef(w.succ_cb, 4);
            enc.setBuffer(self.seq, 0, 5);
            enc.setBuffer(self.probs, 0, 6);
            enc.setU32Pair(slots, c.rank, 7);
            enc.setU32Pair(c.top, c.vocab, 8);
            enc.setF32Pair(c.softcap, inv_t, 9);
        }
        enc.dispatchGroups(1, 1, 1);
        enc.barrier();
    }

    fn warm(self: *DFlash2Drafter, model: *const NemochonkModel) !void {
        var best: f64 = std.math.inf(f64);
        for (0..6) |run| {
            const t0 = os.nowNs();
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeBlock(model, &enc, 2, 0, 1.0);
            try cb.commit();
            try self.ctx.waitIdle();
            const dt = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;
            if (run >= 2 and dt < best) best = dt;
        }
        self.block_ms = best;
        self.reset();
    }

    pub fn saveSnap(self: *const DFlash2Drafter, a: std.mem.Allocator) !nc_state.Df2RingSnap {
        return @import("nemochonk_dflash2_decode.zig").saveSnap(self, a);
    }

    pub fn restoreSnap(self: *DFlash2Drafter, snap: *const nc_state.Df2RingSnap) !void {
        return @import("nemochonk_dflash2_decode.zig").restoreSnap(self, snap);
    }

    pub fn decodeGreedy(
        self: *DFlash2Drafter,
        model: *NemochonkModel,
        first_tok: u32,
        max_tokens: usize,
        cb: model_mod.TokenCallback,
        user_data: ?*anyopaque,
        stats: *GenStats,
    ) !void {
        return @import("nemochonk_dflash2_decode.zig").decodeGreedy(self, model, first_tok, max_tokens, cb, user_data, stats);
    }
};
