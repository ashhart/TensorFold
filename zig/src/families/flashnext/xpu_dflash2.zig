//! RadixArk/Qwen4-35B-A3B-Dflash2 (z-lab DFlash2DraftModel) as the Flash Next XPU drafter (`--drafter`, `XPU_DRAFTER`).
const std = @import("std");
const core = @import("core");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const host_pool = @import("host_pool.zig");
pub const config = @import("xpu_dflash2_config.zig");
pub const quant = @import("xpu_dflash2_quant.zig");
pub const shortlist = @import("xpu_df2_shortlist.zig");

const Dev = ld.Dev;
const Projection = ld.Projection;
const off = ld.off;
pub const DConfig = config.DConfig;
pub const bfVal = quant.bfVal;
pub const toBf = quant.toBf;
pub const rbf = quant.rbf;
pub const quantGroup = quant.quantGroup;
pub const dequant = quant.dequant;
pub const QuantJob = quant.QuantJob;
pub const quantize = quant.quantize;
pub const targetCheck = quant.targetCheck;
pub const rowView = quant.rowView;
pub const viewOffsets = quant.viewOffsets;
pub const tpCheck = quant.tpCheck;
pub const ShardCopy = quant.ShardCopy;
pub const shardCopy = quant.shardCopy;
pub const invFreq = quant.invFreq;

/// The shape fn_dflash2.cl is built for (DConfig.check refuses another).
pub const hidden: usize = 2048;
pub const kv_width: usize = 256; // kv_heads x head_dim: one K or V row of a token
pub const qkv_width: usize = 2560; // q 2048 | k 256 | v 256
pub const q_heads: usize = 16;
pub const max_block: usize = quant.max_block;
/// Maximum concurrent async DFlash2 proposal slots in one batched submission (`XPU_DF2_ASYNC=1`).
pub const max_async_slots: usize = 32;
/// fn_df2_attend: keys a work-group, floats a (row, head, chunk) partial.
pub const attend_chunk: usize = 128;
pub const part_floats: usize = 136;
/// fn_df2_topk16_stage1: work-groups a row and the most logits one holds in local memory.
pub const topk_groups: usize = 32;
pub const topk_slice: usize = 8192;
pub const top_k: usize = 16;
pub const max_merge_sources: usize = 16;

// Context cursors.

/// The positions a stream's ring holds: [from, end), of which a proposal reads the last window - 1.
pub const Cursor = struct {
    from: usize = 0,
    end: usize = 0,

    /// The first row of an `n`-row pass at `pos0` worth absorbing: not below `skip_below`, nor older than the ring.
    pub fn firstRow(pos0: usize, n: usize, skip_below: usize, ring: usize) usize {
        const keep = @max(skip_below, (pos0 + n) -| ring);
        return @min(n, keep -| pos0);
    }

    /// Rows [pos0 + lo, pos0 + n) were absorbed: a gap (or a rewind before `from`) restarts the context there.
    pub fn absorbed(c: *Cursor, pos0: usize, n: usize, lo: usize) void {
        const p = pos0 + lo;
        if (p > c.end or p < c.from) c.from = p;
        c.end = pos0 + n;
    }

    /// The anchor row's first live context position when the block starts at `committed`.
    pub fn first(c: Cursor, committed: usize, window: usize) usize {
        return @max(c.from, committed -| (window - 1));
    }
};

/// A stream's drafter state: the K/V ring of every layer, the taps of an open verify window and the cursors.
pub const SeqState = struct {
    ring: ?*anyopaque = null, // [layers, 2 (K, V), ring, 256] bf16
    vtaps: ?*anyopaque = null, // [max_verify_rows, ntaps, 2048] bf16
    cur: Cursor = .{},
    widen: shortlist.WidenTracker = .{},
};

// The device drafter.

pub const Layer = struct {
    in_ln: *anyopaque, // [2048] bf16
    post_ln: *anyopaque,
    q_norm: *anyopaque, // [128] bf16
    k_norm: *anyopaque,
    a_base: *anyopaque, // attention_conv.base_kernel [2, 2, 2048] bf16
    m_base: *anyopaque, // mlp_conv.base_kernel
    qkv: Projection, // [2560, 2048]: q | k | v
    kv: Projection, // rows 2048 .. 2560 of qkv: the context's k | v
    o: Projection, // [2048, 2048]
    gate_up: Projection, // [2 * inter, 2048]: gate | up
    down: Projection, // [2048, inter]
    a_dyn: Projection, // attention_conv.kernel_projection [512, 2048]
    m_dyn: Projection, // mlp_conv.kernel_projection
};

/// The DFlash2 drafter (`--drafter`, `fn_dflash2.cl`, image flashnext_dflash2).
const Kernels = struct {
    tap_hc_mean: ze.H,
    tap_copy: ze.H,
    embed_bf16: ze.H,
    embed_q4: ze.H,
    rmsnorm: ze.H,
    add_rmsnorm: ze.H,
    conv: ze.H,
    ctx_kv: ze.H,
    block_qkv: ze.H,
    attend: ze.H,
    attend_merge: ze.H,
    silu_mul: ze.H,
    topk_1: ze.H,
    topk_2: ze.H,
    topk_1_off: ze.H,
    topk_merge: ze.H,
    walk: ze.H,

    fn load(d: *Dev) !Kernels {
        const m = try d.g.module(&kbin.flashnext_dflash2);
        return .{
            .tap_hc_mean = try d.loadK(m, "fn_df2_tap_hc_mean", 256),
            .tap_copy = try d.loadK(m, "fn_df2_tap_copy", 256),
            .embed_bf16 = try d.loadK(m, "fn_df2_embed_bf16", 256),
            .embed_q4 = try d.loadK(m, "fn_df2_embed_q4", 256),
            .rmsnorm = try d.loadK(m, "fn_df2_rmsnorm", 256),
            .add_rmsnorm = try d.loadK(m, "fn_df2_add_rmsnorm", 256),
            .conv = try d.loadK(m, "fn_df2_conv", 256),
            .ctx_kv = try d.loadK(m, "fn_df2_ctx_kv", 16),
            .block_qkv = try d.loadK(m, "fn_df2_block_qkv", 16),
            .attend = try d.loadK(m, "fn_df2_attend", 128),
            .attend_merge = try d.loadK(m, "fn_df2_attend_merge", 16),
            .silu_mul = try d.loadK(m, "fn_df2_silu_mul", 256),
            .topk_1 = try d.loadK(m, "fn_df2_topk16_stage1", 256),
            .topk_2 = try d.loadK(m, "fn_df2_topk16_stage2", 256),
            .topk_1_off = try d.loadK(m, "fn_df2_topk16_stage1_off", 256),
            .topk_merge = try d.loadK(m, "fn_df2_topk16_merge", 256),
            .walk = try d.loadK(m, "fn_df2_walk", 256),
        };
    }
};

pub const Drafter = struct {
    cfg: DConfig,
    k: Kernels,
    tap_mixed: bool,
    ring: usize,
    chunk_cap: usize,
    vocab: usize,
    weight_bytes: usize,
    fc: Projection, // [2048, ntaps * 2048]
    hp: Projection, // candidate_selector.hidden_projection [256, 2048]
    hidden_norm: *anyopaque,
    norm: *anyopaque,
    pcb: *anyopaque, // predecessor_codebook [vocab, 256] bf16
    scb: *anyopaque, // successor_codebook
    inv_freq: *anyopaque, // [64] f32
    layers: [config.max_layers]Layer = undefined,
    // scratch
    taps: *anyopaque, // [chunk_cap, ntaps, 2048] bf16: the taps of an in-place pass and of verifyMulti
    ctx_a: *anyopaque, // [chunk_cap, 2048] bf16
    ctx_b: *anyopaque,
    ctx_kv: *anyopaque, // [chunk_cap, 512] bf16
    x: *anyopaque, // [16, 2048] bf16: the residual
    h: *anyopaque,
    h2: *anyopaque,
    ao: *anyopaque,
    o: *anyopaque,
    dyn: *anyopaque, // [16, 512] bf16
    qkv: *anyopaque, // [16, 2560] bf16
    qb: *anyopaque, // [16, 2048] bf16
    kb: *anyopaque, // [16, 256] bf16
    vb: *anyopaque,
    gu: *anyopaque, // [16, 2 * inter] bf16
    act: *anyopaque, // [16, inter] bf16
    part: *anyopaque, // [16, 16, chunks, 136] f32
    logits: *anyopaque, // [block - 1, vocab] bf16
    logits_tail: *anyopaque, // [max_block, shortlist.tail_rows] bf16
    pv: *anyopaque, // [block - 1, 32, 16] f32
    pi: *anyopaque, // [block - 1, 32, 16] i32
    tv: *anyopaque, // [block - 1, 16] f32
    ti: *anyopaque, // [block - 1, 16] i32
    merge_v: *anyopaque, // [max_merge_sources, max_block, 16] f32
    merge_i: *anyopaque, // [max_merge_sources, max_block, 16] i32
    hid: *anyopaque, // [block - 1, 256] bf16
    out_id: *anyopaque, // [16] i32
    out_p: *anyopaque, // [16] f32
    host_id: []i32 = &.{},
    host_p: []f32 = &.{},
    evs: [2][ld.max_tp]ze.H = @splat(@splat(null)), // ping-pong TP > 1 draft events
    ev_slot: u1 = 0,
    rk_topk: [ld.max_tp]?shortlist.RankTopk = @splat(null),
    /// Rows of a prompt below this position are not absorbed (Engine.prefillSpan: the prompt's last window).
    skip_below: usize = 0,
    shortlist_enabled: bool = false,
    tp_topk_enabled: bool = false,
    async_enabled: bool = false,

    /// Loads `dir` (config.json, model.safetensors) onto `d` for a target of `target_layers` layers and `dims` hidden.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, pool: ?*host_pool.Pool, d: *Dev, dir: []const u8, dims: usize, target_layers: usize, vocab: usize, chunk_cap: usize, tap_mixed: bool) !*Drafter {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        const cfg = try DConfig.parse(gpa, text);
        if (cfg.hidden != dims) return error.DrafterHiddenMismatch;
        if (cfg.vocab != vocab or cfg.mask_id >= vocab) return error.DrafterVocabMismatch;
        if ((vocab + topk_groups - 1) / topk_groups > topk_slice) return error.DrafterVocabMismatch;
        // a tap is read right after the next layer's attention readout, so the last target layer cannot be one
        for (cfg.tapList()) |t| if (t + 1 >= target_layers) return error.DrafterTapOutOfRange;
        quant.targetCheck(d.model.format == .fp8) catch |err| {
            std.log.err("dflash2 drafter: the target is 4-bit; the drafter runs only with the FP8 target, which reads its BF16 weights as they are", .{});
            return err;
        };
        const k = try Kernels.load(d);

        const st_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(st_path);
        var file = try core.safetensors.File.open(gpa, io, st_path);
        defer {
            file.release(gpa);
            file.close(io);
        }
        const before = d.allocated;
        const inv = invFreq(cfg.theta);
        var l: quant.Loader = .{ .gpa = gpa, .pool = pool, .d = d, .file = &file };

        const df = try gpa.create(Drafter);
        errdefer gpa.destroy(df);
        const inter = cfg.inter;
        df.* = .{
            .cfg = cfg,
            .k = k,
            .tap_mixed = tap_mixed,
            .ring = cfg.window,
            .chunk_cap = chunk_cap,
            .vocab = vocab,
            .weight_bytes = 0,
            .fc = try l.proj(&.{"fc.weight"}, &.{hidden}, cfg.ntaps * hidden),
            .hp = try l.proj(&.{"candidate_selector.hidden_projection.weight"}, &.{cfg.sel_rank}, hidden),
            .hidden_norm = try l.raw("hidden_norm.weight", &.{hidden}),
            .norm = try l.raw("norm.weight", &.{hidden}),
            .pcb = try l.raw("candidate_selector.predecessor_codebook", &.{ vocab, cfg.sel_rank }),
            .scb = try l.raw("candidate_selector.successor_codebook", &.{ vocab, cfg.sel_rank }),
            .inv_freq = try d.upload(std.mem.sliceAsBytes(&inv)),
            .taps = undefined,
            .ctx_a = undefined,
            .ctx_b = undefined,
            .ctx_kv = undefined,
            .x = undefined,
            .h = undefined,
            .h2 = undefined,
            .ao = undefined,
            .o = undefined,
            .dyn = undefined,
            .qkv = undefined,
            .qb = undefined,
            .kb = undefined,
            .vb = undefined,
            .gu = undefined,
            .act = undefined,
            .part = undefined,
            .logits = undefined,
            .logits_tail = undefined,
            .pv = undefined,
            .pi = undefined,
            .tv = undefined,
            .ti = undefined,
            .merge_v = undefined,
            .merge_i = undefined,
            .hid = undefined,
            .out_id = undefined,
            .out_p = undefined,
        };
        for (0..cfg.layers) |i| {
            var nb: [8][96]u8 = undefined;
            const p = struct {
                fn name(buf: *[96]u8, li: usize, leaf: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, leaf });
                }
            }.name;
            const qkv = try l.proj(&.{
                try p(&nb[0], i, "self_attn.q_proj.weight"),
                try p(&nb[1], i, "self_attn.k_proj.weight"),
                try p(&nb[2], i, "self_attn.v_proj.weight"),
            }, &.{ hidden, kv_width, kv_width }, hidden);
            df.layers[i] = .{
                .in_ln = try l.raw(try p(&nb[3], i, "input_layernorm.weight"), &.{hidden}),
                .post_ln = try l.raw(try p(&nb[4], i, "post_attention_layernorm.weight"), &.{hidden}),
                .q_norm = try l.raw(try p(&nb[5], i, "self_attn.q_norm.weight"), &.{cfg.head_dim}),
                .k_norm = try l.raw(try p(&nb[6], i, "self_attn.k_norm.weight"), &.{cfg.head_dim}),
                .a_base = try l.raw(try p(&nb[0], i, "attention_conv.base_kernel"), &.{ 2, cfg.conv_k, hidden }),
                .m_base = try l.raw(try p(&nb[1], i, "mlp_conv.base_kernel"), &.{ 2, cfg.conv_k, hidden }),
                .qkv = qkv,
                .kv = rowView(qkv, hidden, 2 * kv_width),
                .o = try l.proj(&.{try p(&nb[2], i, "self_attn.o_proj.weight")}, &.{hidden}, hidden),
                .gate_up = try l.proj(&.{
                    try p(&nb[3], i, "mlp.gate_proj.weight"),
                    try p(&nb[4], i, "mlp.up_proj.weight"),
                }, &.{ inter, inter }, hidden),
                .down = try l.proj(&.{try p(&nb[5], i, "mlp.down_proj.weight")}, &.{hidden}, inter),
                .a_dyn = try l.proj(&.{try p(&nb[6], i, "attention_conv.kernel_projection.weight")}, &.{cfg.dynWidth()}, hidden),
                .m_dyn = try l.proj(&.{try p(&nb[7], i, "mlp_conv.kernel_projection.weight")}, &.{cfg.dynWidth()}, hidden),
            };
        }
        df.weight_bytes = d.allocated - before;

        // scratch buffers
        const rows = max_block;
        const draft_rows = cfg.block - 1;
        df.taps = try d.allocZero(chunk_cap * cfg.ntaps * hidden * 2);
        df.ctx_a = try d.allocZero(chunk_cap * hidden * 2);
        df.ctx_b = try d.allocZero(chunk_cap * hidden * 2);
        df.ctx_kv = try d.allocZero(chunk_cap * 2 * kv_width * 2);
        df.x = try d.allocZero(rows * hidden * 2);
        df.h = try d.allocZero(rows * hidden * 2);
        df.h2 = try d.allocZero(rows * hidden * 2);
        df.ao = try d.allocZero(rows * hidden * 2);
        df.o = try d.allocZero(rows * hidden * 2);
        df.dyn = try d.allocZero(rows * cfg.dynWidth() * 2);
        df.qkv = try d.allocZero(rows * qkv_width * 2);
        df.qb = try d.allocZero(rows * hidden * 2);
        df.kb = try d.allocZero(rows * kv_width * 2);
        df.vb = try d.allocZero(rows * kv_width * 2);
        df.gu = try d.allocZero(rows * 2 * inter * 2);
        df.act = try d.allocZero(rows * inter * 2);
        df.part = try d.allocZero(rows * q_heads * df.maxChunks() * part_floats * 4);
        df.logits = try d.allocZero(draft_rows * vocab * 2);
        df.logits_tail = try d.allocZero(rows * shortlist.tail_rows * 2);
        df.pv = try d.allocZero(draft_rows * topk_groups * top_k * 4);
        df.pi = try d.allocZero(draft_rows * topk_groups * top_k * 4);
        df.tv = try d.allocZero(draft_rows * top_k * 4);
        df.ti = try d.allocZero(draft_rows * top_k * 4);
        df.merge_v = try d.allocZero(max_merge_sources * rows * top_k * 4);
        df.merge_i = try d.allocZero(max_merge_sources * rows * top_k * 4);
        df.hid = try d.allocZero(draft_rows * cfg.sel_rank * 2);
        df.out_id = try d.allocZero(max_block * 4);
        df.out_p = try d.allocZero(max_block * 4);
        d.dropStaging();
        return df;
    }

    /// Partial chunks of the longest key stream: window - 1 context keys and a full block.
    pub fn maxChunks(df: *const Drafter) usize {
        return (df.cfg.window - 1 + max_block + attend_chunk - 1) / attend_chunk;
    }

    /// A stream's drafter bytes (the ring and the verify window's taps).
    pub fn seqBytes(df: *const Drafter) usize {
        return df.ringBytes() + df.vtapsBytes();
    }

    pub fn ringBytes(df: *const Drafter) usize {
        return df.cfg.layers * 2 * df.ring * kv_width * 2;
    }

    fn vtapsBytes(df: *const Drafter) usize {
        return ld.max_verify_rows * df.cfg.ntaps * hidden * 2;
    }

    fn ringK(df: *const Drafter, ss: *const SeqState, l: usize) *anyopaque {
        return off(ss.ring.?, (2 * l) * df.ring * kv_width * 2);
    }

    fn ringV(df: *const Drafter, ss: *const SeqState, l: usize) *anyopaque {
        return off(ss.ring.?, (2 * l + 1) * df.ring * kv_width * 2);
    }

    pub fn initSeq(df: *const Drafter, d: *Dev, ss: *SeqState) !void {
        ss.* = .{ .ring = try d.allocZero(df.ringBytes()), .vtaps = try d.allocZero(df.vtapsBytes()) };
    }

    pub fn freeSeq(df: *const Drafter, d: *Dev, ss: *SeqState) void {
        if (ss.ring) |p| d.freeBuf(p, df.ringBytes());
        if (ss.vtaps) |p| d.freeBuf(p, df.vtapsBytes());
        ss.* = .{};
    }

    /// A pass's tap rows: the context taps from row `firstRow` in place, else the verify window's taps from row 0.
    pub fn passTaps(df: *const Drafter, ss: *const SeqState, inplace: bool, pos0: usize, rows: usize) ?struct { taps: *anyopaque, row0: usize } {
        if (inplace) return .{ .taps = df.taps, .row0 = Cursor.firstRow(pos0, rows, df.skip_below, df.ring) };
        return .{ .taps = ss.vtaps orelse return null, .row0 = 0 };
    }

    /// No context: the cursors restart and the ring holds zeros.
    pub fn resetSeq(df: *const Drafter, d: *Dev, ss: *SeqState) !void {
        try d.zeroBuf(ss.ring.?, df.ringBytes());
        ss.cur = .{};
        ss.widen.reset();
    }

    /// Reports whether this stream currently uses the narrowed Qwen4 vocabulary shortlist.
    pub fn isNarrow(df: *const Drafter, ss: *const SeqState) bool {
        return df.shortlist_enabled and !ss.widen.widened and df.vocab == shortlist.vocab_qwen4;
    }

    /// Returns the `[max_block, top_k]` value merge slot for source `src`.
    pub fn mergeSourceV(df: *const Drafter, src: usize) *anyopaque {
        return off(df.merge_v, src * max_block * top_k * 4);
    }

    /// Returns the `[max_block, top_k]` index merge slot for source `src`.
    pub fn mergeSourceI(df: *const Drafter, src: usize) *anyopaque {
        return off(df.merge_i, src * max_block * top_k * 4);
    }

    /// The target slot for the tap read right after layer `l`'s attention readout (tap layer l - 1), if any.
    pub fn tapSlotForNextLayer(df: *const Drafter, l: usize) ?usize {
        for (df.cfg.tapList(), 0..) |t, i| if (t + 1 == l) return i;
        return null;
    }

    /// Slot `tap` of `taps` for rows [row0, rows) of a pass: the mean of H's four streams, or a copy of `mixed`.
    pub fn captureTap(df: *const Drafter, d: *Dev, h: *anyopaque, mixed: *anyopaque, taps: *anyopaque, rows: usize, tap: usize, row0: usize) !void {
        if (row0 >= rows) return;
        const k = df.k;
        const grid: ze.GroupCount = .{ .x = @intCast(rows - row0), .y = hidden / 256 };
        const args = .{ taps, @as(i32, @intCast(tap)), @as(i32, @intCast(df.cfg.ntaps)), @as(i32, @intCast(row0)) };
        if (df.tap_mixed) try d.launch(k.tap_copy, grid, .{mixed} ++ args) else try d.launch(k.tap_hc_mean, grid, .{h} ++ args);
    }

    /// The context K/V of pass rows [0, ids.len) at `pos0` into the stream's ring, updating shortlist tracking.
    pub fn absorb(df: *Drafter, d: *Dev, ss: *SeqState, taps: *anyopaque, pos0: usize, ids: []const u32, skip_below: usize) !void {
        const n = ids.len;
        ss.widen.observeSlice(ids);
        const lo = Cursor.firstRow(pos0, n, skip_below, df.ring);
        const m = n - lo;
        if (m > 0) {
            if (m > df.chunk_cap) return error.WindowTooWide;
            const k = df.k;
            const eps: f32 = @floatCast(df.cfg.eps);
            const tw = df.cfg.ntaps * hidden * 2;
            try ops.linearBf16(d, df.fc, off(taps, lo * tw), df.ctx_a, m);
            try d.launch(k.rmsnorm, .{ .x = @intCast(m) }, .{ df.ctx_a, df.hidden_norm, df.ctx_b, eps });
            for (0..df.cfg.layers) |l| {
                const lw = &df.layers[l];
                try ops.linearBf16(d, lw.kv, df.ctx_b, df.ctx_kv, m);
                try d.launch(k.ctx_kv, .{ .x = @intCast(m), .y = @intCast(df.cfg.kv_heads) }, .{
                    df.ctx_kv, lw.k_norm, df.inv_freq, df.ringK(ss, l), df.ringV(ss, l), @as(i32, @intCast(pos0 + lo)), @as(i32, @intCast(df.ring)), eps,
                });
            }
        }
        ss.cur.absorbed(pos0, n, lo);
    }

    /// Up to `want` (at most block - 1) greedy drafts after `anchor` at `committed`, with the target's embed and head.
    pub fn propose(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, head: Projection, anchor: u32, committed: usize, want: usize, out: []u32, probs: []f64) !usize {
        const nd = try df.proposeSubmit(d, ss, ew, head, anchor, committed, @min(want, @min(out.len, probs.len)), 0);
        if (nd == 0) return 0;
        try d.sync();
        return df.proposeCollect(0, nd, out, probs);
    }

    /// Non-blocking TP=1 proposal submission into pinned host `slot` (`< max_async_slots`), with zero host sync.
    pub fn proposeSubmit(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, head: Projection, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
        if (head.n != df.vocab or slot >= max_async_slots) return 0;
        const nd = try df.proposeHidden(d, ss, ew, anchor, committed, want);
        if (nd == 0) return 0;
        if (df.isNarrow(ss)) {
            try df.proposeShortlistTp1Topk(d, head, nd);
            try df.proposeSelector(d, nd);
            try df.proposeWalkSubmit(d, anchor, nd, slot);
            return nd;
        }
        try ops.linearBf16(d, head, df.drafts(), df.logits, nd);
        try df.proposeSelector(d, nd);
        try df.proposeFinishSubmit(d, anchor, nd, slot);
        return nd;
    }

    /// Pure host collection after GPU sync for a proposal submitted into `slot`.
    pub fn proposeCollect(df: *const Drafter, slot: usize, nd: usize, out: []u32, probs: []f64) usize {
        const base = slot * max_block;
        for (0..nd) |i| {
            out[i] = @intCast(df.host_id[base + i]);
            probs[i] = df.host_p[base + i];
        }
        return nd;
    }

    /// Projects TP=1 shortlist head and tail slices in-place, selects top-16 per slice, and merges into `tv`/`ti`.
    pub fn proposeShortlistTp1Topk(df: *Drafter, d: *Dev, head: Projection, nd: usize) !void {
        const c = df.cfg;
        const k = df.k;
        const ndu: u32 = @intCast(nd);
        const mult: f32 = @floatCast(c.out_mult);
        const softcap: f32 = @floatCast(c.softcap);
        try ops.linearBf16(d, rowView(head, 0, shortlist.head_rows), df.drafts(), df.logits, nd);
        try d.launch(k.topk_1_off, .{ .x = topk_groups, .y = ndu }, .{
            df.logits, @as(i32, @intCast(shortlist.head_rows)), @as(i32, 0), mult, softcap, df.pv, df.pi,
        });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(0), df.mergeSourceI(0) });
        try ops.linearBf16(d, rowView(head, shortlist.tail_lo, shortlist.tail_rows), df.drafts(), df.logits_tail, nd);
        try d.launch(k.topk_1_off, .{ .x = topk_groups, .y = ndu }, .{
            df.logits_tail, @as(i32, @intCast(shortlist.tail_rows)), @as(i32, @intCast(shortlist.tail_lo)), mult, softcap, df.pv, df.pi,
        });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.mergeSourceV(1), df.mergeSourceI(1) });
        try d.launch(k.topk_merge, .{ .x = ndu }, .{
            df.merge_v, df.merge_i, @as(i32, 2), @as(i32, @intCast(max_block)), df.tv, df.ti,
        });
    }

    /// The final-norm hidden rows of drafts 1 .. nd (rows 1 .. nd of `h`, [nd, 2048] bf16).
    pub fn drafts(df: *const Drafter) *anyopaque {
        return off(df.h, hidden * 2);
    }

    /// Queues the drafter's layers and final norm on `d`, leaving the `nd` draft rows in `drafts()`.
    pub fn proposeHidden(df: *Drafter, d: *Dev, ss: *SeqState, ew: ld.EmbedW, anchor: u32, committed: usize, want: usize) !usize {
        const c = df.cfg;
        const nd = @min(want, c.block - 1);
        if (nd == 0 or ss.cur.end != committed) return 0;
        // causal: a row sees no later row, so only rows 0 .. nd run
        const rows = if (c.causal) nd + 1 else c.block;
        const k = df.k;
        const eps: f32 = @floatCast(c.eps);
        const ri: u32 = @intCast(rows);
        const span: u32 = hidden / 256;
        const anchor_i: i32 = @intCast(anchor);
        const mask_i: i32 = @intCast(c.mask_id);
        if (ew.dense) {
            try d.launch(k.embed_bf16, .{ .x = ri, .y = span }, .{ ew.w, df.x, anchor_i, mask_i });
        } else {
            try d.launch(k.embed_q4, .{ .x = ri, .y = span }, .{ ew.w, ew.s.?, ew.b.?, df.x, anchor_i, mask_i });
        }
        try d.launch(k.rmsnorm, .{ .x = ri }, .{ df.x, df.layers[0].in_ln, df.h, eps });

        const first = ss.cur.first(committed, c.window);
        const chunks = (committed - first + rows + attend_chunk - 1) / attend_chunk;
        const at: i32 = @intCast(committed);
        const attend_ints = .{ at, @as(i32, @intCast(first)), at, @as(i32, @intCast(df.ring)), @as(i32, @intCast(c.window)), @as(i32, @intCast(rows)), @as(i32, @intFromBool(c.causal)), @as(i32, @intCast(chunks)) };
        for (0..c.layers) |l| {
            const lw = &df.layers[l];
            const next_norm = if (l + 1 < c.layers) df.layers[l + 1].in_ln else df.norm;
            // attention: conv prepare, q/k/v, attention, o, conv finish, residual
            try ops.linearBf16(d, lw.a_dyn, df.h, df.dyn, rows);
            try d.launch(k.conv, .{ .x = ri, .y = span }, .{ df.h, df.dyn, lw.a_base, df.h2, @as(i32, 0) });
            try ops.linearBf16(d, lw.qkv, df.h2, df.qkv, rows);
            try d.launch(k.block_qkv, .{ .x = ri, .y = @intCast(q_heads + c.kv_heads) }, .{ df.qkv, lw.q_norm, lw.k_norm, df.inv_freq, df.qb, df.kb, df.vb, at, eps });
            try d.launch(k.attend, .{ .x = @intCast(c.kv_heads), .y = ri, .z = @intCast(chunks) }, .{ df.qb, df.kb, df.vb, df.ringK(ss, l), df.ringV(ss, l), df.part } ++ attend_ints);
            try d.launch(k.attend_merge, .{ .x = q_heads, .y = ri }, .{ df.part, df.ao, @as(i32, @intCast(chunks)) });
            try ops.linearBf16(d, lw.o, df.ao, df.o, rows);
            try d.launch(k.conv, .{ .x = ri, .y = span }, .{ df.o, df.dyn, lw.a_base, df.h2, @as(i32, 1) });
            try d.launch(k.add_rmsnorm, .{ .x = ri }, .{ df.x, df.h2, lw.post_ln, df.h, eps });
            // MLP: conv prepare, gate | up, SiLU product, down, conv finish, residual (then the next layer's norm)
            try ops.linearBf16(d, lw.m_dyn, df.h, df.dyn, rows);
            try d.launch(k.conv, .{ .x = ri, .y = span }, .{ df.h, df.dyn, lw.m_base, df.h2, @as(i32, 0) });
            try ops.linearBf16(d, lw.gate_up, df.h2, df.gu, rows);
            try d.launch(k.silu_mul, .{ .x = ri, .y = @intCast(c.inter / 256) }, .{ df.gu, df.act, @as(i32, @intCast(c.inter)) });
            try ops.linearBf16(d, lw.down, df.act, df.o, rows);
            try d.launch(k.conv, .{ .x = ri, .y = span }, .{ df.o, df.dyn, lw.m_base, df.h2, @as(i32, 1) });
            try d.launch(k.add_rmsnorm, .{ .x = ri }, .{ df.x, df.h2, next_norm, df.h, eps });
        }
        return nd;
    }

    /// Queues the candidate selector's hidden projection of the `nd` draft rows (reads `drafts()` only).
    pub fn proposeSelector(df: *Drafter, d: *Dev, nd: usize) !void {
        try ops.linearBf16(d, df.hp, df.drafts(), df.hid, nd);
    }

    /// Non-blocking walk and D2H copy into pinned host `slot` (`< max_async_slots`), with zero host sync.
    pub fn proposeWalkSubmit(df: *Drafter, d: *Dev, anchor: u32, nd: usize, slot: usize) !void {
        const base = slot * max_block;
        try d.launch(df.k.walk, .{ .x = 1 }, .{ df.tv, df.ti, df.hid, df.pcb, df.scb, @as(i32, @intCast(anchor)), @as(i32, @intCast(nd)), @as(i32, @intCast(df.vocab)), df.out_id, df.out_p });
        try d.copy(df.host_id[base..].ptr, df.out_id, nd * 4);
        try d.copy(df.host_p[base..].ptr, df.out_p, nd * 4);
    }

    /// Runs `fn_df2_walk` on precomputed `tv`/`ti` and `hid`, copies drafts back to host, and syncs.
    pub fn proposeWalkFromTopk(df: *Drafter, d: *Dev, anchor: u32, nd: usize, out: []u32, probs: []f64) !usize {
        try df.proposeWalkSubmit(d, anchor, nd, 0);
        try d.sync();
        return df.proposeCollect(0, nd, out, probs);
    }

    /// Non-blocking top-16 selection, walk, and D2H copy into pinned host `slot`, with zero host sync.
    pub fn proposeFinishSubmit(df: *Drafter, d: *Dev, anchor: u32, nd: usize, slot: usize) !void {
        const c = df.cfg;
        const k = df.k;
        const ndu: u32 = @intCast(nd);
        try d.launch(k.topk_1, .{ .x = topk_groups, .y = ndu }, .{ df.logits, @as(i32, @intCast(df.vocab)), @as(f32, @floatCast(c.out_mult)), @as(f32, @floatCast(c.softcap)), df.pv, df.pi });
        try d.launch(k.topk_2, .{ .x = ndu }, .{ df.pv, df.pi, df.tv, df.ti });
        try df.proposeWalkSubmit(d, anchor, nd, slot);
    }

    /// With the `nd` draft rows' logits in `logits` and the selector queued: top 16, the walk, the drafts read back.
    pub fn proposeFinish(df: *Drafter, d: *Dev, anchor: u32, nd: usize, out: []u32, probs: []f64) !usize {
        try df.proposeFinishSubmit(d, anchor, nd, 0);
        try d.sync();
        return df.proposeCollect(0, nd, out, probs);
    }
};
