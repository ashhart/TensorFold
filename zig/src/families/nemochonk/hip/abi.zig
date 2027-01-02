//! HIP arguments by value. Pointers are u64 device addresses; strides count elements, offsets count bytes.
const std = @import("std");
const c = @import("config.zig");

pub const log_rows = 16;
pub const seg_commit: u32 = 1;
pub const seg_tree: u32 = 2;
pub const chain_keep_path: u64 = 0xfedcba9876543210;
pub const gdp_stride = 18528; // BF16 Q[3072], K[9216], V[4608], gate[1536], decay[24], beta[72]
pub const dsa_stride = 4736; // BF16 Q[4096], K[256], V[256], index K[128]
pub const tile_rows = 16;
pub const topk_scratch = 9216;
pub const max_splits = 16;

/// One table entry per expert. OCP E2M1 low nibble first, one E8M0 scale per 32 input weights in a row.
pub const ExpertPtrs = extern struct {
    w1p: u64, // U8 [4096,384]
    w1s: u64, // U8 [4096,24]
    w2p: u64, // U8 [768,2048]
    w2s: u64, // U8 [768,128]
};

/// nc_route_plan(ids, offsets[513], tiles, n_tiles, args). The last tile of an expert can be partial.
pub const XpTile = extern struct {
    expert: u32,
    start: u32,
    count: u32,
    reserved: u32 = 0,
};

/// P = rows * topk. nc_xp_w1/w2(x, table, ids[P], y[P,N], args) consume BF16 token/pair rows respectively.
pub const XpArgs = extern struct {
    K: u32,
    N: u32,
    topk: u32 = c.topk,
    rows: u32,
    clamp_scale: f32,

    /// nc_xp_gather_x(x, ids, offsets, where[P], x_sorted[P,K], args) maps original pairs to sorted rows.
    pub fn w1(rows: u32) XpArgs {
        return .{ .K = c.latent, .N = c.intermediate, .rows = rows, .clamp_scale = c.clamp_scale };
    }

    /// nc_xp_w2_combine(xout, where or null, tw, norm or null, ynorm, args, eps) restores original pair order.
    pub fn w2(rows: u32) XpArgs {
        return .{ .K = c.intermediate, .N = c.latent, .rows = rows, .clamp_scale = 0 };
    }
};

/// nc_router_topk(logits, bias, ids, tw, args). F32 logits[rows,512], bias[512], U32 ids and F32 tw[rows,10].
pub const RouteArgs = extern struct {
    experts: u32 = c.experts,
    topk: u32 = c.topk,
    routed_scale: f32 = 3.16,
    bias_on_logits: u32 = 0,
};

/// nc_dense_bf16/f32 and their WMMA variants take (x, w, y, args); nc_lm_head takes (x, w, lut or null, y, args).
pub const DenseArgs = extern struct {
    K: u32, // BF16 x[rows,K], w[N,K]
    N: u32, // BF16 y[rows,N], except F32 router scores and logits
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    clamp_scale: f32 = 0, // 16 for squared ReLU W1 only
};

/// nc_rms_norm(x, w, y, args). BF16 x/y[rows,D] with independent row strides, BF16 w[D].
pub const NormArgs = extern struct {
    D: u32 = c.hidden,
    x_stride: u32 = c.hidden,
    y_stride: u32 = c.hidden,
    eps: f32 = 1e-5,
};

/// nc_embed_wide(ids, table, streams, D, rows) initializes BF16 streams[rows,3,D] from table[vocab,D].
pub const WideFastArgs = extern struct {
    D: u32 = c.hidden,
    rows: u32,
    eps: f32 = 1e-5,
    flags: u32 = 0, // 1 adds the shared expert, 2 enables a second read, 4 selects the MTP residual.
    ww: [3]f32 = @splat(0), // nc_wide_write(streams, upd, extra, args): write factor
    rt: [3]f32 = @splat(0), // retention factor
    f1: [3]f32 = @splat(0), // nc_wide_read_norm(streams, nw1, out1, nw2, out2, args): first read
    f2: [3]f32 = @splat(0), // nc_wide_write_read appends nw1, out1, nw2, out2 before args for two BF16 outputs
};

/// One contiguous segment of a round. Nibble i indexes a replay row, tree parent or save slot; 15 means no save.
pub const GdpSeg = extern struct {
    first: u32,
    rows: u32,
    kept: u32,
    flags: u32,
    slot: u32,
    pad: u32 = 0,
    keep_path: u64 = chain_keep_path,
    parent_nibbles: u64 = 0,
    save_nibbles: u64 = std.math.maxInt(u64),
};

/// tf_nc_gdp_dec(qkvg, y, segs, state, weights, args). BF16 y[rows,1536]; QKVG has 18528 BF16 words per row.
pub const GdpArgs = extern struct {
    log_rows: u32 = 16,
    eps: f32 = 1e-5,
    h_num: u32 = 24,
};

/// Each plane spans all slots. Tree scratch is shared across layers for one speculative tree at a time.
pub const GdpState = extern struct {
    S: u64, // F32 [slots,24,64,128]
    conv: u64, // BF16 [slots,24,3,704]
    log_g: u64, // F32 [slots,16,24]
    log_k: u64, // F32 [slots,16,24,3,128]
    log_u: u64, // F32 [slots,16,24,3,64]
    log_x: u64, // BF16 [slots,16,24,704]
    tree_S: u64 = 0, // F32 [15,24,64,128]
    tree_conv: u64 = 0, // BF16 [15,24,3,704]
};

/// BF16 depthwise weights [3072,4], [9216,4], [4608,4], two vectors [24] and the output norm [1536].
pub const GdpWeights = extern struct {
    conv_q: u64,
    conv_k: u64,
    conv_v: u64,
    A_log: u64,
    dt_bias: u64,
    o_norm: u64,
};

/// gdp_u is F32 [rows,1536]. All offsets are from scr, indexed by [head,chunk] then the dimensions below.
pub const GdpChunkArgs = extern struct {
    rows: u32,
    nc: u32, // ceil(rows / 21): 21 tokens x 3 updates fit in 64 steps
    slot: u32,
    eps: f32 = 1e-5,
    h_num: u32 = 24,
    pad_h: u32 = 0,
    off_q: u64, // BF16 [32,128]
    off_k: u64, // BF16 [64,128]
    off_v: u64, // BF16 [64,64]
    off_w: u64, // BF16 [64,128]
    off_u: u64, // BF16 [64,64]
    off_kdt: u64, // BF16 [128,64]
    off_m: u64, // BF16 [32,64]
    off_lg: u64, // F32 [64]
    off_bt: u64, // F32 [64]
    off_gend: u64, // F32 scalar
};

/// has_ix: 0 disables the index, 1 selects the packed compatibility layout, 2 selects the served BF16 layout.
pub const ix_bf16 = 2;
pub const IndexKey = extern struct { values: [128]u16 };

/// Host references for one layer. KV and IX are separate kernel arguments starting at slot zero.
pub const DsaState = struct { kv: u64, ix: u64, slot_keys: u32 };

/// Logical cache coordinate. A nonzero ancestor mask includes the current tree row and its parents since base_pos.
pub const DsaRow = extern struct {
    slot: u32,
    pos: u32,
    anc_mask: u32 = 0,
    base_pos: u32 = 0,
};

/// tf_nc_dsa_kv_ix_write(qkv, kv, ln_w, ln_b, ix, mrows, args) writes BF16 KV[slot,pos,2,256].
pub const DsaArgs = extern struct {
    rows: u32, // full round for MQA, current sub-batch for index selection
    slot_keys: u32, // physical cache stride in tokens, not the current active length
    topk: u32 = c.index_topk, // tf_nc_dsa_ix_topk(scores, mrows, idx, args)
    use_sparse: u32,
    splits: u32,
    qkv_stride: u32 = dsa_stride,
    has_ix: u32 = ix_bf16,
    row_base: u32 = 0,
    n_heads: u32 = 16, // tf_nc_dsa_mqa_direct/prefill(qkv, kv, mrows, idx, out, args): BF16 out[rows,16,256]
};

const launch = @import("hip").launch;

/// Host-side pack for tf_nc_dsa_kv_compact(kv, ix, slot, slot_keys, base, kept, keep_path, has_ix).
pub const Compact = struct {
    slot: u32,
    slot_keys: u32,
    base: u32,
    kept: u32,
    keep_path: u64, // accepted path nibbles are source row indices relative to base
    has_ix: u32 = ix_bf16,

    pub fn pack(a: Compact, kv: u64, ix: u64) !launch.Args {
        var out: launch.Args = .{};
        inline for (.{ kv, ix, a.slot, a.slot_keys, a.base, a.kept, a.keep_path, a.has_ix }) |arg| try out.add(arg);
        return out;
    }
};

fn grid(threads: u32, x: u32, y: u32) launch.Config {
    return .{ .grid = .{ .x = x, .y = y }, .block = .{ .x = threads } };
}

fn ceil(n: u32, d: u32) u32 {
    return n / d + @as(u32, @intFromBool(n % d != 0));
}

/// Upper bound on tiles when each expert's final tile may be partial. Shared by the planner and the WMMA grid.
pub fn tileCapacity(rows: u32) u32 {
    return c.experts + ceil(rows * c.topk, tile_rows);
}

/// HIP launch configs for admitted rounds. Grid x carries the large dimension, never the limited grid y.
pub const Grid = struct {
    pub const route_plan = grid(512, 1, 1);
    pub const gather_x = grid(128, 128, 1);
    pub const gdp_recur = grid(128, 2, 24); // tf_nc_gdp_chunk_recur(qkvg, scr, gdp_u, state, chunk)
    pub const compact = grid(256, 1, 1);

    /// Embedding, norm, wide residual, W2 combine, KV/index write, MQA direct and MQA prefill.
    pub fn row(rows: u32) launch.Config {
        return grid(256, rows, 1);
    }

    pub fn router(rows: u32) launch.Config {
        return grid(32, rows, 1);
    }

    pub fn dense(d: DenseArgs, wmma: bool) launch.Config {
        if (wmma) return grid(512, ceil(d.N, 128), ceil(d.rows, if (d.N < 128) 16 else 128));
        const span: u32 = if (d.rows <= log_rows) log_rows else 8;
        return grid(128, ceil(d.N, if (d.K <= c.latent) 16 else 4), ceil(d.rows, span));
    }

    /// nc_xp_w1_wmma/w2_wmma(x_sorted, table, tiles, n_tiles, y_sorted, args) use sorted BF16 pair rows.
    pub fn xp(layer: enum { w1, w2 }, rows: u32, wmma: bool) launch.Config {
        const n: u32 = if (layer == .w1) c.intermediate else c.latent;
        if (wmma) return grid(256, ceil(n, 128), tileCapacity(rows));
        return grid(128, ceil(n, if (layer == .w1) 16 else 4), rows * c.topk);
    }

    pub fn gdpDecode(segments: u32) launch.Config {
        return grid(512, 24, segments);
    }

    /// tf_nc_gdp_chunk_qkv(qkvg, scr, state, weights, chunk), then tf_nc_gdp_chunk_wy(scr, chunk).
    pub fn gdpChunk(nc: u32) launch.Config {
        return grid(128, 24, nc);
    }

    /// tf_nc_gdp_onorm(gdp_u, o_norm, y, eps, h_num).
    pub fn gdpNorm(rows: u32) launch.Config {
        return grid(128, rows, 6);
    }

    /// tf_nc_dsa_mqa_attend(qkv, kv, mrows, idx, partial, args) produces F32 [rows,16,splits,258].
    pub fn attend(rows: u32, splits: u32) launch.Config {
        return grid(256, splits, rows);
    }

    /// tf_nc_dsa_mqa_merge(partial, out, args) merges the 256 values and two softmax statistics per split.
    pub fn merge(rows: u32) launch.Config {
        return grid(256, 16, rows);
    }
};

/// Host iterator for one DSA score sub-batch. Reuse scratch only after all steps for this batch have finished.
pub const Index = struct {
    pub const Op = enum { scores, topk, init, hist, pick, count, scatter };
    pub const Refs = struct {
        q_ix: u64, // BF16 [rows,4,128]
        w_ix: u64, // BF16 [rows,4]
        ix: u64, // BF16 [slots,slot_keys,128]
        mrows: u64, // DsaRow[rows]
        scores: u64, // F32 [sub_rows,slot_keys]
        idx: u64, // U32 [rows,2048], addressed at row_base + r
        scratch: u64, // [sub_rows,9216 bytes]
    };

    pub const Step = struct {
        op: Op,
        cfg: launch.Config,
        pass: u32 = 0, // histogram and pick passes 0 through 3

        /// Pack tf_nc_dsa_ix_scores, tf_nc_dsa_ix_topk or one of its striped stages in C argument order.
        pub fn pack(s: Step, a: DsaArgs, r: Refs) !launch.Args {
            var out: launch.Args = .{};
            switch (s.op) {
                .scores => inline for (.{ r.q_ix, r.w_ix, r.ix, r.mrows, r.scores, a }) |v| try out.add(v),
                .topk => inline for (.{ r.scores, r.mrows, r.idx, a }) |v| try out.add(v),
                .init, .scatter => inline for (.{ r.scores, r.mrows, r.idx, r.scratch, a }) |v| try out.add(v),
                .hist => inline for (.{ r.scores, r.mrows, r.scratch, a, s.pass }) |v| try out.add(v),
                .pick => inline for (.{ r.scratch, a, s.pass }) |v| try out.add(v),
                .count => inline for (.{ r.scores, r.mrows, r.scratch, a }) |v| try out.add(v),
            }
            return out;
        }
    };

    args: DsaArgs,
    active: u32,
    striped: bool,
    at: u32 = 0,

    pub fn init(args: DsaArgs, active: u32) !Index {
        if (active == 0 or active > args.slot_keys or args.rows == 0 or args.slot_keys > c.max_context or
            (args.use_sparse != 0 and args.has_ix == 0)) return error.InvalidSelection;
        return .{ .args = args, .active = active, .striped = args.rows <= 16 and active > 8192 };
    }

    pub fn next(i: *Index) ?Step {
        if (i.args.use_sparse == 0 or i.at >= (if (i.striped) @as(u32, 12) else 2)) return null;
        const n = i.args.rows;
        const single = Grid.row(n);
        const parallel = grid(256, 64, n);
        const j = i.at;
        i.at += 1;
        if (j == 0) return .{ .op = .scores, .cfg = grid(128, ceil(i.active, 32), n) };
        if (!i.striped) return .{ .op = .topk, .cfg = single };
        return switch (j) {
            1 => .{ .op = .init, .cfg = single },
            2...9 => .{
                .op = if (j % 2 == 0) .hist else .pick,
                .cfg = if (j % 2 == 0) parallel else single,
                .pass = (j - 2) / 2,
            },
            10 => .{ .op = .count, .cfg = parallel },
            11 => .{ .op = .scatter, .cfg = parallel },
            else => unreachable,
        };
    }
};

test "a full target verify group shares each dense column across all sixteen rows" {
    for (1..log_rows + 1) |n| {
        const d: DenseArgs = .{ .K = 3072, .N = c.vocab, .rows = @intCast(n), .x_stride = 3072, .y_stride = c.vocab };
        try checkGrid(Grid.dense(d, false), 128, 65536, 1);
    }
}

test "HIP launch dimensions cover full prefill, small expert tiles, GDP recurrence and split MQA" {
    const dense: DenseArgs = .{ .K = 3072, .N = 262144, .rows = 17, .x_stride = 3072, .y_stride = 262144 };
    const up: DenseArgs = .{ .K = 768, .N = 3072, .rows = 1, .x_stride = 768, .y_stride = 3072 };
    try checkGrid(Grid.dense(dense, false), 128, 65536, 3);
    try checkGrid(Grid.dense(dense, true), 512, 2048, 1);
    var prompt = dense;
    prompt.N = 9216;
    prompt.y_stride = gdp_stride;
    prompt.rows = 2048;
    try checkGrid(Grid.dense(prompt, true), 512, 72, 16);
    for ([_]u32{ 24, 72 }) |n| {
        prompt.N = n;
        try checkGrid(Grid.dense(prompt, true), 512, 1, 128);
    }
    prompt.N = 144;
    prompt.rows = 129;
    try checkGrid(Grid.dense(prompt, true), 512, 2, 2);
    try checkGrid(Grid.dense(up, false), 128, 192, 1);
    try checkGrid(Grid.xp(.w1, 2048, false), 128, 256, 20480);
    try checkGrid(Grid.xp(.w2, 1, false), 128, 192, 10);
    try checkGrid(Grid.xp(.w1, 2048, true), 256, 32, 1792);
    try checkGrid(Grid.xp(.w2, 2, true), 256, 6, 514);
    try checkGrid(Grid.router(2048), 32, 2048, 1);
    try checkGrid(Grid.route_plan, 512, 1, 1);
    try checkGrid(Grid.gather_x, 128, 128, 1);
    try checkGrid(Grid.row(17), 256, 17, 1);
    try checkGrid(Grid.gdpDecode(8), 512, 24, 8);
    try checkGrid(Grid.gdpChunk(98), 128, 24, 98);
    try checkGrid(Grid.gdp_recur, 128, 2, 24);
    try checkGrid(Grid.gdpNorm(2048), 128, 2048, 6);
    try checkGrid(Grid.attend(32, 16), 256, 16, 32);
    try checkGrid(Grid.merge(32), 256, 16, 32);
    try checkGrid(Grid.compact, 256, 1, 1);
}

fn checkGrid(cfg: launch.Config, threads: u32, x: u32, y: u32) !void {
    try cfg.validate();
    try std.testing.expectEqual(threads, cfg.block.x);
    try std.testing.expectEqual(x, cfg.grid.x);
    try std.testing.expectEqual(y, cfg.grid.y);
}

test "striped index selection orders four histogram and pick passes and switches at the short-row boundary" {
    const args: DsaArgs = .{ .rows = 8, .row_base = 8, .slot_keys = c.max_context, .use_sparse = 1, .splits = 16 };
    var select = try Index.init(args, 8193);
    const order = [_]Index.Op{ .scores, .init, .hist, .pick, .hist, .pick, .hist, .pick, .hist, .pick, .count, .scatter };
    for (order, 0..) |op, i| {
        const step = select.next().?;
        try std.testing.expectEqual(op, step.op);
        const packed_step = try step.pack(args, .{
            .q_ix = 1,
            .w_ix = 2,
            .ix = 3,
            .mrows = 4,
            .scores = 5,
            .idx = 6,
            .scratch = 7,
        });
        const expected_count: usize = switch (op) {
            .scores => 6,
            .init, .hist, .scatter => 5,
            .topk, .count => 4,
            .pick => 3,
        };
        try std.testing.expectEqual(expected_count, packed_step.count);
        const with_pass = op == .hist or op == .pick;
        const at = packed_step.offsets[packed_step.count - (if (with_pass) @as(usize, 2) else 1)];
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&args), packed_step.storage[at..][0..@sizeOf(DsaArgs)]);
        if (with_pass) {
            const pass_at = packed_step.offsets[packed_step.count - 1];
            try std.testing.expectEqual(step.pass, std.mem.readInt(u32, packed_step.storage[pass_at..][0..4], .little));
        }
        switch (op) {
            .scores => try checkGrid(step.cfg, 128, 257, 8),
            .hist, .count, .scatter => try checkGrid(step.cfg, 256, 64, 8),
            .init, .pick => try checkGrid(step.cfg, 256, 8, 1),
            .topk => unreachable,
        }
        if (op == .hist or op == .pick) try std.testing.expectEqual((i - 2) / 2, step.pass);
    }
    try std.testing.expect(select.next() == null);
    var single = try Index.init(args, 8192);
    try std.testing.expectEqual(.scores, single.next().?.op);
    try std.testing.expectEqual(.topk, single.next().?.op);
    try std.testing.expect(single.next() == null);
    var wide = args;
    wide.rows = 17;
    var many = try Index.init(wide, c.max_context);
    try checkGrid(many.next().?.cfg, 128, 32768, 17);
    try std.testing.expectEqual(.topk, many.next().?.op);
    try std.testing.expectError(error.InvalidSelection, Index.init(wide, c.max_context + 1));
    wide.use_sparse = 0;
    var dense = try Index.init(wide, 2048);
    try std.testing.expect(dense.next() == null);
}

test "HIP C parameter sizes and 64-bit boundaries" {
    const equal = std.testing.expectEqual;
    try equal(32, @sizeOf(ExpertPtrs));
    try equal(24, @offsetOf(ExpertPtrs, "w2s"));
    try equal(16, @sizeOf(XpTile));
    try equal(20, @sizeOf(XpArgs));
    try equal(24, @sizeOf(DenseArgs));
    try equal(16, @sizeOf(RouteArgs));
    try equal(12, @offsetOf(RouteArgs, "bias_on_logits"));
    try equal(16, @sizeOf(NormArgs));
    try equal(64, @sizeOf(WideFastArgs));
    try equal(52, @offsetOf(WideFastArgs, "f2"));
    try equal(48, @sizeOf(GdpSeg));
    try equal(24, @offsetOf(GdpSeg, "keep_path"));
    try equal(12, @sizeOf(GdpArgs));
    try equal(64, @sizeOf(GdpState));
    try equal(48, @sizeOf(GdpWeights));
    try equal(104, @sizeOf(GdpChunkArgs));
    try equal(24, @offsetOf(GdpChunkArgs, "off_q"));
    try equal(96, @offsetOf(GdpChunkArgs, "off_gend"));
    try equal(16, @sizeOf(DsaRow));
    try equal(36, @sizeOf(DsaArgs));
    try equal(28, @offsetOf(DsaArgs, "row_base"));
    const d: DsaArgs = .{ .rows = 1, .slot_keys = 4096, .use_sparse = 1, .splits = 16 };
    const compact: Compact = .{ .slot = 0, .slot_keys = 4096, .base = 1, .kept = 2, .keep_path = 0x20 };
    try equal(2, d.has_ix);
    try equal(d.has_ix, compact.has_ix);
}

// Pin each name, not just its ordinal. Swapping two same-width fields must break the build.
fn layout(comptime T: type, comptime bytes: usize, comptime alignment: usize, comptime offsets: anytype) void {
    const names = @typeInfo(T).@"struct".field_names;
    const count = @typeInfo(@TypeOf(offsets)).@"struct".field_names.len;
    if (@sizeOf(T) != bytes or @alignOf(T) != alignment or names.len != count)
        @compileError("bad HIP layout: " ++ @typeName(T));
    for (names) |name| {
        if (@offsetOf(T, name) != @field(offsets, name))
            @compileError("bad HIP field: " ++ @typeName(T) ++ "." ++ name);
    }
}

comptime {
    @setEvalBranchQuota(4000);
    layout(ExpertPtrs, 32, 8, .{ .w1p = 0, .w1s = 8, .w2p = 16, .w2s = 24 });
    layout(XpTile, 16, 4, .{ .expert = 0, .start = 4, .count = 8, .reserved = 12 });
    layout(XpArgs, 20, 4, .{ .K = 0, .N = 4, .topk = 8, .rows = 12, .clamp_scale = 16 });
    layout(RouteArgs, 16, 4, .{ .experts = 0, .topk = 4, .routed_scale = 8, .bias_on_logits = 12 });
    layout(DenseArgs, 24, 4, .{ .K = 0, .N = 4, .rows = 8, .x_stride = 12, .y_stride = 16, .clamp_scale = 20 });
    layout(NormArgs, 16, 4, .{ .D = 0, .x_stride = 4, .y_stride = 8, .eps = 12 });
    layout(WideFastArgs, 64, 4, .{
        .D = 0,
        .rows = 4,
        .eps = 8,
        .flags = 12,
        .ww = 16,
        .rt = 28,
        .f1 = 40,
        .f2 = 52,
    });
    layout(GdpSeg, 48, 8, .{
        .first = 0,
        .rows = 4,
        .kept = 8,
        .flags = 12,
        .slot = 16,
        .pad = 20,
        .keep_path = 24,
        .parent_nibbles = 32,
        .save_nibbles = 40,
    });
    layout(GdpArgs, 12, 4, .{ .log_rows = 0, .eps = 4, .h_num = 8 });
    layout(GdpState, 64, 8, .{
        .S = 0,
        .conv = 8,
        .log_g = 16,
        .log_k = 24,
        .log_u = 32,
        .log_x = 40,
        .tree_S = 48,
        .tree_conv = 56,
    });
    layout(GdpWeights, 48, 8, .{ .conv_q = 0, .conv_k = 8, .conv_v = 16, .A_log = 24, .dt_bias = 32, .o_norm = 40 });
    layout(GdpChunkArgs, 104, 8, .{
        .rows = 0,
        .nc = 4,
        .slot = 8,
        .eps = 12,
        .h_num = 16,
        .pad_h = 20,
        .off_q = 24,
        .off_k = 32,
        .off_v = 40,
        .off_w = 48,
        .off_u = 56,
        .off_kdt = 64,
        .off_m = 72,
        .off_lg = 80,
        .off_bt = 88,
        .off_gend = 96,
    });
    layout(IndexKey, 256, 2, .{ .values = 0 });
    layout(DsaRow, 16, 4, .{ .slot = 0, .pos = 4, .anc_mask = 8, .base_pos = 12 });
    layout(DsaArgs, 36, 4, .{
        .rows = 0,
        .slot_keys = 4,
        .topk = 8,
        .use_sparse = 12,
        .splits = 16,
        .qkv_stride = 20,
        .has_ix = 24,
        .row_base = 28,
        .n_heads = 32,
    });
}
