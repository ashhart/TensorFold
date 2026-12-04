//! Inkling 2's glue on the Intel GPU (glue.cl): the launch plan of embed, mix, conv, router, head and projections.
const std = @import("std");
const config = @import("config.zig");
/// The projections' tile tables (xpu_proj.zig), for the callers that build a weight.
pub const proj = @import("xpu_proj.zig");

pub const Ptr = ?*anyopaque;

/// `p` moved `bytes` on.
pub fn at(p: Ptr, bytes: usize) Ptr {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

/// Work-items a row of the mix, the embedding and the norms is held by (glue_common.h WG).
pub const row_items = 256;
/// Mix work-groups a row when few rows are in flight: each recomputes the tiny scores and holds some columns.
pub const mix_few_rows = 8;
/// Weight bytes the sibling work-groups of a mix ask from memory (L2 holds 24 MiB), and how many groups ask.
pub const prefetch_bytes: u32 = 8 << 20;
pub const prefetch_groups: u32 = 8;
/// Most states a mix sums (glue_common.h MAXN): the parser's blocks plus the partial.
pub const max_states = config.max_blocks + 1;
/// Rows a conv work-group runs a stream's rows in, and a launch's rows for the projections (ink2_proj).
pub const conv_rows = 32;
pub const proj_rows = 32;
/// Rows a conv log keeps of an exact window (glue_common.h CONV_LOG less the three inputs before it).
pub const log_window = 16;
pub const log_rows = log_window + 3;
/// Most experts and picks ink2_topk holds (8 chunks of 16 scores a lane; 16 ids in local memory).
pub const max_experts = 128;
pub const max_picks = 16;
/// Logit rows one head pass holds, and the vocabulary a softcap work-group scans.
pub const logit_rows = 64;
pub const softcap_chunk = 4096;
/// The widest row ink2_dense chains: 6 sub-groups of 4 chunks of 128 columns.
pub const dense_columns = 3072;
/// The kernels fold this epsilon into the mix's norm (ink2_mix): the config (fromText) and embed refuse another.
pub const mix_eps: f32 = 1e-6;

/// What the image is built for: glue_common.h's HIDDEN and KV_WIDTH, and the shapes its launches take.
pub const Geometry = struct {
    hidden: u32,
    heads: u32,
    kv_heads: u32,
    experts: u32,
    topk: u32,
    vocab: u32,
    unpadded_vocab: u32,

    /// The image's two builds: Mini's (no -DHIDDEN or -DKV_WIDTH) and Mini-tiny's (-DHIDDEN=256 -DKV_WIDTH=256).
    pub const Variant = enum { mini, tiny };

    /// Mini's geometry: the default build.
    pub const compiled: Geometry = .{ .hidden = 2304, .heads = 24, .kv_heads = 8, .experts = 128, .topk = 8, .vocab = 201024, .unpadded_vocab = 200058 };

    /// The Mini-tiny checkpoint's geometry: the second build.
    pub const compiled_tiny: Geometry = .{ .hidden = 256, .heads = 4, .kv_heads = 2, .experts = 16, .topk = 4, .vocab = 201024, .unpadded_vocab = 200058 };

    /// The build a geometry runs on, or null if neither was compiled for its hidden and key widths.
    pub fn variant(g: Geometry) ?Variant {
        if (g.hidden == compiled.hidden and g.kvWidth() == compiled.kvWidth()) return .mini;
        if (g.hidden == compiled_tiny.hidden and g.kvWidth() == compiled_tiny.kvWidth()) return .tiny;
        return null;
    }

    /// The geometry of a config's glue; refuses one no build was compiled for.
    pub fn fromText(t: config.Text) error{Inkling2Geometry}!Geometry {
        const l = t.local;
        if (l.q != t.global.q or l.kv != t.global.kv or l.dim != config.head_dim or t.global.dim != config.head_dim) return error.Inkling2Geometry;
        if (t.eps != mix_eps) return error.Inkling2Geometry;
        const g: Geometry = .{ .hidden = t.hidden, .heads = l.q, .kv_heads = l.kv, .experts = t.experts, .topk = t.topk, .vocab = t.vocab, .unpadded_vocab = t.unpadded_vocab };
        try g.check();
        return g;
    }

    /// Refuses what the image's constants and the kernels' tiles do not cover: HIDDEN, KV_WIDTH, K and row multiples.
    pub fn check(g: Geometry) error{Inkling2Geometry}!void {
        if (g.variant() == null) return error.Inkling2Geometry;
        if (g.heads == 0 or g.kv_heads == 0 or g.queryWidth() % 256 != 0 or g.hidden % 256 != 0) return error.Inkling2Geometry;
        if (g.experts == 0 or g.experts > max_experts or g.topk == 0 or g.topk > g.experts or g.topk > max_picks) return error.Inkling2Geometry;
        if (g.vocab % 16 != 0 or g.unpadded_vocab == 0 or g.unpadded_vocab > g.vocab) return error.Inkling2Geometry;
    }

    pub fn queryWidth(g: Geometry) u32 {
        return g.heads * config.head_dim;
    }

    pub fn kvWidth(g: Geometry) u32 {
        return g.kv_heads * config.head_dim;
    }

    /// Mix work-groups a row when `rows` are few: one a 256-column slice.
    pub fn mixGroups(g: Geometry) u32 {
        return (g.hidden + row_items - 1) / row_items;
    }

    /// Softcap work-groups a row: the unpadded vocabulary in chunks of `softcap_chunk`.
    pub fn headChunks(g: Geometry) u32 {
        return (g.unpadded_vocab + softcap_chunk - 1) / softcap_chunk;
    }

    /// Bytes of one slot's conv log for `visits` visits: [visit][4 convs][log_rows][hidden] bf16.
    pub fn logSlotBytes(g: Geometry, visits: u32) usize {
        return @as(usize, visits) * 4 * log_rows * g.hidden * 2;
    }

    /// Where the log of conv `kind` (0 k, 1 v, 2 attention, 3 mlp) of visit `v` starts, over `slots` slots.
    pub fn logOffset(g: Geometry, v: u32, kind: u32, slots: u32) usize {
        return (@as(usize, v) * 4 + kind) * slots * log_rows * g.hidden * 2;
    }
};

/// Byte offsets of the fused projections' slices in a layer's `pj` buffer for R rows (ink2_proj's output).
pub const Slices = struct {
    q: usize,
    k: usize,
    v: usize,
    rel: usize,
    gate: usize,
    sink: usize,
    dynk: usize,
    dynv: usize,
    end: usize,

    pub fn of(g: Geometry, rows: usize) Slices {
        var s: Slices = undefined;
        s.q = 0;
        s.k = s.q + rows * g.queryWidth() * 2;
        s.v = s.k + rows * g.kvWidth() * 2;
        s.rel = s.v + rows * g.kvWidth() * 2;
        s.gate = s.rel + rows * g.heads * config.d_rel * 2;
        s.sink = s.gate + rows * g.queryWidth() * 2;
        s.dynk = s.sink + rows * g.heads * 2;
        s.dynv = s.dynk + rows * proj.tapColumns(g.kv_heads) * 2;
        s.end = s.dynv + rows * proj.tapColumns(g.kv_heads) * 2;
        return s;
    }
};

/// One stream's rows in a conv call: rows row0.. of the batch, the state slot they read and leave.
pub const ConvSeg = extern struct { row0: i32, n: i32, slot: i32, pad: i32 = 0 };

/// Which conv: the key or value (out), the attention one (residual = base + conv), the mlp one (experts' sum in).
pub const ConvMode = enum(i32) { kv = 0, attention = 1, mlp = 2 };

/// The weights and buffers of one conv launch; the state is read and written in place.
pub const Conv = struct {
    mode: ConvMode,
    width: u32,
    x: Ptr,
    w: Ptr,
    dyn: Ptr = null,
    state: Ptr,
    base: Ptr = null,
    resid: Ptr = null,
    out: Ptr = null,
    eo: Ptr = null,
    ew: Ptr = null,
    segs: Ptr,
    n_segs: u32,
    max_rows: u32,
    log: Ptr = null,
};

/// The key and value convs in one launch: group y of the grid is stream y / 2, key or value by y % 2.
pub const ConvPair = struct {
    x: [2]Ptr,
    w: [2]Ptr,
    dyn: [2]Ptr = .{ null, null },
    state: [2]Ptr,
    out: [2]Ptr,
    log: [2]Ptr = .{ null, null },
    segs: Ptr,
    n_segs: u32,
    max_rows: u32,
};

/// The block attention residual and the norm after it (one or two launches): see Glue.mix.
pub const Mix = struct {
    rows: u32,
    blocks: u32,
    states: Ptr, // the stored blocks [blocks][rows][hidden] bf16
    p16: Ptr = null, // the partial as bf16 or fp32 (one of the two)
    p32: Ptr = null,
    query: Ptr = null, // null: the norm of the partial alone
    queries: u32,
    h: Ptr = null, // the mix's fp32 output [queries][rows][hidden], the norm's input; null with no query
    norm_w: Ptr,
    norm_stride: i64,
    out: Ptr = null, // bf16 normed rows, null for the raw mix
    rinv: Ptr = null,
    next_w: Ptr = null, // the next projection's weight rows the sibling work-groups prefetch, `next_rows` of them
    next_rows: u32 = 0,
};

/// A projection weight with its tile table: ink2_proj reads `tiles` tiles of it.
pub const Weight = struct { w: Ptr, tiles: Ptr, n_tiles: u32 };

/// Rows of the final mix whose logits are wanted, staged contiguous at stride hidden in `x`.
pub const Head = struct { rows: u32, x: Ptr, w: Weight, logits: Ptr, capped: Ptr, best: Ptr, best_id: Ptr, top_v: Ptr, top_id: Ptr };

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, indirect(ctx, kernel), dispatch(kernel, ...).
pub fn Glue(comptime Dev: type) type {
    return struct {
        pub const Kernels = struct {
            geometry: Geometry,
            mod: Dev.Module,
            embed: Dev.Kernel,
            mix: Dev.Kernel,
            mix_norm: Dev.Kernel,
            conv: Dev.Kernel,
            conv_keep: Dev.Kernel,
            topk: Dev.Kernel,
            softcap: Dev.Kernel,
            top1: Dev.Kernel,
            dense: Dev.Kernel,
            proj: Dev.Kernel,

            const names = .{
                .{ "embed", "ink2_embed", 256 },
                .{ "mix", "ink2_mix", 256 },
                .{ "mix_norm", "ink2_mix_norm", 256 },
                .{ "conv", "ink2_conv", 128 },
                .{ "conv_keep", "ink2_conv_keep", 128 },
                .{ "topk", "ink2_topk", 16 },
                .{ "softcap", "ink2_softcap", 256 },
                .{ "top1", "ink2_top1", 16 },
                .{ "dense", "ink2_dense", 96 },
                .{ "proj", "ink2_proj", 128 },
            };

            pub fn load(ctx: *const Dev.Context, image: []const u8, geometry: Geometry) !Kernels {
                try geometry.check();
                if (image.len == 0) return error.BuiltWithoutKernels;
                var k: Kernels = undefined;
                k.geometry = geometry;
                k.mod = try Dev.load(ctx, image);
                errdefer Dev.unload(&k.mod);
                var made: usize = 0;
                errdefer {
                    inline for (names, 0..) |n, i| {
                        if (i < made) Dev.deinit(&@field(k, n[0]));
                    }
                }
                inline for (names) |n| {
                    @field(k, n[0]) = try Dev.kernel(k.mod, n[1], .{ n[2], 1, 1 });
                    made += 1;
                }
                // the key and value convs of one launch reach the value buffers from the key pointers (ConvPair)
                try Dev.indirect(ctx, k.conv);
                return k;
            }

            pub fn unload(k: *Kernels) void {
                inline for (names) |n| Dev.deinit(&@field(k, n[0]));
                Dev.unload(&k.mod);
                k.* = undefined;
            }
        };

        /// Each row's embedding row of its id, normed: bf16 [rows][hidden].
        pub fn embed(k: *const Kernels, s: Dev.Stream, rows: u32, ids: Ptr, table: Ptr, w: Ptr, out: Ptr, eps: f32) !void {
            if (rows == 0) return error.Inkling2Rows;
            if (eps != mix_eps) return error.Inkling2Eps; // the mix norm has this epsilon written in: one value for the model
            try Dev.dispatch(k.embed, s, .{ rows, 1, 1 }, .{ ids, table, w, out, @as(i32, @intCast(k.geometry.hidden)), eps });
        }

        /// The block attention residual (ink2_mix, with a query) and the norm of its rows (ink2_mix_norm).
        pub fn mix(k: *const Kernels, s: Dev.Stream, m: Mix) !void {
            const g = k.geometry;
            if (m.rows == 0) return error.Inkling2Rows;
            if (m.queries == 0 or m.queries > 3) return error.Inkling2Queries;
            if (m.blocks + 1 > max_states) return error.Inkling2Blocks;
            if (m.p16 == null and m.p32 == null) return error.Inkling2Partial;
            if (m.blocks > 0 and m.states == null) return error.Inkling2Blocks;
            if (m.query != null and m.h == null) return error.Inkling2Buffer;
            if (m.query == null and m.h != null) return error.Inkling2Buffer;
            const stride: i64 = @as(i64, m.rows) * g.hidden;
            const pf = prefetchRows(g, m);
            const pfw: Ptr = if (pf > 0) m.next_w else null;
            const groups: u32 = if (m.rows <= mix_few_rows) g.mixGroups() else 1;
            if (m.query != null) {
                try Dev.dispatch(k.mix, s, .{ m.rows, groups + if (pf > 0) prefetch_groups else 0, 1 }, .{
                    m.states,                     stride,                          m.p16,                               m.p32,                        m.query,                    m.h,
                    @as(i32, @intCast(m.blocks)), @as(i32, @intCast(m.queries)),   @as(i32, @intCast(m.rows)),          @as(i32, @intCast(g.hidden)), @as(i32, @intCast(groups)), pfw,
                    @as(i32, @intCast(pf)),       @as(i32, @intCast(m.next_rows)), @as(i32, @intCast(prefetch_groups)), m.norm_w,                     m.norm_stride,
                });
            }
            try Dev.dispatch(k.mix_norm, s, .{ m.rows, if (m.query == null and pf > 0) 1 + prefetch_groups else 1, 1 }, .{
                m.p16,                               m.p32,   stride, m.h,                           m.norm_w,
                m.norm_stride,                       m.out,   m.rinv, @as(i32, @intCast(m.queries)), @as(i32, @intCast(m.rows)),
                @as(i32, @intCast(g.hidden)),        mix_eps, pfw,    @as(i32, @intCast(pf)),        @as(i32, @intCast(m.next_rows)),
                @as(i32, @intCast(prefetch_groups)),
            });
        }

        /// Weight rows the siblings of a mix prefetch: as many as L2 holds, whole 32-row blocks; 0 with no next weight.
        fn prefetchRows(g: Geometry, m: Mix) u32 {
            if (m.next_w == null) return 0;
            return @min(m.next_rows, prefetch_bytes / (g.hidden * 2)) / 32 * 32;
        }

        fn convCheck(g: Geometry, width: u32, max_rows: u32, n_segs: u32, log: bool) !void {
            if (width == 0 or width > g.hidden or max_rows == 0 or n_segs == 0) return error.Inkling2Conv;
            if (log and max_rows > log_window) return error.Inkling2ConvLog;
        }

        /// The short conv of one kind over a call's streams (4 taps, 3-input state, static or dynamic taps).
        pub fn conv(k: *const Kernels, s: Dev.Stream, c: Conv) !void {
            const g = k.geometry;
            try convCheck(g, c.width, c.max_rows, c.n_segs, c.log != null);
            if (c.mode != .mlp and c.x == null) return error.Inkling2Conv;
            if (c.mode == .attention and c.resid == null) return error.Inkling2Conv;
            if (c.mode == .kv and c.out == null) return error.Inkling2Conv;
            if (c.mode == .mlp and (c.eo == null or c.ew == null or c.resid == null or c.out == null)) return error.Inkling2Conv;
            const zero: i64 = 0;
            try Dev.dispatch(k.conv, s, .{ (c.width + 127) / 128, c.n_segs, (c.max_rows + conv_rows - 1) / conv_rows }, .{
                c.x,                            c.w,                         c.dyn,                         c.state,                                               c.state,     c.base, c.resid, c.out, c.segs, c.eo, c.ew,
                @as(i32, @intCast(g.kv_heads)), @as(i32, @intCast(c.width)), @as(i32, @backingInt(c.mode)), @as(i32, if (c.mode == .mlp) @intCast(g.topk) else 0), @as(i32, 1), zero,   zero,    zero,  zero,   zero, c.log,
                zero,
            });
        }

        /// Distance of `b` from `a` in bf16 elements, as the paired launch addresses the second buffer (0 to 2^32 - 1).
        fn elements(a: Ptr, b: Ptr) error{Inkling2Pair}!i64 {
            if (a == null or b == null) return 0;
            const d = @as(i64, @intCast(@intFromPtr(b))) - @as(i64, @intCast(@intFromPtr(a)));
            if (@rem(d, 2) != 0) return error.Inkling2Pair;
            // launch.dispatch sets every integer argument as 32 bits: the value buffers lie after the key ones, near
            if (d < 0 or @divExact(d, 2) > std.math.maxInt(u32)) return error.Inkling2Pair;
            return @divExact(d, 2);
        }

        /// The key and value convs in one launch; the value buffers are addressed from the key ones by their distance.
        pub fn convKV(k: *const Kernels, s: Dev.Stream, c: ConvPair) !void {
            const g = k.geometry;
            const log = c.log[0] != null;
            if ((c.log[1] != null) != log) return error.Inkling2Conv;
            try convCheck(g, g.kvWidth(), c.max_rows, c.n_segs, log);
            if ((c.dyn[1] != null) != (c.dyn[0] != null)) return error.Inkling2Conv;
            try Dev.dispatch(k.conv, s, .{ (g.kvWidth() + 127) / 128, c.n_segs * 2, (c.max_rows + conv_rows - 1) / conv_rows }, .{
                c.x[0],                           c.w[0],                          c.dyn[0],    c.state[0],  c.state[0],  @as(Ptr, null),               @as(Ptr, null),               c.out[0],                         c.segs,                               @as(Ptr, null),                   @as(Ptr, null),
                @as(i32, @intCast(g.kv_heads)),   @as(i32, @intCast(g.kvWidth())), @as(i32, 0), @as(i32, 0), @as(i32, 2), try elements(c.x[0], c.x[1]), try elements(c.w[0], c.w[1]), try elements(c.dyn[0], c.dyn[1]), try elements(c.state[0], c.state[1]), try elements(c.out[0], c.out[1]), c.log[0],
                try elements(c.log[0], c.log[1]),
            });
        }

        /// A kept prefix of `keep` window rows: every conv state of `slot` is the log's rows keep.. keep + 2.
        pub fn convKeep(k: *const Kernels, s: Dev.Stream, log: Ptr, states: [4]Ptr, slot: u32, slots: u32, visits: u32, keep: u32) !void {
            if (keep > log_window or slot >= slots or visits == 0) return error.Inkling2ConvLog;
            try Dev.dispatch(k.conv_keep, s, .{ (k.geometry.hidden + 127) / 128, visits * 4, 1 }, .{ log, states[0], states[1], states[2], states[3], slot, slots, keep });
        }

        /// The router's sigmoid scores of each row against the experts' weight: fp32 [rows][experts].
        pub fn router(k: *const Kernels, s: Dev.Stream, rows: u32, x: Ptr, w: Ptr, scores: Ptr) !void {
            const g = k.geometry;
            if (rows == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.dense, s, .{ g.experts, (rows + 7) / 8, 1 }, .{
                x, w, scores, @as(i32, @intCast(g.experts)), @as(i32, @intCast(g.hidden)), @as(i32, @intCast(rows)), @as(i32, 0), @as(i32, 1), @as(i32, @intCast((g.hidden + 767) / 768)),
            });
        }

        /// The top-k experts of each row (score + bias), in ascending id: ids [rows][topk], weights [rows][topk].
        pub fn topk(k: *const Kernels, s: Dev.Stream, rows: u32, scores: Ptr, bias: Ptr, pick: Ptr, wts: Ptr, scale: f32) !void {
            const g = k.geometry;
            if (rows == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.topk, s, .{ rows, 1, 1 }, .{ scores, bias, pick, wts, @as(i32, @intCast(g.experts)), @as(i32, @intCast(g.topk)), scale });
        }

        /// One weight over `w.n_tiles` tiles of 16 output rows: up to `proj_rows` input rows, `cols` a multiple of 256.
        pub fn project(k: *const Kernels, s: Dev.Stream, w: Weight, x: [3]Ptr, out: Ptr, cols: u32, rows: u32) !void {
            if (rows == 0) return error.Inkling2Rows;
            if (rows > proj_rows) return error.Inkling2ProjRows;
            if (cols % 256 != 0 or w.n_tiles == 0) return error.Inkling2ProjShape;
            try Dev.dispatch(k.proj, s, .{ w.n_tiles, 1, 1 }, .{ w.w, w.tiles, x[0], x[1], x[2], out, @as(u32, 0), w.n_tiles, cols, rows });
        }

        /// Logits of the head's rows by groups of `proj_rows` (a row is independent of its group), soft cap and best.
        pub fn head(k: *const Kernels, s: Dev.Stream, h: Head, cap: f32) !void {
            const g = k.geometry;
            if (h.rows == 0 or h.rows > logit_rows) return error.Inkling2Rows;
            if (h.w.n_tiles != g.vocab / 16) return error.Inkling2ProjShape;
            var r0: u32 = 0;
            while (r0 < h.rows) : (r0 += proj_rows) {
                const n = @min(h.rows - r0, proj_rows);
                const xr = at(h.x, @as(usize, r0) * g.hidden * 2);
                try Dev.dispatch(k.proj, s, .{ h.w.n_tiles, 1, 1 }, .{ h.w.w, h.w.tiles, xr, xr, xr, at(h.logits, @as(usize, r0) * g.vocab * 2), @as(u32, 0), h.w.n_tiles, g.hidden, n });
            }
            const chunks = g.headChunks();
            try Dev.dispatch(k.softcap, s, .{ chunks, h.rows, 1 }, .{
                h.logits, @as(i64, g.vocab), h.capped, @as(i64, g.unpadded_vocab), @as(i32, @intCast(g.unpadded_vocab)), cap, h.best, h.best_id, @as(i32, @intCast(chunks)),
            });
            try Dev.dispatch(k.top1, s, .{ h.rows, 1, 1 }, .{ h.best, h.best_id, @as(i32, @intCast(chunks)), h.top_v, h.top_id });
        }
    };
}

test {
    _ = @import("xpu_glue_test.zig");
    _ = @import("xpu_proj_test.zig");
    _ = @import("xpu_proj_prompt.zig");
}
