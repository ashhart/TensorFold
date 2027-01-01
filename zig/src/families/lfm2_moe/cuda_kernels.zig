//! LFM2.5-24B-A2B's launches on CUDA: the shared operators, liquid_conv.cuh's 3-tap conv and commit, the router.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const lk = @import("liquid_cuda").kernels;

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

/// prefill_attention.cu's pattn_kernel<64, 8, 4, 8> over paged caches: eight 32-key slots of 64 dims, 32 rows a block.
const pattn_sym = "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
const pattn_smem: u32 = 8 * 32 * 8 * 16;
const shape: lk.Shape = .{ .hidden = c.hidden, .query_heads = c.query_heads, .kv_heads = c.kv_heads, .head_dim = c.head_dim, .pattn_smem = pattn_smem };
/// Positions a KV page holds (nemotron_attention.cu's PAGE and prefill_attention_rows.cuh's 512).
pub const page = lk.page;
/// Streams one shared-window attention launch takes (nemotron_attention.cu's MAXSEG).
pub const max_segs = lk.max_segs;
/// nemotron_attention.cu's AttnSegs: each stream's caches, position, page table and first row.
pub const AttnSegs = lk.AttnSegs;

const images = .{ "qmm_group", "qmm_prefill", "lane_gemv", "affine4_pack", "sample", "tree_round", "affine8", "affine_prefill", "experts", "experts_prefill", "experts_pack", "moe", "prefill_attention", "nemotron_attention", "lfm2", "lfm2_moe" };

fn int(x: usize) c_int {
    return @intCast(x);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    affine: cuda.qlinear.Affine4Kernels,
    wide: cuda.qlinear.AffineNKernels,
    draws: cuda.sample.Draws,
    round: cuda.tree_round.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    qk: cuda.qk_rows.QkRows,
    act: cuda.act_rows.ActRows,
    experts: cuda.experts.Affine4Experts,
    plan: cuda.grouped.Router,
    moe: cuda.moe.Fns,
    pattn: Function,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    silu_mul: Function,
    conv: Function,
    commit: Function,
    route: Function,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        return loadImpl(ctx, false);
    }

    /// Loads the extra raw head functions used only when the tied embedding table is host-mapped.
    pub fn loadWithRawHead(ctx: *const cuda.Context) !Kernels {
        return loadImpl(ctx, true);
    }

    fn loadImpl(ctx: *const cuda.Context, with_raw_head: bool) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        inline for (images, 0..) |name, i| {
            k.mods[i] = try cuda.Module.load(d, @field(cuda.kernels, name));
            loaded += 1;
        }
        const m = &k.mods;
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        const gb10 = try ctx.capability() == 121;
        k.affine = try cuda.qlinear.Affine4Kernels.resolve(d, m[0], m[1], m[2], m[3], sms, gb10);
        errdefer k.affine.deinit();
        k.wide = if (with_raw_head)
            try cuda.qlinear.AffineNKernels.resolveWithRawHead(d, m[6], m[7], m[3], sms, gb10)
        else
            try cuda.qlinear.AffineNKernels.resolve(d, m[6], m[7], m[3], sms, gb10);
        errdefer k.wide.deinit();
        k.draws = try cuda.sample.Draws.resolve(m[4]);
        k.round = try cuda.tree_round.Kernels.resolve(m[5]);
        k.experts = try cuda.experts.Affine4Experts.resolve(m[8], m[9], m[10], sms);
        k.plan = try cuda.grouped.Router.resolve(m[8]);
        k.moe = try cuda.moe.Fns.resolve(m[11]);
        k.pattn = try m[12].function(pattn_sym);
        try k.pattn.allowDynamicShared(pattn_smem);
        k.kv_write = try m[13].function("tf_nemo_kv_write_segs");
        k.chunk = try m[13].function("tf_paged_attn_chunk_segs_64");
        k.merge = try m[13].function("tf_paged_attn_merge_segs_64");
        k.silu_mul = try m[14].function("tf_lfm2_silu_mul");
        k.conv = try m[15].function("tf_liquid_conv_3");
        k.commit = try m[15].function("tf_liquid_commit_3");
        k.route = try m[15].function("tf_lfm2m_route");
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer k.embed.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.act.unload();
        k.qk.unload();
        k.norms.unload();
        k.embed.unload();
        k.wide.deinit();
        k.affine.deinit();
        for (&k.mods) |*m| m.unload();
    }

    /// Short conv over bcx [rows, 3 hidden]: each row's slot and offset; a slot's [2, hidden] state every `ss`.
    pub fn convRows(k: *const Kernels, s: Stream, bcx: u64, w: u64, state: u64, ss: usize, slot: u64, off: u64, y: u64, snap: ?u64, snap0: usize, rows: usize) !void {
        return lk.convRows(shape, k.conv, s, bcx, w, state, ss, slot, off, y, snap, snap0, rows);
    }

    /// Each stream k's conv states (every conv layer) set to its snapshot row rows[k] (int32; < 0: kept).
    pub fn commitRows(k: *const Kernels, s: Stream, state: u64, snap: u64, slots: u64, rows: u64, streams: usize, layers: usize, state_stride: usize, snap_stride: usize, ss: usize) !void {
        return lk.commitRows(shape, k.commit, s, state, snap, slots, rows, streams, layers, state_stride, snap_stride, ss);
    }

    /// Router picks and weights ([rows, 4] int32, fp32) of x [rows, hidden] against fp32 rows [experts, hidden].
    pub fn routeRows(k: *const Kernels, s: Stream, x: u64, w: u64, bias: u64, picks: u64, wts: u64, logits: ?u64, rows: usize, scale: f32) !void {
        var a: Args = .{};
        for ([_]u64{ x, w, bias, picks, wts, logits orelse 0 }) |v| a.add(v);
        a.add(int(rows));
        a.add(int(c.hidden));
        a.add(scale);
        try lk.go(k.route, s, .{ (rows + 7) / 8, 1, 1 }, 256, 0, &a);
    }

    /// out [rows, f] = bf16(bf16(silu(gate)) * up) from rows gate | up [rows, 2 f] (lfm2.cu).
    pub fn siluMul(k: *const Kernels, s: Stream, g: u64, out: u64, rows: usize, f: usize) !void {
        return lk.siluMul(k.silu_mul, s, g, out, rows, f);
    }

    /// Rows k, v (kv [rows, 2 kv width]) into each stream's pages at its position on.
    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize) !void {
        return lk.kvWrite(shape, k.kv_write, s, sg, kv, rows);
    }

    /// Decode rows: q [rows, heads, 64] over each stream's pages in 512-key chunks, merged in order into out and xs.
    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, nch: usize, z: usize) !void {
        return lk.attend(shape, k.chunk, k.merge, s, sg, q, po, pm, pl, out, xs, rows, nch, z);
    }

    /// A prompt chunk's rows at positions p0.. against its stream's pages (filled through them): out [rows, heads, 64].
    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, pt: u64, ps: usize) !void {
        return lk.prompt(shape, k.pattn, s, q, kc, vc, out, p0, rows, pt, ps);
    }
};

test "the attention launches' geometry: 4 query heads a KV head, a pattn block's 4 heads" {
    try std.testing.expectEqual(@as(usize, 4), c.query_heads / c.kv_heads);
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs)); // nemotron_attention.cu's struct, padded to 8
}
