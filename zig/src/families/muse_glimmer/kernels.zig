//! Muse Glimmer 1.5 CUDA launches: shared operators (linears, norms, QK rows, attention, gates, softcap) + NVFP4 embed.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

/// prefill_attention.cu pattn_kernel<128, 8, 8, 8> over paged caches: 8 query heads per block (G=16), 16 rows/block.
pub const pattn_sym = "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi8ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
pub const pattn_smem: u32 = 8 * 32 * 16 * 16; // 65536
pub const pattn_rows: usize = 16;
/// Positions a full-attention KV page holds (nemotron_attention.cu PAGE and prefill_attention_rows.cuh 512).
pub const page: usize = 512;
/// Streams one shared-window attention launch takes (nemotron_attention.cu MAXSEG).
pub const max_segs: usize = 8;
/// Attention softmax scale: head_dim^-0.5.
pub const scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim));

/// nemotron_attention.cu AttnSegs: each stream caches, position, page table and first row.
pub const AttnSegs = extern struct {
    kc: [max_segs]u64,
    vc: [max_segs]u64,
    meta: [max_segs]u64,
    pt: [max_segs]u64,
    ps: i64,
    row0: [max_segs]c_int,
    n: c_int,
};

const images = .{ "sample", "tree_round", "prefill_attention", "nemotron_attention", "muse_glimmer" };

fn int(x: usize) c_int {
    return @intCast(x);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    lane: cuda.qmmf.Lane,
    prompt16: cuda.nvfp4.Prompt,
    pack: cuda.modelopt.Packer,
    draws: cuda.sample.Draws,
    round: cuda.tree_round.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    qk: cuda.qk_rows.QkRows,
    act: cuda.act_rows.ActRows,
    win: cuda.window_attention.WindowAttention,
    rank_sum: cuda.rank_scatter.RankScatter,
    pattn: Function,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    embed_nvfp4: Function,

    pub fn load(ctx: *const cuda.Context) !Kernels {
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
        k.draws = try cuda.sample.Draws.resolve(m[0]);
        k.round = try cuda.tree_round.Kernels.resolve(m[1]);
        k.pattn = try m[2].function(pattn_sym);
        try k.pattn.allowDynamicShared(pattn_smem);
        k.kv_write = try m[3].function("tf_nemo_kv_write_segs");
        k.chunk = try m[3].function("tf_nemo_attn_chunk_segs");
        k.merge = try m[3].function("tf_nemo_attn_merge_segs");
        k.embed_nvfp4 = try m[4].function("tf_mg_embed_nvfp4");
        k.lane = try cuda.qmmf.Lane.load(d, (try ctx.capability()) / 10);
        errdefer k.lane.unload();
        k.prompt16 = try cuda.nvfp4.Prompt.load(d);
        errdefer k.prompt16.unload();
        k.pack = try cuda.modelopt.Packer.load(d);
        errdefer k.pack.unload();
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer k.embed.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.win = try cuda.window_attention.WindowAttention.load(d);
        errdefer k.win.unload();
        k.rank_sum = try cuda.rank_scatter.RankScatter.load(d);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.rank_sum.unload();
        k.win.unload();
        k.act.unload();
        k.qk.unload();
        k.norms.unload();
        k.embed.unload();
        k.pack.unload();
        k.prompt16.unload();
        k.lane.unload();
        for (&k.mods) |*m| m.unload();
    }

    pub fn linear(k: *const Kernels) cuda.qlinear.Linear {
        return .{ .lane = &k.lane, .nvfp4_prompt = &k.prompt16 };
    }

    fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
        const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
        try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem }, s, a);
    }

    /// W4A16 NVFP4 embedding lookup: ids[rows] -> out[rows, d] bf16, d % 16 == 0.
    pub fn embedNvfp4(k: *const Kernels, s: Stream, ids: u64, codes: u64, scales: u64, scale2: f32, out: u64, rows: usize, d: usize) !void {
        if (d % 16 != 0) return error.RowShape;
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ ids, codes, scales }) |v| a.add(v);
        a.add(scale2);
        a.add(out);
        a.add(int(d));
        const ng = d / 16;
        try go(k.embed_nvfp4, s, .{ rows, (ng + 255) / 256, 1 }, 256, 0, &a);
    }

    /// Write rows of interleaved [k, v] (width 2 * kv_width) into paged KV caches.
    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize, kv_w: usize) !void {
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * kv_w));
        a.add(@as(c_int, 0));
        a.add(int(kv_w));
        try go(k.kv_write, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// Decode attention over paged KV caches (G=8 or 16, head_dim=128).
    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, h: usize, hk: usize, nch: usize, z: usize) !void {
        const g = h / hk;
        const q_w = h * c.head_dim;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ q_w, h, hk, g, page, nch }) |v| a.add(int(v));
        a.add(scale);
        try go(k.chunk, s, .{ rows, hk, z }, 256, 0, &a);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ h, hk, g, page, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, hk, 1 }, 256, 0, &b);
    }

    /// Prompt attention over paged KV caches (pattn_kernel<128, 8, 8, 8>, G=8 or 16).
    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, h: usize, hk: usize, pt: u64, ps: usize) !void {
        const g = h / hk;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, h, hk, g }) |v| a.add(int(v));
        a.add(scale);
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        try go(k.pattn, s, .{ (rows + pattn_rows - 1) / pattn_rows, hk * (g / 8), 1 }, 256, pattn_smem, &a);
    }
};

test "attention geometry matches pattn<128,8,8,8> and AttnSegs layout" {
    try std.testing.expectEqual(@as(usize, 16), c.query_heads / c.kv_heads);
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs));
    try std.testing.expectEqual(@as(u32, 65536), pattn_smem);
    try std.testing.expectEqual(@as(usize, 0), c.hidden % 64);
    try std.testing.expectEqual(@as(usize, 0), c.intermediate % 64);
}
