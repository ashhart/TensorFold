//! Qwen3-VL CUDA kernels: shared dense attention, norms, embeddings, qmmf, plus qwen3_vl QK-mRoPE and DeepStack add.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;

pub const max_segs: usize = 8;
pub const page_rows: usize = 512;

/// paged_attn.cuh AttnSegs (304 bytes).
pub const AttnSegs = extern struct {
    kc: [max_segs]u64,
    vc: [max_segs]u64,
    meta: [max_segs]u64,
    pt: [max_segs]u64,
    ps: i64,
    row0: [max_segs]c_int,
    n: c_int,
};

const images = .{ "sample", "tree_round", "prefill_attention", "nemotron_attention", "lfm2", "qwen_vision", "qwen3_vl" };

fn int(x: usize) c_int {
    return @intCast(x);
}

fn pattnSymbol(comptime d: usize, comptime hpc: usize) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN20tf_prefill_attention12pattn_kernelILi{d}ELi8ELi{d}ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix", .{ d, hpc });
}

/// Shared memory for prefill_attention<128>: 8 slots * 32 keys * 16 chunks * 16 bytes = 65536 bytes.
pub fn pattnShared(d: usize) u32 {
    const chunks = (2 * ((d + 15) / 16) + 7) / 8 * 8;
    return @intCast(8 * 32 * chunks * 16);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    c: cfg.Config,
    lane: cuda.qmmf.Lane,
    norms: cuda.norms.Norms,
    embed: cuda.embed_rows.EmbedRows,
    draws: cuda.sample.Draws,
    round: cuda.tree_round.Kernels,
    pattn: Function,
    pattn_hpc: usize,
    pattn_rows: usize,
    pattn_grid_y: usize,
    pattn_shared: u32,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    silu_mul: Function,
    splice: Function,
    qk_mrope: Function,
    deepstack_add: Function,

    pub fn load(ctx: *const cuda.Context, c: cfg.Config) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const group = c.group();
        const hpc: usize = if (group % 8 == 0) 8 else if (group % 2 == 0) 2 else return error.UnsupportedQwen3VLGroup;
        var k: Kernels = undefined;
        k.c = c;
        k.pattn_hpc = hpc;
        k.pattn_rows = 16 * (8 / hpc);
        k.pattn_grid_y = c.kv_heads * (group / hpc);
        k.pattn_shared = pattnShared(c.head_dim);
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        inline for (images, 0..) |name, i| {
            k.mods[i] = try cuda.Module.load(d, @field(cuda.kernels, name));
            loaded += 1;
        }
        const m = &k.mods;
        k.draws = try cuda.sample.Draws.resolve(m[0]);
        k.round = try cuda.tree_round.Kernels.resolve(m[1]);
        k.pattn = try m[2].function(if (hpc == 8) pattnSymbol(128, 8) else pattnSymbol(128, 2));
        try k.pattn.allowDynamicShared(k.pattn_shared);
        k.kv_write = try m[3].function("tf_nemo_kv_write_segs");
        k.chunk = try m[3].function("tf_nemo_attn_chunk_segs");
        k.merge = try m[3].function("tf_nemo_attn_merge_segs");
        k.silu_mul = try m[4].function("tf_lfm2_silu_mul");
        k.splice = try m[5].function("tf_qv_splice");
        k.qk_mrope = try m[6].function("tf_q3vl_qk_mrope");
        k.deepstack_add = try m[6].function("tf_q3vl_deepstack_add");
        k.lane = try cuda.qmmf.Lane.load(d, (try ctx.capability()) / 10);
        errdefer k.lane.unload();
        if (try @import("sys").environment.read(bool, "TF_DENSE_PROMPT_BF16", true)) try k.lane.loadPrompt(d);
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.embed.unload();
        k.norms.unload();
        k.lane.unload();
        for (&k.mods) |*m| m.unload();
    }

    fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
        const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
        try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem }, s, a);
    }

    pub fn siluMul(k: *const Kernels, s: Stream, gu: u64, out: u64, rows: usize, f: usize) !void {
        var a: Args = .{};
        a.add(gu);
        a.add(out);
        a.add(int(f));
        try go(k.silu_mul, s, .{ rows, (f + 255) / 256, 1 }, 256, 0, &a);
    }

    /// QK-norm (unshifted) + interleaved 3D mRoPE [24, 20, 20] + split Q and KV.
    pub fn qkMrope(
        k: *const Kernels,
        s: Stream,
        qkv: u64,
        q_norm: u64,
        k_norm: u64,
        inv: u64,
        pos1: u64,
        pos3: u64,
        pos_stride: usize,
        pos_off: usize,
        q: u64,
        kv: u64,
        rows: usize,
    ) !void {
        return k.qkMropePaged(s, qkv, q_norm, k_norm, inv, pos1, pos3, pos_stride, pos_off, q, kv, 0, 0, 0, 0, 0, rows);
    }

    pub fn qkMropePaged(
        k: *const Kernels,
        s: Stream,
        qkv: u64,
        q_norm: u64,
        k_norm: u64,
        inv: u64,
        pos1: u64,
        pos3: u64,
        pos_stride: usize,
        pos_off: usize,
        q: u64,
        kv: u64,
        kc: u64,
        vc: u64,
        pt: u64,
        ps: usize,
        meta: u64,
        rows: usize,
    ) !void {
        if (rows == 0) return;
        var a: Args = .{};
        for ([_]u64{ qkv, q_norm, k_norm, inv, pos1, pos3 }) |v| a.add(v);
        a.add(int(pos_stride));
        a.add(int(pos_off));
        for ([_]u64{ q, kv, kc, vc, pt }) |v| a.add(v);
        a.add(@as(i64, @intCast(ps)));
        a.add(meta);
        a.add(int(k.c.heads));
        a.add(int(k.c.kv_heads));
        a.add(k.c.eps);
        try go(k.qk_mrope, s, .{ rows, k.c.heads + 2 * k.c.kv_heads, 1 }, 64, 0, &a);
    }

    /// Post-layer residual completion + optional DeepStack visual feature injection.
    pub fn deepstackAdd(k: *const Kernels, s: Stream, h: u64, r: u64, deep: u64, src: u64, at: usize, n: usize, rows: usize) !void {
        if (rows == 0) return;
        const d = k.c.hidden;
        var a: Args = .{};
        for ([_]u64{ h, r, deep, src }) |v| a.add(v);
        a.add(int(at));
        a.add(int(n));
        a.add(int(d));
        try go(k.deepstack_add, s, .{ rows, (d + 255) / 256, 1 }, 256, 0, &a);
    }

    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize) !void {
        const kvw = k.c.kvWidth();
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * kvw));
        a.add(@as(c_int, 0));
        a.add(int(kvw));
        try go(k.kv_write, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    fn scale(k: *const Kernels) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(k.c.head_dim)));
    }

    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, nch: usize, z: usize) !void {
        const c = k.c;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ c.qWidth(), c.heads, c.kv_heads, c.group(), page_rows, nch }) |v| a.add(int(v));
        a.add(k.scale());
        try go(k.chunk, s, .{ rows, c.kv_heads, z }, 256, 0, &a);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ c.heads, c.kv_heads, c.group(), page_rows, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, c.kv_heads, 1 }, 256, 0, &b);
    }

    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, pt: u64, ps: usize) !void {
        const c = k.c;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, c.heads, c.kv_heads, c.group() }) |v| a.add(int(v));
        a.add(k.scale());
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        const blocks = (rows + k.pattn_rows - 1) / k.pattn_rows;
        try go(k.pattn, s, .{ blocks, k.pattn_grid_y, 1 }, 256, k.pattn_shared, &a);
    }
};

test "AttnSegs matches paged_attn.cuh ABI (304 bytes)" {
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs));
    try std.testing.expectEqual(@as(usize, 256), @offsetOf(AttnSegs, "ps"));
    try std.testing.expectEqual(@as(usize, 296), @offsetOf(AttnSegs, "n"));
}
