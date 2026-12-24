//! nemotron_decision.cu's launches: torch's bf16 glue, and bidirectional attention over packed segments.
const std = @import("std");
const cuda = @import("cuda");

const threads = 256;
const max_width = 16 * threads;

/// tf_nd16_attn: 8 warps (4 query heads x two 16-row tiles) over 1 key head (32 Q / 8 KV heads of 128).
const Seg = struct {
    const sym = "tf_nd16_attn";
    pub const rows_per_block = 32;
    const smem: u32 = 2 * 2 * 64 * 128 * 2; // two stages of 64 keys, K and V, 128 bf16 each
};

pub const rows_per_tile = Seg.rows_per_block;

pub const Kernels = struct {
    mod: cuda.Module,
    add_rms_fn: cuda.Function,
    rope_fn: cuda.Function,
    table_fn: cuda.Function,
    silu_mul_fn: cuda.Function,
    readout_fn: cuda.Function,
    fp8_fn: cuda.Function,
    fp4_fn: cuda.Function,
    silu_q_fn: cuda.Function,
    rms_q_fn: cuda.Function,
    seg_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.nemotron_decision);
        errdefer mod.unload();
        const seg = try mod.function(Seg.sym);
        try seg.allowDynamicShared(Seg.smem);
        return .{
            .mod = mod,
            .add_rms_fn = try mod.function("tf_nd_add_rms"),
            .rope_fn = try mod.function("tf_nd_rope"),
            .table_fn = try mod.function("tf_nd_rope_table"),
            .silu_mul_fn = try mod.function("tf_nd_silu_mul"),
            .readout_fn = try mod.function("tf_nd_readout"),
            .fp8_fn = try mod.function("tf_nd_quant_fp8"),
            .fp4_fn = try mod.function("tf_nd_quant_nvfp4"),
            .silu_q_fn = try mod.function("tf_nd_silu_quant"),
            .rms_q_fn = try mod.function("tf_nd_add_rms_quant"),
            .seg_fn = seg,
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }

    /// h += y in place (y null: h as is), x = rms(h) w; `rows` (null: every row) lists the rows, x packed by it.
    pub fn addRms(k: *const Kernels, s: cuda.Stream, h: u64, y: ?u64, w: u64, x: u64, rows: ?u64, n: usize, width: usize, eps: f32) !void {
        if (width > max_width) return error.RowShape;
        if (n == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ h, y orelse 0, w, x, rows orelse 0 }) |v| a.add(v);
        a.add(int(width));
        a.add(eps);
        try go(k.add_rms_fn, s, n, 1, threads, 0, &a);
    }

    /// qkv [rows, (H + 2KV) 128] -> q [rows, H, 128] rotated and scaled, k [rows, KV, 128] rotated, v copied.
    pub fn rope(k: *const Kernels, s: cuda.Stream, qkv: u64, pos: u64, cos: u64, sin: u64, qscale: u64, q: u64, kk: u64, v: u64, rows: usize, heads: usize, kv_heads: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ qkv, pos, cos, sin, qscale, q, kk, v }) |p| a.add(p);
        a.add(int(heads));
        a.add(int(kv_heads));
        try go(k.rope_fn, s, rows, 1, threads, 0, &a);
    }

    /// cos, sin [positions, 2*half] and query scale [positions] (bf16) from inv [half] (fp32), matching torch.
    pub fn ropeTable(k: *const Kernels, s: cuda.Stream, inv: u64, cos: u64, sin: u64, qscale: u64, positions: usize, half: usize, att: f32, beta: f32, original: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ inv, cos, sin, qscale }) |p| a.add(p);
        a.add(int(positions));
        a.add(int(half));
        a.add(att);
        a.add(beta);
        a.add(original);
        try go(k.table_fn, s, (positions * half + threads - 1) / threads, 1, threads, 0, &a);
    }

    /// out [rows, F] = silu(gu[:, :F]) * gu[:, F:].
    pub fn siluMul(k: *const Kernels, s: cuda.Stream, gu: u64, out: u64, rows: usize, ffn: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(gu);
        a.add(out);
        a.add(int(ffn));
        try go(k.silu_mul_fn, s, rows, (ffn + threads - 1) / threads, threads, 0, &a);
    }

    /// out[j] (fp32 of a bf16) = dot(x[row[j]], head[cand[j]]).
    pub fn readout(k: *const Kernels, s: cuda.Stream, x: u64, head: u64, cand: u64, row: u64, out: u64, count: usize, width: usize) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ x, head, cand, row, out }) |v| a.add(v);
        a.add(int(width));
        try go(k.readout_fn, s, count, 1, threads, 0, &a);
    }

    /// q [n] e4m3 = satfinite(x * (1 / scale)), a static per-tensor input scale.
    pub fn quantFp8(k: *const Kernels, s: cuda.Stream, x: u64, q: u64, scale: f32, n: usize) !void {
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(q);
        a.add(1.0 / scale);
        a.add(@as(i64, @intCast(n)));
        try go(k.fp8_fn, s, (n + threads - 1) / threads, 1, threads, 0, &a);
    }

    /// x [rows, width] -> NVFP4 pairs q [rows, width / 2] and block scales sf (128x4 tiles) at global 1 / scale.
    pub fn quantNvfp4(k: *const Kernels, s: cuda.Stream, x: u64, q: u64, sf: u64, scale: f32, rows: usize, width: usize) !void {
        if (rows == 0) return;
        if (width % 16 != 0 or x % 16 != 0 or q % 8 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        for ([_]u64{ x, q, sf }) |p| a.add(p);
        a.add(1.0 / scale);
        a.add(int(rows));
        a.add(int(width));
        a.add(int(std.mem.alignForward(usize, width / 16, 4)));
        try go(k.fp4_fn, s, (rows * width / 16 + threads - 1) / threads, 1, threads, 0, &a);
    }

    /// Quantized activations: codes, NVFP4 block scales, input_scale (kernels multiply by 1 / scale), and mode.
    pub const Quantized = struct { q: u64, sf: u64, scale: f32, nvfp4: bool };

    /// out = silu(gu[:, :F]) * gu[:, F:] as quantized codes only (the down projection's input).
    pub fn siluQuant(k: *const Kernels, s: cuda.Stream, gu: u64, out: Quantized, rows: usize, ffn: usize) !void {
        if (rows == 0) return;
        const q_align: usize = if (out.nvfp4) 8 else 16;
        if (ffn % 16 != 0 or gu % 16 != 0 or out.q % q_align != 0) return error.RowShape;
        var a: cuda.Args = .{};
        for ([_]u64{ gu, out.q, out.sf }) |p| a.add(p);
        a.add(1.0 / out.scale);
        a.add(int(rows));
        a.add(int(ffn));
        a.add(int(std.mem.alignForward(usize, ffn / 16, 4)));
        a.add(@as(i32, if (out.nvfp4) 2 else 1));
        try go(k.silu_q_fn, s, (rows * ffn / 16 + threads - 1) / threads, 1, threads, 0, &a);
    }

    /// h += y in place (y null: h as is), then rms(h) w as quantized codes only; rows up to 4096 wide.
    pub fn addRmsQuant(k: *const Kernels, s: cuda.Stream, h: u64, y: ?u64, w: u64, out: Quantized, rows: usize, width: usize, eps: f32) !void {
        const q_align: usize = if (out.nvfp4) 8 else 16;
        if (width > max_width or width % 16 != 0 or h % 16 != 0 or (if (y) |p| p % 16 != 0 else false) or w % 16 != 0 or out.q % q_align != 0) return error.RowShape;
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ h, y orelse 0, w, out.q, out.sf }) |p| a.add(p);
        a.add(1.0 / out.scale);
        a.add(int(width));
        a.add(eps);
        a.add(int(std.mem.alignForward(usize, width / 16, 4)));
        a.add(@as(i32, if (out.nvfp4) 2 else 1));
        try go(k.rms_q_fn, s, rows, 1, threads, 0, &a);
    }

    /// Bidirectional GQA over packed segments: seg int4 [segments], tile int2 [tiles] (`tiles` blocks of 32 rows).
    pub fn attention(k: *const Kernels, s: cuda.Stream, q: u64, kk: u64, v: u64, out: u64, seg: u64, tile: u64, tiles: usize, heads: usize, kv_heads: usize, scale: f32) !void {
        if (tiles == 0) return;
        if (heads != 32 or kv_heads != 8) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        for ([_]u64{ q, kk, v, out, seg, tile }) |p| a.add(p);
        a.add(scale);
        try go(k.seg_fn, s, tiles, kv_heads, threads, Seg.smem, &a);
    }
};

fn int(x: usize) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, x: usize, y: usize, block: u32, smem: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(x), .y = @intCast(y), .z = 1 }, .block = .{ .x = block }, .shared = smem }, s, a);
}
