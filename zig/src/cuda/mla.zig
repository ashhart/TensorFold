//! mla.cu: MLA over a 512-wide latent with 64 roped columns (128- and 256-wide v heads, a sink merge), on GLM's chunks.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Args = launch_.Args;

fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

/// The widths the kernels are built for: the latent, the nope and value heads, the roped columns.
pub const latent_width = 512;
pub const head_width = 128;
pub const rope_width = 64;
/// Full GLM-5.3's q_nope heads, which the absorb also takes (GLM's latent path: a q head of 192 + 64 columns).
pub const glm_nope = 192;
/// The wider v heads the expand also takes.
pub const wide_v = 256;
/// chunksK16w's rule: each row takes the widest chunks (512 << s keys) that leave it 2^wide_lg of them.
pub const wide_lg: u5 = 6;
/// Heads a chunk block takes (the r16 form).
pub const heads_tile = 16;
/// Absorb and expand: rows from prompt_rows on go prompt_rb a block (as GLM's latent), fewer rows in one block.
pub const prompt_rows = 64;
pub const prompt_rb = 64;

/// A model's MLA shape against the one the kernels are built for, refused before anything is allocated or launched.
pub fn geometry(kv_lora: usize, nope: usize, v_dim: usize, rope_dim: usize) error{MlaGeometry}!void {
    const nope_ok = nope == head_width or nope == glm_nope;
    const v_ok = v_dim == head_width or v_dim == wide_v;
    if (kv_lora != latent_width or !nope_ok or !v_ok or rope_dim != rope_width) return error.MlaGeometry;
}

/// Online-softmax partials a chunk writes: o [nch][rows][heads][512] fp32, m and l [nch][rows][heads] fp32.
pub const Partials = struct { po: u64, pm: u64, pl: u64 };

/// chunksOn's keys: a page table and step, or (sparse) token lists `w` wide and their counts; and its softmax weights.
pub const On = struct { pt: u64 = 0, ps: usize = 0, tokens: u64 = 0, counts: u64 = 0, w: usize = 0, sparse: bool = false, fp32_weights: bool = false };

/// The 64 roped columns of `heads` heads a row: in at x + r x_row + h x_head, out likewise (bf16 elements).
pub const RopeRows = struct { x: u64, x_row: usize, x_head: usize, out: u64, o_row: usize, o_head: usize };

/// wide_smem<hb, 64>(): GLM's chunk tiles with q and key rows 576 wide (the roped columns after the latent).
pub fn chunksSmem(comptime hb: u32) u32 {
    return (hb * 576 + 2 * 32 * 576 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4;
}

/// mla_occ::smem<16, 2>(): two 16-key stages, the four query quarters' scores, p, and each head's m, l and alpha.
pub fn occSmem() u32 {
    return 2 * 16 * 576 * 2 + 4 * 16 * 16 * 4 + 16 * 16 * 2 + 3 * 16 * 4;
}

/// The rope's inv_freq: theta^(-2i / 64) for i < 32, from float64 rounded to fp32.
pub fn ropeFreqs(theta: f64) [rope_width / 2]f32 {
    var f: [rope_width / 2]f32 = undefined;
    for (&f, 0..) |*x, i| x.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / rope_width));
    return f;
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn i64of(v: usize) i64 {
    return @intCast(v);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

pub const Mla = struct {
    mod: Module,
    chunks_fn: Function,
    chunks_wp_fn: Function,
    chunks_split_fn: Function,
    merge_part_fn: Function,
    absorb_q_fn: Function,
    absorb_q_192_fn: Function,
    expand_v_fn: Function,
    rope_fn: Function,
    gate_fn: Function,
    expand_v_256_fn: Function,
    merge_sink_fn: Function,
    chunks_k16w_fn: Function,
    merge_k16w_fn: Function,
    pdl: bool = false,

    pub fn load(d: *const Driver) !Mla {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.mla);
        errdefer mod.unload();
        const m: Mla = .{
            .mod = mod,
            .chunks_fn = try mod.function("tf_mla_chunks_r16"),
            .chunks_wp_fn = try mod.function("tf_mla_chunks_r16_wp"),
            .chunks_split_fn = try mod.function("tf_mla_chunks_split_r16"),
            .merge_part_fn = try mod.function("tf_mla_merge_part"),
            .absorb_q_fn = try mod.function("tf_mla_absorb_q_128"),
            .absorb_q_192_fn = try mod.function("tf_mla_absorb_q_192"),
            .expand_v_fn = try mod.function("tf_mla_expand_v_128"),
            .rope_fn = try mod.function("tf_mla_rope"),
            .gate_fn = try mod.function("tf_mla_gate"),
            .expand_v_256_fn = try mod.function("tf_mla_expand_v_256"),
            .merge_sink_fn = try mod.function("tf_mla_merge_sink"),
            .chunks_k16w_fn = try mod.function("tf_mla_chunks_k16w"),
            .merge_k16w_fn = try mod.function("tf_mla_merge_k16w"),
            .pdl = dependentLaunches(d),
        };
        try m.chunks_k16w_fn.allowDynamicShared(occSmem());
        try m.chunks_k16w_fn.setAttribute(.preferred_shared_memory_carveout, 100); // room for two blocks an SM
        try m.chunks_fn.allowDynamicShared(chunksSmem(heads_tile));
        try m.chunks_wp_fn.allowDynamicShared(chunksSmem(heads_tile));
        try m.chunks_split_fn.allowDynamicShared(chunksSmem(heads_tile));
        return m;
    }

    pub fn unload(m: *Mla) void {
        m.mod.unload();
    }

    /// The absorb and expand launches: rows in one block in decode windows, prompt_rb a block in prompt chunks.
    fn rowBlocks(f: Function, pdl: bool, s: Stream, in: u64, w: u64, out: u64, rows: usize, heads: usize, cols: usize, extra: anytype) !void {
        const rb = if (rows >= prompt_rows) prompt_rb else rows;
        var a: Args = .{};
        inline for (.{ in, w, out, i64of(rows), i64of(heads), i64of(rb) } ++ extra) |v| a.add(v);
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(heads), .y = @intCast(cols), .z = cdiv(rows, rb) }, .block = .{ .x = 128 }, .pdl = pdl }, s, &a);
    }

    /// The absorb: q_nope the first d (128, or GLM's 192) of each head's `q_stride` columns, out `out_stride` apart.
    pub fn absorbQ(m: *const Mla, s: Stream, q: u64, q_stride: usize, wk: u64, out: u64, out_stride: usize, rows: usize, heads: usize, d: usize, lw: usize) !void {
        const f = switch (d) {
            head_width => m.absorb_q_fn,
            glm_nope => m.absorb_q_192_fn,
            else => return error.LatentShape,
        };
        if (lw != latent_width or q_stride < d or out_stride < lw) return error.LatentShape;
        if (rows == 0) return;
        try rowBlocks(f, m.pdl, s, q, wk, out, rows, heads, lw / 32, .{ i64of(q_stride), i64of(out_stride) });
    }

    /// out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] . wv [heads][dv][lw], 128- or 256-wide v heads.
    pub fn expandV(m: *const Mla, s: Stream, ol: u64, wv: u64, out: u64, rows: usize, heads: usize, dv: usize, lw: usize) !void {
        const f = switch (dv) {
            head_width => m.expand_v_fn,
            wide_v => m.expand_v_256_fn,
            else => return error.LatentShape,
        };
        if (lw != latent_width) return error.LatentShape;
        if (rows == 0) return;
        try rowBlocks(f, m.pdl, s, ol, wv, out, rows, heads, dv / 16, .{});
    }

    /// The GPT-J rope at device i32 pos + r, fp32 inv_freq [32], cos and sin times `scale` (YaRN's; 1: plain).
    pub fn rope(m: *const Mla, s: Stream, v: RopeRows, rows: usize, heads: usize, pos: u64, inv_freq: u64, scale: f32) !void {
        if (rows == 0 or heads == 0) return;
        var a: Args = .{};
        inline for (.{ v.x, i64of(v.x_row), i64of(v.x_head), v.out, i64of(v.o_row), i64of(v.o_head), pos, inv_freq, scale }) |x| a.add(x);
        try launch_.launch(m.rope_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = rope_width / 2 }, .pdl = m.pdl }, s, &a);
    }

    /// The chunk tiles with roped keys: qa and cache rows lw + 64 wide, 16-head blocks, nch chunks' partials into `p`.
    pub fn chunks(m: *const Mla, s: Stream, qa: u64, cache: u64, pos: u64, p: Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        try m.chunksOn(s, qa, cache, pos, .{}, p, rows, heads, nch, scale);
    }

    /// GLM's chunk tiles: keys on 512-row pages (pt 0: in order) or each row's `counts` of `tokens`; Ling's: neither.
    pub fn chunksOn(m: *const Mla, s: Stream, qa: u64, cache: u64, pos: u64, on: On, p: Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        if (rows == 0 or nch == 0) return;
        var a: Args = .{};
        inline for (.{ qa, cache, pos, on.tokens, on.counts, p.po, p.pm, p.pl, i64of(rows), i64of(heads), i64of(on.w), scale, @as(c_int, @intFromBool(on.sparse)), on.pt, i64of(on.ps) }) |v| a.add(v);
        try launch_.launch(if (on.fp32_weights) m.chunks_wp_fn else m.chunks_fn, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(heads, heads_tile), .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = chunksSmem(heads_tile), .pdl = m.pdl }, s, &a);
    }

    /// The chunk tiles' partials in 16-key stages over a linear cache; `nch` 512-key chunks bound the grid.
    pub fn chunksK16w(
        m: *const Mla,
        s: Stream,
        qa: u64,
        cache: u64,
        pos: u64,
        p: Partials,
        rows: usize,
        heads: usize,
        nch: usize,
        scale: f32,
        lg: u5,
    ) !void {
        if (rows == 0 or nch == 0) return;
        var a: Args = .{};
        const lgc: c_int = lg;
        inline for (.{ qa, cache, pos, p.po, p.pm, p.pl, i64of(rows), i64of(heads), scale, lgc }) |v| a.add(v);
        const grid: launch_.Dim3 = .{ .x = @intCast(rows), .y = cdiv(heads, heads_tile), .z = @intCast(nch) };
        try launch_.launch(m.chunks_k16w_fn, .{ .grid = grid, .block = .{ .x = 256 }, .shared = occSmem(), .pdl = m.pdl }, s, &a);
    }

    /// chunksK16w's partials into bf16 rows over each row's own chunks, the positions read on the device.
    pub fn mergeK16w(
        m: *const Mla,
        s: Stream,
        p: Partials,
        out: u64,
        rows: usize,
        heads: usize,
        pos: u64,
        lg: u5,
    ) !void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ p.po, p.pm, p.pl, out, i64of(rows), i64of(heads), pos, @as(c_int, lg) }) |v| a.add(v);
        const grid: launch_.Dim3 = .{ .x = @intCast(rows), .y = @intCast(heads), .z = latent_width / 128 };
        try launch_.launch(m.merge_k16w_fn, .{ .grid = grid, .block = .{ .x = 32 }, .pdl = m.pdl }, s, &a);
    }

    /// The chunk tiles over a split cache: this rank's `nch` chunks (chunk z * world + rank of the positions) into `p`.
    pub fn chunksSplit(m: *const Mla, s: Stream, qa: u64, cache: u64, pos: u64, p: Partials, rows: usize, heads: usize, nch: usize, scale: f32, world: usize, rank: usize) !void {
        if (nch == 0 or rows == 0) return;
        if (world == 0 or rank >= world) return error.SplitRank;
        var a: Args = .{};
        inline for (.{ qa, cache, pos, p.po, p.pm, p.pl, i64of(rows), i64of(heads), scale, cint(world), cint(rank) }) |v| a.add(v);
        try launch_.launch(m.chunks_split_fn, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(heads, heads_tile), .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = chunksSmem(heads_tile), .pdl = m.pdl }, s, &a);
    }

    /// `nch` chunks' partials merged into one chunk's (o, m, l in fp32) at `out`: nch 0 writes the empty one.
    pub fn mergePart(m: *const Mla, s: Stream, p: Partials, out: Partials, rows: usize, heads: usize, nch: usize) !void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ p.po, p.pm, p.pl, out.po, out.pm, out.pl, i64of(rows), i64of(heads), cint(nch) }) |v| a.add(v);
        try launch_.launch(m.merge_part_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 128 }, .pdl = m.pdl }, s, &a);
    }

    /// nch chunks' partials merged with fp32 sinks [heads] (zero-value keys, counted once) into bf16 [rows][heads][lw].
    pub fn mergeSink(m: *const Mla, s: Stream, p: Partials, sinks: u64, out: u64, rows: usize, heads: usize, nch: usize) !void {
        if (rows == 0 or heads == 0) return;
        var a: Args = .{};
        inline for (.{ p.po, p.pm, p.pl, sinks, out, i64of(rows), i64of(heads), cint(nch) }) |v| a.add(v);
        try launch_.launch(m.merge_sink_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 128 }, .pdl = m.pdl }, s, &a);
    }

    /// o [rows][heads][dv] bf16 *= bf16(sigmoid(g [rows][gs] at column h)): the head-wise output gate, in place.
    pub fn gate(m: *const Mla, s: Stream, o: u64, g: u64, gs: usize, rows: usize, heads: usize, dv: usize) !void {
        if (dv == 0 or dv > 1024 or gs < heads) return error.GateShape;
        if (rows == 0 or heads == 0) return;
        var a: Args = .{};
        inline for (.{ o, i64of(heads), g, i64of(gs) }) |v| a.add(v);
        try launch_.launch(m.gate_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = @intCast(dv) }, .pdl = m.pdl }, s, &a);
    }
};

test "mla: two blocks of the 16-key stages fit a GB10 SM" {
    try std.testing.expectEqual(@as(u32, 41664), occSmem());
    try std.testing.expect(2 * (occSmem() + 1024) <= 100 * 1024);
}

test "mla: the roped chunk tiles fit the 99 KiB a GB10 block may take, and other widths are refused" {
    try std.testing.expectEqual(@as(u32, 93568), chunksSmem(heads_tile)); // common/mla.cuh's wide_smem<16, 64>()
    try std.testing.expect(chunksSmem(heads_tile) <= 99 * 1024);
    for ([_][4]usize{ .{ 512, 128, 128, 64 }, .{ 512, 192, 128, 64 }, .{ 512, 128, 256, 64 }, .{ 512, 192, 256, 64 } }) |x|
        try geometry(x[0], x[1], x[2], x[3]);
    for ([_][4]usize{ .{ 256, 128, 128, 64 }, .{ 512, 160, 128, 64 }, .{ 512, 128, 192, 64 }, .{ 512, 128, 512, 64 }, .{ 512, 128, 128, 32 } }) |x|
        try std.testing.expectError(error.MlaGeometry, geometry(x[0], x[1], x[2], x[3]));
}

test "mla: ropeFreqs is theta^(-2i / 64) within an fp32 ulp at i = 1 and 31, against float64's exp and log" {
    const f = ropeFreqs(6e6);
    for ([_]usize{ 1, 31 }) |i| {
        const want = @exp(-@as(f64, @floatFromInt(2 * i)) / 64.0 * @log(6e6));
        try std.testing.expect(@abs(@as(f64, f[i]) - want) <= want * 0x1p-23);
    }
}
