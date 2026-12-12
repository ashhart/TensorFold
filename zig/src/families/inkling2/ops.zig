//! Inkling 2's glue kernels (inkling2/ops.cu): embedding, residual mix, row dots, router, SwiGLU epilogue, convs.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");

pub const max_blocks = config.max_blocks;
pub const max_queries = 3;

/// ops.cu's MixArgs, field for field.
pub const MixArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0),
    partial: u64,
    query: u64,
    norm: [max_queries]u64 = @splat(0),
    out: u64,
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

/// ops.cu's ConvArgs, field for field.
pub const ConvArgs = extern struct {
    x: u64,
    state: u64,
    w: u64,
    dyn: u64 = 0,
    base: u64 = 0,
    resid: u64 = 0,
    out: u64 = 0,
    segs: u64 = 0, // int4 per stream: row0, rows, state slot (0: one stream)
    hist: u64 = 0, // fp32 [rows][c]: each row's input as the state keeps it (0: none)
    hists: u64 = 0, // u64 per stream: its history's address, `hist` then a byte offset into each (0: one history)
    part_stride: i64 = 0, // elements between the ranks' partials of x (parts > 1)
    state_stride: i64 = 0, // elements between the streams' states
    parts: i32 = 1,
    x_bf16: i32 = 0,
    round_in: i32 = 0,
    heads: i32 = 1,
    c: i32,
    rows: i32,
    mode: i32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    rows_mod: cuda.Module,
    rowdot_tiles: cuda.Function,
    rowdot_tiles_bf16: cuda.Function,
    rowdot_tiles_bf16_reference: cuda.Function,
    prompt_64x16: ?cuda.Function = null,
    /// Serving dispatches prompt_64x16 only where it was timed (servesPrompt64x16); the contract checks it on every SM.
    prompt_64x16_served: bool = false,
    prompt_tail: cuda.Function,
    embed: cuda.Function,
    mix: cuda.Function,
    mix_rows: cuda.Function,
    mix_roles: cuda.Function,
    mix_reg: cuda.Function, // decode rows of at most mix_reg_width columns: registers, mix's bits
    mix_roles_reg: cuda.Function,
    rowdot: cuda.Function,
    rowdot_stream: cuda.Function,
    rowdot_rows16: cuda.Function,
    rowdot_rows16_bf16: cuda.Function,
    rowdot_small: cuda.Function,
    topk: cuda.Function,
    conv: cuda.Function,
    conv_v2: cuda.Function,
    softcap: cuda.Function,
    top1: cuda.Function,
    tobf: cuda.Function,
    put_words: cuda.Function,
    rewind: cuda.Function,
    race1: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_ops);
        errdefer mod.unload();
        var rows_mod = try cuda.Module.load(d, cuda.kernels.inkling2_rows);
        errdefer rows_mod.unload();
        return .{
            .mod = mod,
            .rows_mod = rows_mod,
            .rowdot_tiles = try rows_mod.function("tf_ink2_rowdot_tiles"),
            .rowdot_tiles_bf16 = try rows_mod.function("tf_ink2_rowdot_tiles_bf16_staged"),
            .rowdot_tiles_bf16_reference = try rows_mod.function("tf_ink2_rowdot_tiles_bf16"),
            .prompt_64x16 = try rows_mod.function("tf_ink2_rowdot_bf16_64x16"),
            .prompt_64x16_served = servesPrompt64x16(try d.currentCapability()),
            .prompt_tail = try rows_mod.function("tf_ink2_prompt_tail"),
            .embed = try mod.function("tf_ink2_embed"),
            .mix = try mod.function("tf_ink2_mix"),
            .mix_rows = try mod.function("tf_ink2_mix_rows"),
            .mix_roles = try mod.function("tf_ink2_mix_roles"),
            .mix_reg = try mod.function("tf_ink2_mix_reg"),
            .mix_roles_reg = try mod.function("tf_ink2_mix_roles_reg"),
            .rowdot = try mod.function("tf_ink2_rowdot"),
            .rowdot_stream = try mod.function("tf_ink2_rowdot_stream"),
            .rowdot_rows16 = try rows_mod.function("tf_ink2_rowdot_rows16"),
            .rowdot_rows16_bf16 = try rows_mod.function("tf_ink2_rowdot_rows16_bf16"),
            .rowdot_small = try mod.function("tf_ink2_rowdot_small"),
            .topk = try mod.function("tf_ink2_topk"),
            .conv = try mod.function("tf_ink2_conv"),
            .conv_v2 = try mod.function("tf_ink2_conv_v2"),
            .softcap = try mod.function("tf_ink2_softcap"),
            .top1 = try mod.function("tf_ink2_top1"),
            .tobf = try mod.function("tf_ink2_tobf"),
            .put_words = try mod.function("tf_ink2_put_words"),
            .rewind = try mod.function("tf_ink2_conv_rewind"),
            .race1 = try mod.function("tf_ink2_race1"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.rows_mod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// Embedding rows of `ids` (int32 on the device) through embed_norm into bf16 [rows, c].
pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, rows: usize, table: u64, norm: u64, out: u64, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ ids, table, norm, out }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.embed, s, .{ .x = @intCast(rows) }, 256, &a);
}

/// mix_reg.cuh's kMixRegCols x 512: the widest row tf_ink2_mix_reg holds in registers.
pub const mix_reg_width = 5 * 512;

/// Which mix kernel a call takes; every one gives mix_rows' bits (kernel contract).
pub const MixKernel = enum { reg, staged, rows };

/// Decode rows (<= 16): the register mix up to mix_reg_width columns, else the staged one; wider: mix_rows.
pub fn mixKernel(rows: i32, c: i32) MixKernel {
    if (rows > 16) return .rows;
    return if (c <= mix_reg_width) .reg else .staged;
}

fn narrowMix(k: *const Kernels, rows: i32, c: i32, roles: bool) cuda.Function {
    return switch (mixKernel(rows, c)) {
        .rows => k.mix_rows,
        .reg => if (roles) k.mix_roles_reg else k.mix_reg,
        .staged => if (roles) k.mix_roles else k.mix,
    };
}

/// The residual mix of each row and query, normed: a block a row.
pub fn mix(k: *const Kernels, s: cuda.Stream, m: MixArgs) !void {
    if (m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixWidth; // ops.cu: kMixCache x 512 columns, 16-byte copies
    var a: cuda.Args = .{};
    a.add(m);
    try go(narrowMix(k, m.rows, m.c, false), s, .{ .x = @intCast(m.rows) }, 512, &a); // equal bits every way
}

/// Up to three independent mixes of one row count in one launch, blockIdx.z the role: each role's bits are mix's.
pub fn mixRoles(k: *const Kernels, s: cuda.Stream, roles: []const MixArgs) !void {
    if (roles.len == 0 or roles.len > max_queries) return error.Inkling2MixRoles;
    for (roles) |m| if (m.rows != roles[0].rows or m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixRoles;
    if (roles[0].rows > 16) {
        for (roles) |m| try mix(k, s, m); // wide calls stay on mix_rows, a launch a role
        return;
    }
    var r: [max_queries]MixArgs = undefined;
    for (&r, 0..) |*d, i| d.* = roles[@min(i, roles.len - 1)];
    var a: cuda.Args = .{};
    a.add(r);
    try go(narrowMix(k, roles[0].rows, roles[0].c, true), s, .{ .x = @intCast(roles[0].rows), .z = @intCast(roles.len) }, 512, &a);
}

/// The 64x16 prompt kernel serves SM120 only, where it was timed; every other SM keeps the staged 32x16 kernel.
pub fn servesPrompt64x16(capability: u32) bool {
    return capability == 120;
}

/// The kernels as the contract runs them: the 64x16 prompt kernel dispatched on any SM whose image holds it.
pub fn contractKernels(k: *const Kernels) Kernels {
    var c = k.*;
    c.prompt_64x16_served = c.prompt_64x16 != null;
    return c;
}

/// Tiles: fp32 outs from 32 rows, bf16 outs past 128 rows (prompt chunks) and 32+ outputs; both need 16-byte bases.
fn tiled(rows: usize, j: usize, c: usize, x: u64, w: u64, out_bf16: bool) bool {
    if (c % 128 != 0 or x % 16 != 0 or w % 16 != 0) return false;
    if (!out_bf16) return rows >= 32;
    return rows >= 129 and j >= 32;
}

/// Weights of 8 MiB and up (attention gate, wo, the head) stream 512-byte row copies; the choice reads no row count.
fn streamed(j: usize, c: usize, x: u64, w: u64) bool {
    return j * c * 2 >= 8 << 20 and c % 8 == 0 and x % 16 == 0 and w % 16 == 0;
}

/// Past a stream block's 8 rows the 16-row tile reads each weight row once; StreamDot would read it twice.
fn decode_tile16(rows: usize, j: usize, c: usize, x: u64, w: u64) bool {
    return rows > 8 and rows <= 16 and j * c * 2 >= 8 << 20 and c % 128 == 0 and x % 16 == 0 and w % 16 == 0;
}

/// Router, sinks, conv taps (< 1 MiB) at <= 4 rows stage whole rows; router 6.0 -> 4.3 us at 1 row, slower at 8
fn small(rows: usize, j: usize, c: usize, x: u64, w: u64) bool {
    return rows <= 4 and j * c * 2 < 1 << 20 and c % 8 == 0 and c <= 8192 and x % 16 == 0 and w % 16 == 0;
}

/// out[row, j] = x[row] . w[j] over `c` (bf16 in), `j` outputs a row, bf16 or fp32 out, sigmoid when `sigmoid`.
pub fn rowdot(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, sigmoid: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    if (tiled(rows, j, c, x, w, out_bf16)) { // 32 x 16 tiles, the same sums in the same order
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid) }) |v| a.add(v);
        if (out_bf16 and !sigmoid and rows == 2048 and ((j == 3072 and c == 2304) or (j == 2304 and c == 3072)))
            if (k.prompt_64x16_served) if (k.prompt_64x16) |f| return go(f, s, .{ .x = @intCast(rows / 64), .y = @intCast(j / 16) }, 256, &a);
        const f = if (out_bf16) k.rowdot_tiles_bf16 else k.rowdot_tiles;
        return go(f, s, .{ .x = @intCast((rows + 31) / 32), .y = @intCast((j + 15) / 16) }, 256, &a);
    }
    if (decode_tile16(rows, j, c, x, w)) { // rows 9..16 stage the block's weight rows once (#5090)
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid) }) |v| a.add(v);
        const f = if (out_bf16) k.rowdot_rows16_bf16 else k.rowdot_rows16;
        return go(f, s, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((j + 15) / 16) }, 256, &a);
    }
    if (streamed(j, c, x, w)) { // ops.cu's StreamDot: 8 rows x 8 outputs a block, the same sums in the same order
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
        return go(k.rowdot_stream, s, .{ .x = @intCast((rows + 7) / 8), .y = @intCast((j + 7) / 8) }, 128, &a);
    }
    for ([_]i32{ int(j), int(c), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    if (small(rows, j, c, x, w)) // ops.cu's dotOut on staged rows: the same sums in the same order
        return cuda.launch.launch(k.rowdot_small, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((j + 1) / 2) }, .block = .{ .x = 64 }, .shared = @intCast(3 * c * 2) }, s, &a);
    try go(k.rowdot, s, .{ .x = @intCast(rows), .y = @intCast((j + 7) / 8) }, 256, &a);
}

/// tf_ink2_topk's block: 64 threads up to 8 experts each, else 512; strict pick order + thread 0's sum: same bits.
pub fn topkThreads(experts: usize) u32 {
    return if (experts <= 64 * 8) 64 else 512;
}

/// The router's picks and weights from fp32 sigmoid scores [rows, experts] and the selection bias.
pub fn topk(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32) !void {
    if (experts > 512 * 8 or top > 32) return error.Inkling2RouterShape;
    var a: cuda.Args = .{};
    for ([_]u64{ scores, bias, pick, wts }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(top));
    a.add(scale);
    try go(k.topk, s, .{ .x = @intCast(rows) }, topkThreads(experts), &a);
}

/// Decode conv uses 1 warp (32 channels) per CTA with hoisted tap weights when rows <= 32 (4x CTA count, bit-exact).
pub fn useConvV2(rows: i32) bool {
    return rows > 0 and rows <= 32;
}

/// A short convolution over each of `streams` streams' rows, their states carried (ops.cu's tf_ink2_conv / conv_v2).
pub fn conv(k: *const Kernels, s: cuda.Stream, c: ConvArgs, streams: usize) !void {
    var a: cuda.Args = .{};
    a.add(c);
    // a stream's rows in blocks of 32 (blocks past a stream's rows return at once)
    const z: u32 = @intCast(std.math.divCeil(i32, c.rows, 32) catch unreachable);
    if (useConvV2(c.rows)) {
        return go(k.conv_v2, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 32) catch unreachable), .y = @intCast(streams), .z = z }, 32, &a);
    }
    try go(k.conv, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 128) catch unreachable), .y = @intCast(streams), .z = z }, 128, &a);
}

/// ops.cu's RewindSite: a conv site's slot-0 state, byte offsets of its rows in a hist and in a slot's backup, its C.
pub const RewindSite = extern struct { state: u64, hist: i64, backup: i64, c: i32, pad: i32 = 0 };

/// A slot's last window keeps `n` rows: every site's state from its backup (`backup`: the slot's) and `hist` rows.
pub fn rewind(k: *const Kernels, s: cuda.Stream, sites: u64, n_sites: usize, widest: usize, backup: u64, hist: u64, slot: usize, row0: usize, n: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ sites, backup, hist }) |v| a.add(v);
    for ([_]i32{ int(slot), int(row0), int(n) }) |v| a.add(v);
    try go(k.rewind, s, .{ .x = @intCast((widest + 127) / 128), .y = @intCast(n_sites) }, 128, &a);
}

/// tanh(x / cap) * cap over `n` fp32 logits in place.
pub fn softcap(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, cap: f32) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(n)));
    a.add(cap);
    try go(k.softcap, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

/// Each of `rows` fp32 rows (`stride` apart): its largest value among the first `n` (lowest id on ties), id + `base`.
pub fn top1(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, base: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(int(base));
    a.add(val);
    a.add(id);
    try go(k.top1, s, .{ .x = @intCast(rows) }, 1024, &a);
}

/// One fp32 row's keyed Gumbel race at position `pos` (sample.cu's keys, ids `base` + i): best score and id.
pub fn race1(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, base: usize, seed: u64, inv_t: f32, pos: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(int(n));
    a.add(int(base));
    a.add(seed);
    a.add(inv_t);
    a.add(@as(u32, @intCast(pos)));
    a.add(val);
    a.add(id);
    try go(k.race1, s, .{ .x = 1 }, 1024, &a);
}

/// `rows` fp32 rows into bf16 rows of `out` at column `col0`: `n` columns rounded, the rest of `width` set to -inf.
pub fn tobf(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, out: u64, out_stride: usize, col0: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(out);
    a.add(@as(i64, @intCast(out_stride)));
    a.add(@as(i64, @intCast(col0)));
    a.add(int(width));
    try go(k.tobf, s, .{ .x = @intCast((width + 255) / 256), .y = @intCast(rows) }, 256, &a);
}

/// ops.cu's Ink2Words: a link step's header and ids, passed by value.
pub const Words = extern struct { w: [96]u32 };

/// The first `n` of `words` to `dst` on the stream (no host buffer to keep alive).
pub fn putWords(k: *const Kernels, s: cuda.Stream, dst: u64, n: usize, words: Words) !void {
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(int(n));
    a.add(words);
    try go(k.put_words, s, .{ .x = 1 }, 128, &a);
}

test "ops: the argument structs keep ops.cu's layouts" {
    try std.testing.expectEqual(@as(usize, 8 * 8 + 8 + 8 + 3 * 8 + 8 + 6 * 4), @sizeOf(MixArgs));
    try std.testing.expectEqual(@as(usize, 10 * 8 + 2 * 8 + 7 * 4 + 4), @sizeOf(ConvArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(RewindSite));
}

test "ops.rowdot: which calls take the tile kernels" {
    const t = std.testing;
    try t.expect(!tiled(128, 384, 2304, 0, 0, true)); // a decode round keeps tf_ink2_rowdot
    try t.expect(tiled(129, 384, 2304, 0, 0, true));
    try t.expect(!tiled(129, 31, 2304, 0, 0, true)); // narrow outputs (the sinks) keep it too
    try t.expect(tiled(129, 32, 2304, 0, 0, true));
    try t.expect(!tiled(129, 32, 2304, 2, 0, true)); // each base alone off 16-byte alignment falls back
    try t.expect(!tiled(129, 32, 2304, 0, 2, true));
    try t.expect(!tiled(129, 32, 2304 + 1, 0, 0, true));
    try t.expect(!tiled(31, 16, 2304, 0, 0, false)); // fp32 as before: 32 rows, c % 128
    try t.expect(!tiled(32, 16, 2304, 2, 2, false)); // misaligned fp32 bases fall back: uint4 tile loads need 16 bytes
}

test "ops.conv: decode batches <= 32 rows dispatch 1-warp conv_v2 (4x CTA grid) and prompt batches keep conv" {
    const t = std.testing;
    try t.expect(useConvV2(1) and useConvV2(7) and useConvV2(32));
    try t.expect(!useConvV2(0) and !useConvV2(33) and !useConvV2(2048));
    const Fake = struct {
        var last_fn: usize = 0;
        var grid: [3]u32 = .{ 0, 0, 0 };
        var block: u32 = 0;
        fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
            last_fn = @intFromPtr(f);
            grid = .{ gx, gy, gz };
            block = bx;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    var k: Kernels = undefined;
    k.conv = .{ .d = &d, .handle = @ptrFromInt(1) };
    k.conv_v2 = .{ .d = &d, .handle = @ptrFromInt(2) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    try conv(&k, s, .{ .x = 0, .state = 0, .w = 0, .c = 2304, .rows = 7, .mode = 0 }, 4);
    try t.expectEqual(@as(usize, 2), Fake.last_fn);
    try t.expectEqual([3]u32{ 72, 4, 1 }, Fake.grid);
    try t.expectEqual(@as(u32, 32), Fake.block);
    try conv(&k, s, .{ .x = 0, .state = 0, .w = 0, .c = 2304, .rows = 64, .mode = 0 }, 1);
    try t.expectEqual(@as(usize, 1), Fake.last_fn);
    try t.expectEqual([3]u32{ 18, 1, 2 }, Fake.grid);
    try t.expectEqual(@as(u32, 128), Fake.block);
}

test {
    _ = @import("rowdot_dispatch_test.zig");
}
