//! Affine-quantized x W^T on tensor units: dense or expert, exact codes and fp32 group and row sums.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const frags = @import("frags.zig");
const bf16_round = @import("bf16_round");

/// SwiGLU variants for clipped BF16 intermediates, directly rounded SiLU, and compiled MLX SiLU.
pub const Glu = enum { clipped, clipped_silu, plain };

/// The weights' bits (2-6 or 8) and group (32, 64 or 128), the output's type and the GLU epilogue.
pub const Format = struct {
    bits: u8 = 4,
    group: u16 = 64,
    out_f32: bool = false,
    glu: Glu = .clipped,
    glm_m3_fast: bool = false,
    /// Use raw-code MMAs only for groups with non-finite x; finite groups keep the +128 path bit-for-bit.
    exact_nonfinite: bool = false,
    /// Scatter and GLU gathers read this batch's active-to-global expert map.
    mapped_experts: bool = false,
    /// 6-bit codes as bf16(128 + q); null reads TF_AFFINE_6BIT_SHIFTED (off unless 1). Other widths ignore it.
    shift6: ?bool = null,
};

pub const shift6_name = "TF_AFFINE_6BIT_SHIFTED";

/// The flag as every compile reads it: unset, blank and 0 are off, 1 is on, any other text is refused.
pub fn shift6Setting(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, shift6_name, raw, false);
}

/// The define a 6-bit source takes when the shifted unpack is on; off and every other width compile the old text.
pub fn shift6Define(bits: u8, on: bool) []const u8 {
    return if (bits == 6 and on) "#define TF_SHIFT6 1\n" else "";
}

/// The kernel source for `f` (nax.h inlined for this GPU).
pub fn source(device: mtl.Device, a: std.mem.Allocator, f: Format) ![]u8 {
    const group_ok = f.group == 32 or f.group == 64 or f.group == 128;
    if (f.bits < 2 or f.bits > 8 or f.bits == 7 or !group_ok) return error.UnsupportedFormat;
    const with_nonfinite = try std.mem.replaceOwned(u8, a, ks.core_affine_mm, "#include \"affine_mm_nonfinite.h\"", ks.core_affine_nonfinite);
    defer a.free(with_nonfinite);
    const body = try frags.source(device, a, with_nonfinite);
    defer a.free(body);
    const glu = switch (f.glu) {
        .plain => "#define TF_GLU_PLAIN 1\n",
        .clipped_silu => "#define TF_GLU_ROUND_SILU 1\n",
        .clipped => "",
    };
    const m3 = if (f.glm_m3_fast and !device.tensorUnits()) "#define TF_GLM_M3_FAST 1\n" else "";
    const map = if (f.mapped_experts) "#define TF_AM_MAPPED_EXPERTS 1\n" else "";
    const nonfinite = if (f.exact_nonfinite) "#define TF_AM_EXACT_NONFINITE 1\n" else "";
    const out = if (f.out_f32) "float" else "bfloat";
    const shift = shift6Define(f.bits, f.bits == 6 and (f.shift6 orelse try shift6Setting((@import("sys").environment.Process{}).get(shift6_name))));
    const head = "#define TF_BITS {d}\n#define TF_GROUP {d}\n#define TF_OUT_T {s}\n{s}{s}{s}{s}{s}{s}";
    return std.fmt.allocPrint(a, head, .{ f.bits, f.group, out, glu, map, m3, nonfinite, shift, body });
}

/// Entry points: row sums, dense matmul, tiled and scattering gathers, ordered expert gate/up into SwiGLU.
pub const names = [8][:0]const u8{ "tf_affine_row_sums", "tf_affine_mm", "tf_affine_gather_32", "tf_affine_gather_64", "tf_affine_gather_scatter_32", "tf_affine_gather_scatter_64", "tf_affine_gather_glu_32", "tf_affine_gather_glu_64" };

/// A format's pipelines, in `names` order.
pub const Pipes = [8]mtl.Pipeline;

pub const Args = extern struct { rows: i32, n: i32, k: i32, experts: i32 };

/// Dense pitches and batch offsets in elements (sums in rows); default: one [rows, k] x [k, n] product.
pub const Strides = extern struct { x_row: i32 = 0, y_row: i32 = 0, sums_row: i32 = 1, x_batch: i32 = 0, y_batch: i32 = 0, sums_batch: i32 = 0, w_batch: i32 = 0, pad: i32 = 0 };

fn bind(e: mtl.ComputeEncoder, i: usize, r: anytype) void {
    e.setBuffer(r.buf, r.off, i);
}

/// Each row's sum over each group of x [rows, k] into `sums` (fp32 [rows, k / group]): the bias's operand.
pub fn rowSums(e: mtl.ComputeEncoder, p: Pipes, group: u32, x: anytype, sums: anytype, rows: u32, k: u32) void {
    rowSumsAt(e, p, group, x, sums, rows, k, k);
}

/// `rowSums` over rows `ld` elements apart (k of them each).
pub fn rowSumsAt(e: mtl.ComputeEncoder, p: Pipes, group: u32, x: anytype, sums: anytype, rows: u32, k: u32, ld: u32) void {
    e.setPipeline(p[0]);
    bind(e, 0, x);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(ld), .k = @intCast(k), .experts = 0 }, 5);
    bind(e, 6, sums);
    e.dispatchThreads(mtl.Size.of(k / group, rows, 1), mtl.Size.of(@min(k / group, 64), 1, 1));
}

/// y = x W^T using group `sums`; x is [rows, q.k], y is [rows, n], n = q.n rounded up to 64 (padded weights).
pub fn dense(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32) void {
    denseBm(e, p, x, sums, q, y, rows, 64);
}

/// `dense` with an explicit row-tile height `bm` (32 when compiled with TF_GLM_M3_FAST, 64 otherwise).
pub fn denseBm(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32, bm: u32) void {
    const n = std.mem.alignForward(u32, q.n, 64);
    denseBatchBm(e, p, x, sums, q, y, rows, 1, .{ .x_row = @intCast(q.k), .y_row = @intCast(n) }, bm);
}

/// `batch` dense products over per-batch weight rows with strides `s`; q.n is a multiple of 64 (e.g. heads).
pub fn denseBatch(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32, batch: u32, s: Strides) void {
    denseBatchBm(e, p, x, sums, q, y, rows, batch, s, 64);
}

/// `denseBatch` with an explicit row-tile height `bm` (32 when compiled with TF_GLM_M3_FAST, 64 otherwise).
pub fn denseBatchBm(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32, batch: u32, s: Strides, bm: u32) void {
    const n = std.mem.alignForward(u32, q.n, 64);
    e.setPipeline(p[1]);
    bind(e, 0, x);
    bind(e, 1, q.w);
    bind(e, 2, q.s);
    bind(e, 3, q.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(q.k), .experts = 0 }, 5);
    bind(e, 6, y);
    e.setValue(s, 7);
    e.dispatchGroups(mtl.Size.of(n / 64, (rows + bm - 1) / bm, batch), mtl.Size.of(32, 2, 2));
}

/// y [rows, q.n]: x times its row expert's W^T, rows expert-sorted (`offsets`: experts' first rows); q [experts, n, k].
pub fn gather(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, rows: u32, experts: u32) void {
    gatherTo(e, p, x, sums, q, offsets, y, null, rows, experts);
}

/// `gather` with sorted row i's output at row dst[i] of y (i32 [rows]; null: in sorted order).
pub fn gatherTo(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, dst: anytype, rows: u32, experts: u32) void {
    std.debug.assert(q.n % 64 == 0 and q.k % 64 == 0);
    const bm: u32 = if (rows / experts < 64) 32 else 64;
    const scatter = @TypeOf(dst) != @TypeOf(null);
    e.setPipeline(p[@as(usize, if (bm == 64) 3 else 2) + if (scatter) 2 else 0]);
    if (scatter) bind(e, 8, dst);
    bind(e, 0, x);
    bind(e, 1, q.w);
    bind(e, 2, q.s);
    bind(e, 3, q.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(q.n), .k = @intCast(q.k), .experts = @intCast(experts) }, 5);
    bind(e, 6, y);
    bind(e, 7, offsets);
    const tiles = @min(rows, (rows + bm - 1) / bm + experts - 1); // each expert's last tile may be partial
    e.dispatchGroups(mtl.Size.of(q.n / 64, tiles, 1), mtl.Size.of(32, 2, 2));
}

/// Scatter gather with compact offsets and an explicit map to the checkpoint's resident expert rows.
pub fn gatherToMapped(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, dst: anytype, ids: anytype, rows: u32, experts: u32) void {
    bind(e, 13, ids);
    gatherTo(e, p, x, sums, q, offsets, y, dst, rows, experts);
}

/// act: SwiGLU(x W_gate^T, x W_up^T) clipped at `limit`, expert-sorted pairs (`offsets`); pair i: x row order[i]/topk.
pub fn gatherGlu(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, act: anytype, rows: u32, experts: u32, topk: u32, limit: f32) void {
    std.debug.assert(gate.n % 32 == 0 and gate.k % 64 == 0 and gate.n == up.n and gate.k == up.k);
    const bm: u32 = if (rows / experts < 200) 32 else 64; // 32-row tiles waste less of each expert's last tile until ~200 rows
    e.setPipeline(p[if (bm == 64) 7 else 6]);
    bind(e, 0, x);
    bind(e, 1, gate.w);
    bind(e, 2, gate.s);
    bind(e, 3, gate.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(gate.n), .k = @intCast(gate.k), .experts = @intCast(experts) }, 5);
    bind(e, 6, act);
    bind(e, 7, offsets);
    bind(e, 8, order);
    bind(e, 9, up.w);
    bind(e, 10, up.s);
    bind(e, 11, up.b);
    e.setValue([2]f32{ @floatFromInt(topk), limit }, 12);
    const tiles = @min(rows, (rows + bm - 1) / bm + experts - 1); // each expert's last tile may be partial
    e.dispatchGroups(mtl.Size.of(gate.n / 32, tiles, 1), mtl.Size.of(32, 2, 2));
}

/// The GLU gather over a compact active expert list, with no copy of expert weights.
pub fn gatherGluMapped(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, act: anytype, ids: anytype, rows: u32, experts: u32, topk: u32, limit: f32) void {
    bind(e, 13, ids);
    gatherGlu(e, p, x, sums, gate, up, offsets, order, act, rows, experts, topk, limit);
}

/// The code at bit `at` of a little-endian bit stream (MLX's packing at every width).
fn code(bytes: []const u8, at: usize, bits: usize) u32 {
    var v: u32 = 0;
    for (0..3) |i| if (at / 8 + i < bytes.len) {
        v |= @as(u32, bytes[at / 8 + i]) << @intCast(8 * i);
    };
    return (v >> @intCast(at % 8)) & ((@as(u32, 1) << @intCast(bits)) - 1);
}

const bf16 = bf16_round.bits; // round to nearest even; NaN stays NaN

fn f32of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "dense and gathered, each format, against exact sums on the host" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest; // a recording Metal stand-in has no device
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    const E = 3;
    const N = 128;
    const K = 256;
    const counts = [E]u32{ 37, 0, 70 }; // an empty expert and partial tiles; densely, 107 rows (a partial tile)
    const R = counts[0] + counts[1] + counts[2];
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for ([_][2]usize{
        .{ 4, 64 },
        .{ 4, 32 },
        .{ 8, 64 },
        .{ 8, 32 },
        .{ 2, 64 },
        .{ 2, 32 },
        .{ 3, 64 },
        .{ 5, 64 },
        .{ 6, 64 },
        .{ 5, 32 },
        .{ 6, 32 },
        .{ 2, 128 },
        .{ 4, 128 },
        .{ 8, 128 },
    }) |fmt| {
        const bits = fmt[0];
        const group = fmt[1];
        const w_bytes = E * N * K * bits / 8;
        const s_n = E * N * K / group;
        const opts = mtl.ResourceOptions.shared;
        const bufs = [_]mtl.Buffer{ try device.buffer(R * K * 2, opts), try device.buffer(w_bytes, opts), try device.buffer(s_n * 2, opts), try device.buffer(s_n * 2, opts), try device.buffer(E * 4, opts), try device.buffer(5 * R * N * 4, opts), try device.buffer(R * (K / group) * 4, opts), try device.buffer(R * 4, opts) };
        const dst = bufs[7].slice(i32, R); // the scatter's destinations: rows reversed
        for (dst, 0..) |*d, i| d.* = @intCast(R - 1 - i);
        defer for (bufs) |b| b.deinit();
        const x = bufs[0].slice(u16, R * K);
        for (x) |*v| v.* = bf16(rnd.float(f32) * 2 - 1);
        const wb = bufs[1].slice(u8, w_bytes);
        rnd.bytes(wb);
        const sc = bufs[2].slice(u16, s_n);
        const bi = bufs[3].slice(u16, s_n);
        for (sc, bi) |*s, *b| {
            s.* = bf16((rnd.float(f32) + 0.5) / 64);
            b.* = bf16(-(rnd.float(f32) + 0.5) * 0.15);
        }
        const offs = bufs[4].slice(i32, E);
        var first: i32 = 0;
        for (offs, counts) |*o, c| {
            o.* = first;
            first += @intCast(c);
        }
        var pipes: [2]Pipes = undefined;
        for (0..2) |o| {
            const src = try source(device, a, .{ .bits = @intCast(bits), .group = @intCast(group), .out_f32 = o == 1 });
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            for (names, 0..) |n, i| pipes[o][i] = try mtl.Pipeline.init(device, lib, n, false);
        }
        defer for (pipes) |pp| for (pp) |p| p.deinit();
        const xr = .{ .buf = bufs[0], .off = @as(usize, 0) };
        const sums = .{ .buf = bufs[6], .off = @as(usize, 0) };
        const q = .{ .w = .{ .buf = bufs[1], .off = @as(usize, 0) }, .s = .{ .buf = bufs[2], .off = @as(usize, 0) }, .b = .{ .buf = bufs[3], .off = @as(usize, 0) }, .n = @as(u32, N), .k = @as(u32, K) };
        const out = [5]struct { buf: mtl.Buffer, off: usize }{ .{ .buf = bufs[5], .off = 0 }, .{ .buf = bufs[5], .off = R * N * 4 }, .{ .buf = bufs[5], .off = 2 * R * N * 4 }, .{ .buf = bufs[5], .off = 3 * R * N * 4 }, .{ .buf = bufs[5], .off = 4 * R * N * 4 } };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        rowSums(enc, pipes[0], @intCast(group), xr, sums, R, K);
        gather(enc, pipes[0], xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, out[0], R, E); // bf16
        gather(enc, pipes[1], xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, out[1], R, E); // fp32
        dense(enc, pipes[0], xr, sums, q, out[2], R); // expert 0's weights for every row, bf16
        dense(enc, pipes[1], xr, sums, q, out[3], R); // fp32
        gatherTo(enc, pipes[1], xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, out[4], .{ .buf = bufs[7], .off = @as(usize, 0) }, R, E); // fp32, rows reversed
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        const all = bufs[5].contents();
        const g16: [*]const u16 = @ptrCast(@alignCast(all));
        const g32: [*]const f32 = @ptrCast(@alignCast(all + R * N * 4));
        const d16: [*]const u16 = @ptrCast(@alignCast(all + 2 * R * N * 4));
        const d32: [*]const f32 = @ptrCast(@alignCast(all + 3 * R * N * 4));
        const s32: [*]const f32 = @ptrCast(@alignCast(all + 4 * R * N * 4));
        for (0..R) |i| for (0..N) |n| try std.testing.expectEqual(g32[i * N + n], s32[@as(usize, @intCast(dst[i])) * N + n]);
        var r: usize = 0;
        for (counts, 0..) |c, ex| for (0..c) |_| {
            for ([2]usize{ ex, 0 }, 0..) |use, pass| for (0..N) |n| {
                const row = use * N + n;
                var sum: f64 = 0;
                var mag: f64 = 0;
                for (0..K / group) |g| {
                    var dot: f64 = 0;
                    var dmag: f64 = 0; // the sizes the fp32 sums carry: codes (4-bit ones plus 128) times x
                    var xs: f64 = 0;
                    var xmag: f64 = 0;
                    const off: f64 = if (bits == 4) 128 else 0;
                    for (0..group) |j| {
                        const k = g * group + j;
                        const qv: u32 = code(wb, (row * K + k) * bits, bits);
                        const xv: f64 = f32of(x[r * K + k]);
                        dot += @as(f64, @floatFromInt(qv)) * xv;
                        dmag += (@as(f64, @floatFromInt(qv)) + off) * @abs(xv);
                        xs += xv;
                        xmag += @abs(xv);
                    }
                    const sg = row * (K / group) + g;
                    const s: f64 = f32of(sc[sg]);
                    const b: f64 = f32of(bi[sg]);
                    sum += s * dot + b * xs;
                    mag += s * dmag + @abs(b - off * s) * xmag;
                }
                const got = if (pass == 0) g32[r * N + n] else d32[r * N + n];
                const got16 = if (pass == 0) g16[r * N + n] else d16[r * N + n];
                try std.testing.expect(@abs(got - sum) <= 4e-6 * mag + 1e-30); // fp32 order only
                try std.testing.expectEqual(bf16(got), got16);
            };
            r += 1;
        };
    }
}

test "a batch of dense products with pitches: each batch's rows of x, the weights and y" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest; // a recording Metal stand-in has no device
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    const B = 3; // batches, interleaved in x and y like heads in a row: x [R, B, K], y [R, B, N]
    const N = 64;
    const K = 128;
    const R = 70;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const opts = mtl.ResourceOptions.shared;
    const bufs = [_]mtl.Buffer{ try device.buffer(R * B * K * 2, opts), try device.buffer(B * N * K / 2, opts), try device.buffer(B * N * K / 64 * 2, opts), try device.buffer(B * N * K / 64 * 2, opts), try device.buffer(R * B * N * 2, opts), try device.buffer(R * B * (K / 64) * 4, opts) };
    defer for (bufs) |b| b.deinit();
    const x = bufs[0].slice(u16, R * B * K);
    for (x) |*v| v.* = bf16(rnd.float(f32) * 2 - 1);
    const wb = bufs[1].slice(u8, B * N * K / 2);
    rnd.bytes(wb);
    const sc = bufs[2].slice(u16, B * N * K / 64);
    const bi = bufs[3].slice(u16, B * N * K / 64);
    for (sc, bi) |*s, *b| {
        s.* = bf16((rnd.float(f32) + 0.5) / 64);
        b.* = bf16(-(rnd.float(f32) + 0.5) * 0.15);
    }
    const src = try source(device, a, .{});
    defer a.free(src);
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var pipes: Pipes = undefined;
    for (names, 0..) |n, i| pipes[i] = try mtl.Pipeline.init(device, lib, n, false);
    defer for (pipes) |p| p.deinit();
    const xr = .{ .buf = bufs[0], .off = @as(usize, 0) };
    const sums = .{ .buf = bufs[5], .off = @as(usize, 0) };
    const q = .{ .w = .{ .buf = bufs[1], .off = @as(usize, 0) }, .s = .{ .buf = bufs[2], .off = @as(usize, 0) }, .b = .{ .buf = bufs[3], .off = @as(usize, 0) }, .n = @as(u32, N), .k = @as(u32, K) };
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    rowSums(enc, pipes, 64, xr, sums, R * B, K); // x as [R * B, K]: batch b's row r is row r * B + b
    denseBatch(enc, pipes, xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, R, B, .{ .x_row = B * K, .y_row = B * N, .sums_row = B, .x_batch = K, .y_batch = N, .sums_batch = 1, .w_batch = N });
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    const y = bufs[4].slice(u16, R * B * N);
    for (0..R) |r| for (0..B) |b| for (0..N) |n| {
        const row = b * N + n;
        var sum: f64 = 0;
        var mag: f64 = 0;
        for (0..K / 64) |g| {
            var dot: f64 = 0;
            var xs: f64 = 0;
            var xmag: f64 = 0;
            const xrow = (r * B + b) * K;
            for (0..64) |j| {
                const k = g * 64 + j;
                const qv: u32 = (wb[(row * K + k) / 2] >> @intCast(4 * (k % 2))) & 15;
                const xv: f64 = f32of(x[xrow + k]);
                dot += @as(f64, @floatFromInt(qv)) * xv;
                xs += xv;
                xmag += @abs(xv);
            }
            const sg = row * (K / 64) + g;
            const s: f64 = f32of(sc[sg]);
            sum += s * dot + @as(f64, f32of(bi[sg])) * xs;
            mag += s * 143 * xmag + @abs(f32of(bi[sg]) - 128 * s) * xmag; // the sizes the fp32 sums carry (codes plus 128)
        }
        const got: f64 = f32of(y[(r * B + b) * N + n]);
        try std.testing.expect(@abs(got - sum) <= @abs(sum) / 128.0 + 4e-6 * mag); // one bf16 rounding of the fp32 sum
    };
}

test "host bf16: today's bits on every zero, subnormal, infinity and tie; a NaN stays NaN" {
    const old = struct {
        /// bf16 as it was spelled before it was core's bits(): the oracle for every non-NaN input.
        fn spelled(v: f32) u16 {
            const u: u32 = @bitCast(v);
            return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        }

        fn kept(u: u32) !void {
            const v: f32 = @bitCast(u);
            const h = bf16(v);
            if (!std.math.isNan(v)) return std.testing.expectEqual(spelled(v), h);
            try std.testing.expect(std.math.isNan(f32of(h)));
            try std.testing.expectEqual(u >> 31, h >> 15);
        }
    };
    for (0..1 << 25) |i| { // sign, exponent 0 or 255, every mantissa
        const top: u32 = if (i & 1 << 23 != 0) 0x7f80_0000 else 0;
        try old.kept(@as(u32, @intCast(i >> 24)) << 31 | top | @as(u32, @intCast(i & 0x7f_ffff)));
    }
    for (0..1 << 16) |hi| for ([_]u32{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xffff }) |lo| try old.kept(@as(u32, @intCast(hi)) << 16 | lo);
    var prng = std.Random.DefaultPrng.init(1863);
    for (0..1 << 22) |_| try old.kept(prng.random().int(u32));
    try std.testing.expectEqual(@as(u16, 0x7f80), old.spelled(@bitCast(@as(u32, 0x7f800001)))); // the old copy's +Inf
    try std.testing.expectEqual(@as(u16, 0x8000), old.spelled(@bitCast(@as(u32, 0x7fff8001)))); // and its -0
    for ([_]u32{ 0x7f800001, 0x7fff8001, 0xffff8001, 0x7fc00000, 0xffffffff, 0x7fbfffff, 0xffa00000 }) |u| try old.kept(u);
}
