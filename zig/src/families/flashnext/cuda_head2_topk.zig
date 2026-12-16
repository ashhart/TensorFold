//! High-precision (6-bit or 8-bit) group-64 affine Stage-1 for two-stage lm_head (Head2) on sampled top_k <= 64 rows.
//! Uses already-built affine8.cu (`tf_affine6_gemv` / `tf_affine8_gemv`) to tighten the exact Cauchy-Schwarz pruning bound
//! by 4x (6-bit, 413 MB, ~1.7 ms) or 17x (8-bit, 540 MB, ~2.2 ms) vs affine-4, eliminating fallback on P1/P4 while staying
//! 100% bit-exact to the full BF16 lm_head (`0` check-differs). Gated on cc 11.0; TF_THOR_HEAD2_TOPK_BITS=0 turns it off.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const affine = @import("cuda_draft_affine.zig");

const vocab = wt.vocab;
const dims = wt.dims;
const gs: usize = 64;
const max_rows: usize = 512;

pub const bits_env = "TF_THOR_HEAD2_TOPK_BITS";

pub fn bitsFor(cap: u32, raw: ?[]const u8) u8 {
    if (raw) |s| {
        if (std.mem.eql(u8, s, "0")) return 0;
        if (std.mem.eql(u8, s, "6")) return 6;
        if (std.mem.eql(u8, s, "8")) return 8;
        return 0;
    }
    return if (cap == 110) 6 else 0;
}

fn bf(bytes: []const u8, i: usize) f64 {
    return @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16));
}

fn roundCode(x: f32, levels: f32) u32 {
    const bounded = std.math.clamp(x, 0, levels);
    const lo = @floor(bounded);
    const integer: u32 = @intFromFloat(lo);
    const frac = bounded - lo;
    return integer + @as(u32, @intFromBool(frac > 0.5 or (frac == 0.5 and (integer & 1) == 1)));
}

/// Quantize one BF16 row (`dims` elements, dims % 64 == 0) into MLX packed `bits`-bit words (gs=64) and return the
/// sound FP32 Cauchy-Schwarz + FP32-chain upper-bound coefficient c[i] (rounded up).
pub fn quantizeRow(comptime bits: u8, row: []const u8, words: []u32, scales: []u8, biases: []u8) !f32 {
    const n = row.len / 2;
    if (n == 0 or n % gs != 0 or words.len != n * bits / 32 or scales.len != (n / gs) * 2 or biases.len != scales.len)
        return error.UnexpectedTensor;
    const levels_u: u32 = (@as(u32, 1) << bits) - 1;
    const levels: f32 = @floatFromInt(levels_u);
    @memset(words, 0);
    var e2: f64 = 0;
    var a2: f64 = 0;
    var w2: f64 = 0;
    for (0..n / gs) |g| {
        const at = g * gs;
        var lo = std.math.inf(f32);
        var hi = -std.math.inf(f32);
        for (0..gs) |j| {
            const v: f32 = @floatCast(bf(row, at + j));
            if (!std.math.isFinite(v)) return error.UnexpectedTensor;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const scale = @max((hi - lo) / levels, 1e-8);
        if (!std.math.isFinite(scale)) return error.UnexpectedTensor;
        std.mem.writeInt(u16, scales[g * 2 ..][0..2], affine.bf16(scale), .little);
        std.mem.writeInt(u16, biases[g * 2 ..][0..2], affine.bf16(lo), .little);
        const sv = bf(scales, g);
        const bv = bf(biases, g);
        for (0..gs) |j| {
            const idx = at + j;
            const w = bf(row, idx);
            const q_u = roundCode((@as(f32, @floatCast(w)) - lo) / scale, levels);
            const bit = idx * bits;
            const wd = bit >> 5;
            const sh: u5 = @intCast(bit & 31);
            words[wd] |= q_u << sh;
            if (@as(usize, sh) + bits > 32) words[wd + 1] |= q_u >> @intCast(32 - @as(usize, sh));
            const qf: f64 = @floatFromInt(q_u);
            const e = w - (qf * sv + bv);
            const a = qf * @abs(sv) + @abs(bv);
            e2 += e * e;
            a2 += a * a;
            w2 += w * w;
        }
    }
    // affine8.cu FP32 accumulation over <= 64 groups of 64 has error < 2^-15 * |a|_2 * |x|_2 (we use 2^-12 = 8x margin).
    const bound = (@sqrt(e2) + @sqrt(a2) / 4096.0 + @sqrt(w2) / 4096.0) * (1.0 + 1e-6);
    if (!std.math.isFinite(bound)) return error.UnexpectedTensor;
    var f: f32 = @floatCast(bound);
    if (@as(f64, f) < bound) f = std.math.nextAfter(f32, f, std.math.inf(f32));
    return f;
}

pub const Stage1 = struct {
    bits: u8,
    npad: usize,
    smem: u32,
    gemv_blocks: usize,
    mod: cuda.Module,
    gemv_fn: cuda.Function,
    xs64_fn: cuda.Function,
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    c: cuda.DeviceBuffer, // [vocab] fp32
    xs64: cuda.DeviceBuffer, // [max_rows, dims / 64] fp32

    pub fn maybeLoad(gpa: std.mem.Allocator, driver: *cuda.Driver, mtp_mod: cuda.Module, bytes: []const u8, sms: usize) !?*Stage1 {
        if (!cuda.kernels.available or cuda.kernels.affine8.len == 0 or cuda.kernels.affine4_pack.len == 0) return null;
        if (dims % gs != 0 or dims / gs > 64) return null;
        const cap = driver.currentCapability() catch 0;
        const bits = bitsFor(cap, if (std.c.getenv(bits_env)) |v| std.mem.span(v) else null);
        if (bits != 6 and bits != 8) return null;
        if (bytes.len != vocab * dims * 2) return error.UnexpectedTensor;

        const kw: usize = dims * bits / 32;
        const kg: usize = dims / gs;
        const words = try gpa.alloc(u32, vocab * kw);
        defer gpa.free(words);
        const scales = try gpa.alloc(u8, vocab * kg * 2);
        defer gpa.free(scales);
        const biases = try gpa.alloc(u8, vocab * kg * 2);
        defer gpa.free(biases);
        const c = try gpa.alloc(f32, vocab);
        defer gpa.free(c);

        const Work = struct {
            bytes: []const u8,
            words: []u32,
            scales: []u8,
            biases: []u8,
            c: []f32,
            bits: u8,
            kw: usize,
            kg: usize,
            r0: usize,
            r1: usize,
            failed: bool = false,
            fn run(wk: *@This()) void {
                for (wk.r0..wk.r1) |i| {
                    const row = wk.bytes[i * dims * 2 ..][0 .. dims * 2];
                    const wr = wk.words[i * wk.kw ..][0..wk.kw];
                    const sr = wk.scales[i * wk.kg * 2 ..][0 .. wk.kg * 2];
                    const br = wk.biases[i * wk.kg * 2 ..][0 .. wk.kg * 2];
                    const res = if (wk.bits == 8) quantizeRow(8, row, wr, sr, br) else quantizeRow(6, row, wr, sr, br);
                    wk.c[i] = res catch {
                        wk.failed = true;
                        return;
                    };
                }
            }
        };
        const threads = 16;
        var works: [threads]Work = undefined;
        var handles: [threads]?std.Thread = @splat(null);
        for (&works, &handles, 0..) |*wk, *h, t| {
            wk.* = .{ .bytes = bytes, .words = words, .scales = scales, .biases = biases, .c = c, .bits = bits, .kw = kw, .kg = kg, .r0 = vocab * t / threads, .r1 = vocab * (t + 1) / threads };
            h.* = std.Thread.spawn(.{}, Work.run, .{wk}) catch blk: {
                wk.run();
                break :blk null;
            };
        }
        for (handles) |h| if (h) |th| th.join();
        for (works) |wk| if (wk.failed) return error.UnexpectedTensor;

        var mod = try cuda.Module.load(driver, cuda.kernels.affine8);
        errdefer mod.unload();
        var pack_mod = try cuda.Module.load(driver, cuda.kernels.affine4_pack);
        defer pack_mod.unload();

        const gemv_name: [:0]const u8 = if (bits == 8) "tf_affine8_gemv" else "tf_affine6_gemv";
        const pack_name: [:0]const u8 = if (bits == 8) "tf_affine8_pack8" else "tf_affinen_pack";
        const gemv_fn = try mod.function(gemv_name);
        const smem = cuda.qlinear.gemvSmem(bits);
        try gemv_fn.allowDynamicShared(smem);
        const gemv_blocks = @max(1, try gemv_fn.occupancy(128, smem)) * sms;
        const pack_fn = try mod.function(pack_name);
        const scales_fn = try pack_mod.function(cuda.qlinear.symbols.pack_scales);
        const xs64_fn = try mtp_mod.function("fn_head2_xs64");

        const lay = cuda.qlinear.AffineN.layout(vocab, dims, bits);
        var w_buf = try cuda.DeviceBuffer.alloc(driver, lay.words);
        errdefer w_buf.free();
        var s_buf = try cuda.DeviceBuffer.alloc(driver, lay.scales);
        errdefer s_buf.free();
        var b_buf = try cuda.DeviceBuffer.alloc(driver, lay.scales);
        errdefer b_buf.free();

        var st = try cuda.Stream.init(driver, true);
        defer st.deinit();
        {
            var raw_w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(words));
            defer raw_w.free();
            const per: u64 = if (bits == 8) 1024 else 128 * @as(u64, bits);
            const total: u64 = @as(u64, lay.npad / 64) * kg * per;
            var a: cuda.Args = .{};
            a.add(raw_w.ptr);
            for ([_]usize{ bits, vocab, kw, kg }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(w_buf.ptr);
            a.add(@as(c_longlong, @intCast(total)));
            try cuda.launch.launch(pack_fn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
            try st.synchronize();
        }
        inline for (.{ .{ scales, s_buf.ptr }, .{ biases, b_buf.ptr } }) |pair| {
            var raw_t = try cuda.DeviceBuffer.fromHost(driver, pair[0]);
            defer raw_t.free();
            const cells: u64 = @as(u64, kg) * lay.npad;
            var a: cuda.Args = .{};
            a.add(raw_t.ptr);
            for ([_]usize{ vocab, kg, lay.npad }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(pair[1]);
            try cuda.launch.launch(scales_fn, .{ .grid = .{ .x = @intCast((cells + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
            try st.synchronize();
        }

        var c_buf = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(c));
        errdefer c_buf.free();
        var xs64_buf = try cuda.DeviceBuffer.alloc(driver, max_rows * kg * 4);
        errdefer xs64_buf.free();

        const st1 = try gpa.create(Stage1);
        st1.* = .{ .bits = bits, .npad = lay.npad, .smem = smem, .gemv_blocks = gemv_blocks, .mod = mod, .gemv_fn = gemv_fn, .xs64_fn = xs64_fn, .w = w_buf, .s = s_buf, .b = b_buf, .c = c_buf, .xs64 = xs64_buf };
        std.log.info("flashnext(thor): Head2 top-k Stage-1 on: affine{d} gs=64 copy {d} MB ({s}=0: off)", .{ bits, (w_buf.len + s_buf.len + b_buf.len + c_buf.len) >> 20, bits_env });
        return st1;
    }

    pub fn free(st1: *Stage1, gpa: std.mem.Allocator) void {
        st1.xs64.free();
        st1.c.free();
        st1.b.free();
        st1.s.free();
        st1.w.free();
        st1.mod.unload();
        gpa.destroy(st1);
    }

    /// Project `n` rows (1..64) of `x` [n, dims] bf16 into `out` [n, vocab] bf16 via affine6/affine8 gemv (16-row chunks).
    pub fn project(st1: *const Stage1, st: cuda.Stream, x: u64, out: u64, n: usize) !void {
        const kg: usize = dims / gs;
        {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(@as(c_int, @intCast(dims)));
            a.add(st1.xs64.ptr);
            a.add(@as(c_int, @intCast(n)));
            a.add(@as(c_int, @intCast(dims)));
            try cuda.launch.launch(st1.xs64_fn, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = @intCast(kg) } }, st, &a);
        }
        const tiles: usize = (vocab + 63) / 64;
        const grid_x: u32 = @intCast(@min(tiles, st1.gemv_blocks));
        var r0: usize = 0;
        while (r0 < n) : (r0 += 16) {
            const m = @min(16, n - r0);
            const part: cuda.qlinear.GemvPart = .{
                .w = st1.w.ptr,
                .scales = st1.s.ptr,
                .biases = st1.b.ptr,
                .out = out + r0 * vocab * 2,
                .n = @intCast(vocab),
                .npad = @intCast(st1.npad),
                .sk = 1,
                .tiles = @intCast(tiles),
            };
            var g: cuda.Args = .{};
            g.add(x + r0 * dims * 2);
            g.add(st1.xs64.ptr + r0 * kg * 4);
            g.add(part);
            for ([_]usize{ m, dims, dims }) |v| g.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(st1.gemv_fn, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 128 }, .shared = st1.smem, .pdl = true }, st, &g);
        }
    }
};

test "quantizeRow 6-bit and 8-bit bit-packing round-trips every code and bounds exact FP64 dot error" {
    var row: [dims * 2]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(20261204);
    for (0..dims) |j| {
        const v: f32 = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -2000, 2000))) * 0.0002;
        std.mem.writeInt(u16, row[j * 2 ..][0..2], affine.bf16(v), .little);
    }
    var h: [dims]f64 = undefined;
    var hn2: f64 = 0;
    for (&h) |*x| {
        const v: f32 = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1000, 1000))) * 0.003;
        x.* = v;
        hn2 += x.* * x.*;
    }
    const hn = @sqrt(hn2);
    var exact_dot: f64 = 0;
    for (0..dims) |j| exact_dot += bf(&row, j) * h[j];

    inline for (.{ @as(u8, 6), @as(u8, 8) }) |bits| {
        var words: [dims * bits / 32]u32 = undefined;
        var scales: [(dims / gs) * 2]u8 = undefined;
        var biases: [(dims / gs) * 2]u8 = undefined;
        const c = try quantizeRow(bits, &row, &words, &scales, &biases);
        var q_dot: f64 = 0;
        for (0..dims) |j| {
            const bit = j * bits;
            const wd = bit >> 5;
            const sh: u5 = @intCast(bit & 31);
            var code: u32 = words[wd] >> sh;
            if (@as(usize, sh) + bits > 32) code |= words[wd + 1] << @intCast(32 - @as(usize, sh));
            code &= (@as(u32, 1) << bits) - 1;
            const g = j / gs;
            const wq = @as(f64, @floatFromInt(code)) * bf(&scales, g) + bf(&biases, g);
            q_dot += wq * h[j];
        }
        try std.testing.expect(@abs(exact_dot - q_dot) <= @as(f64, c) * hn);
        if (bits == 8) try std.testing.expect(c < 0.02);
    }
    try std.testing.expectEqual(@as(u8, 6), bitsFor(110, null));
    try std.testing.expectEqual(@as(u8, 0), bitsFor(121, null));
    try std.testing.expectEqual(@as(u8, 0), bitsFor(110, "0"));
    try std.testing.expectEqual(@as(u8, 8), bitsFor(110, "8"));
}
