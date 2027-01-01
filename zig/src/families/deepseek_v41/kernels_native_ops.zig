//! Native CUDA fallbacks for DeepSeek-V4.1 _rope, _rms, and _plain (dsv41_glue native_ops.cuh).
const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const rp = @import("kernels_replay.zig");

const Arg = rp.Arg;
const Kw = rp.Kw;
const Call = rp.Call;
const DType = rp.DType;
const Tensor = rp.Tensor;

pub const rope_sym: [:0]const u8 = "dsv41_native_rope";
pub const rms_sym: [:0]const u8 = "dsv41_native_rms";
pub const plain_sym: [:0]const u8 = "dsv41_native_plain";

pub const Set = struct {
    rope: ?cuda.Function = null,
    rms: ?cuda.Function = null,
    plain: ?cuda.Function = null,

    pub fn load(m_glue: cuda.Module) Set {
        return .{
            .rope = m_glue.function(rope_sym) catch null,
            .rms = m_glue.function(rms_sym) catch null,
            .plain = m_glue.function(plain_sym) catch null,
        };
    }

    pub fn available(s: Set) bool {
        return s.rope != null and s.rms != null and s.plain != null;
    }
};

/// True when any of `_rope`, `_rms`, or `_plain` has no loaded Triton AOT variant in `aot`.
pub fn missingInAot(aot: *const cuda.aot.Set) bool {
    const needed = [_][]const u8{ "_rope", "_rms", "_plain" };
    for (needed) |name| {
        const present = for (aot.variants) |v| {
            if (std.mem.eql(u8, v.spec.@"fn", name)) break true;
        } else false;
        if (!present) return true;
    }
    return false;
}

fn dim(t: Tensor, i: usize) !usize {
    if (i >= t.shape.len or t.shape[i] < 0) return error.WrongArgument;
    return @intCast(t.shape[i]);
}

/// tf_dsv41_glue_v1.rope: native exact IEEE-754 RoPE rotation (bf16 or f32 X -> bf16 OUT).
pub fn replayRope(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const f = o.f.native_ops.rope orelse return error.Unsupported;
    const c: Call = .{
        .args = args,
        .kwargs = kwargs,
        .names = &.{ "x", "x_rs", "x_hs", "out", "o_rs", "o_hs", "cs", "cs_rs", "pos", "H", "nope", "half", "copy_nope" },
    };
    const x = try c.tensor(0);
    const out = try c.tensor(3);
    const cs = try c.tensor(6);
    const pos = try c.tensor(8);
    if ((x.dtype != .bf16 and x.dtype != .f32) or out.dtype != .bf16 or cs.dtype != .f32 or pos.dtype != .i64)
        return error.WrongArgument;
    const rows = try dim(x, 0);
    if (try dim(out, 0) != rows or try dim(pos, 0) != rows) return error.WrongArgument;
    const heads = try c.int(9);
    const nope = try c.int(10);
    const half = try c.int(11);
    if (heads <= 0 or nope < 0 or half <= 0) return error.WrongArgument;
    if (rows == 0) return true;
    const copy_nope = try c.boolean(12, false);
    var a: cuda.Args = .{};
    a.add(x.ptr);
    a.add(try c.int(1));
    a.add(try c.int(2));
    a.add(out.ptr);
    a.add(try c.int(4));
    a.add(try c.int(5));
    a.add(cs.ptr);
    a.add(try c.int(7));
    a.add(pos.ptr);
    a.add(@as(i32, @intCast(heads)));
    a.add(@as(i32, @intCast(nope)));
    a.add(@as(i32, @intCast(half)));
    a.add(@as(i32, @intFromBool(x.dtype == .f32)));
    a.add(@as(i32, @intFromBool(copy_nope)));
    const hy: usize = @intCast(@divTrunc(heads + 3, 4));
    try o.go(f, .{ rows, hy, 1 }, 128, 0, null, &a);
    return true;
}

/// tf_dsv41_glue_v1.rms: native exact IEEE-754 FP64 RMSNorm (bf16 X, f32 W -> bf16 OUT).
pub fn replayRms(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const f = o.f.native_ops.rms orelse return error.Unsupported;
    const c: Call = .{
        .args = args,
        .kwargs = kwargs,
        .names = &.{ "x", "x_rs", "w", "out", "o_rs", "K", "inv_k", "eps" },
    };
    const x = try c.tensor(0);
    const w = try c.tensor(2);
    const out = try c.tensor(3);
    if (x.dtype != .bf16 or w.dtype != .f32 or out.dtype != .bf16) return error.WrongArgument;
    const rows = try dim(x, 0);
    if (try dim(out, 0) != rows) return error.WrongArgument;
    const k = try c.int(5);
    if (k <= 0) return error.WrongArgument;
    if (rows == 0) return true;
    var a: cuda.Args = .{};
    a.add(x.ptr);
    a.add(try c.int(1));
    a.add(w.ptr);
    a.add(out.ptr);
    a.add(try c.int(4));
    a.add(@as(i32, @intCast(k)));
    a.add(try c.float(6));
    a.add(try c.float(7));
    try o.go(f, .{ rows, 1, 1 }, 256, 0, null, &a);
    return true;
}

/// tf_dsv41_glue_v1.plain: native exact IEEE-754 FP64 projection (bf16 X, f32 W -> bf16 or f64 OUT).
pub fn replayPlain(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const f = o.f.native_ops.plain orelse return error.Unsupported;
    const c: Call = .{
        .args = args,
        .kwargs = kwargs,
        .names = &.{ "x", "x_rs", "w", "w_rs", "out", "K", "N", "bf16" },
    };
    const x = try c.tensor(0);
    const w = try c.tensor(2);
    const out = try c.tensor(4);
    const bf16_out = try c.boolean(7, false);
    const want_dt: DType = if (bf16_out) .bf16 else .f64;
    if (x.dtype != .bf16 or w.dtype != .f32 or out.dtype != want_dt) return error.WrongArgument;
    const rows = try dim(x, 0);
    if (try dim(out, 0) != rows) return error.WrongArgument;
    const k = try c.int(5);
    const n = try c.int(6);
    if (k <= 0 or n <= 0) return error.WrongArgument;
    if (rows == 0) return true;
    var a: cuda.Args = .{};
    a.add(x.ptr);
    a.add(try c.int(1));
    a.add(w.ptr);
    a.add(try c.int(3));
    a.add(out.ptr);
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intFromBool(bf16_out)));
    try o.go(f, .{ rows, @intCast(n), 1 }, 256, 0, null, &a);
    return true;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% 0x7fff +% lsb) >> 16);
}

/// Exact host mirror of `dsv41_native_rope` over interleaved pairs `[nope .. nope + 2*half)`.
pub fn refRope(
    x: []const u16,
    out: []u16,
    cs: []const f32,
    pos: []const i64,
    heads: usize,
    dim_w: usize,
    nope: usize,
    half: usize,
    copy_nope: bool,
) void {
    const cs_rs = 2 * half;
    for (pos, 0..) |p, r| {
        if (p < 0) continue;
        const pu: usize = @intCast(p);
        for (0..heads) |h| {
            const base = (r * heads + h) * dim_w;
            if (copy_nope) @memcpy(out[base .. base + nope], x[base .. base + nope]);
            for (0..half) |pair| {
                const even = bf16ToF32(x[base + nope + 2 * pair]);
                const odd = bf16ToF32(x[base + nope + 2 * pair + 1]);
                const c = cs[pu * cs_rs + pair];
                const s = cs[pu * cs_rs + half + pair];
                // Uncontracted IEEE-754 matching dsv41_native_rope and attn_split.cuh (--fmad=false).
                out[base + nope + 2 * pair] = f32ToBf16Rne(even * c - odd * s);
                out[base + nope + 2 * pair + 1] = f32ToBf16Rne(odd * c + even * s);
            }
        }
    }
}

/// Exact host mirror of the 256-lane strided + 5-step warp-XOR + 8-warp binary tree FP64 reduction.
fn reduce256Tree(lanes: [256]f64) f64 {
    var ws: [8]f64 = undefined;
    for (0..8) |w| {
        var tmp: [32]f64 = lanes[w * 32 ..][0..32].*;
        inline for (.{ 16, 8, 4, 2, 1 }) |off| {
            var next: [32]f64 = undefined;
            for (0..32) |l| next[l] = tmp[l] + tmp[l ^ off];
            tmp = next;
        }
        ws[w] = tmp[0];
    }
    const s01 = ws[0] + ws[1];
    const s23 = ws[2] + ws[3];
    const s45 = ws[4] + ws[5];
    const s67 = ws[6] + ws[7];
    return (s01 + s23) + (s45 + s67);
}

/// Exact host mirror of `dsv41_native_rms` (256-lane tree FP64 sqrt + div, round-to-nearest-even BF16).
pub fn refRms(x: []const u16, w: []const f32, out: []u16, k: usize, eps: f64) void {
    const rows = x.len / k;
    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    for (0..rows) |r| {
        var lanes: [256]f64 = @splat(0.0);
        for (0..256) |tid| {
            var acc: f64 = 0.0;
            var j: usize = tid;
            while (j < k) : (j += 256) {
                const v: f64 = bf16ToF32(x[r * k + j]);
                acc += v * v;
            }
            lanes[tid] = acc;
        }
        const ss = reduce256Tree(lanes);
        const inv = 1.0 / @sqrt(ss * inv_k + eps);
        for (0..k) |j| {
            const v: f64 = bf16ToF32(x[r * k + j]);
            const y: f32 = @floatCast(v * inv * @as(f64, w[j]));
            out[r * k + j] = f32ToBf16Rne(y);
        }
    }
}

/// Exact host mirror of `dsv41_native_plain` (256-lane strided + warp-XOR + 8-warp tree FP64 accumulation).
pub fn refPlain(x: []const u16, w: []const f32, out_f64: []f64, rows: usize, k: usize, n: usize) void {
    for (0..rows) |r| {
        for (0..n) |col| {
            var lanes: [256]f64 = @splat(0.0);
            for (0..256) |tid| {
                var acc: f64 = 0.0;
                var j: usize = tid;
                while (j < k) : (j += 256) {
                    acc += @as(f64, bf16ToF32(x[r * k + j])) * @as(f64, w[col * k + j]);
                }
                lanes[tid] = acc;
            }
            out_f64[r * n + col] = reduce256Tree(lanes);
        }
    }
}

test "native_ops host mirrors: exact IEEE-754 RoPE, RMSNorm, and FP64 plain dot across K=2,256,512,7168" {
    const t = std.testing;
    // RoPE: 90-degree rotation swaps (even, odd) -> (-odd, even), keeps NoPE, in-place safe, skips pos < 0.
    const x_rope = [_]u16{ f32ToBf16Rne(7.0), f32ToBf16Rne(9.0), f32ToBf16Rne(3.0), f32ToBf16Rne(4.0) };
    var out_rope = [_]u16{ 0, 0, 0, 0 };
    const cs = [_]f32{ 0.0, 1.0 }; // half=1: cos=0, sin=1
    refRope(&x_rope, &out_rope, &cs, &.{0}, 1, 4, 2, 1, true);
    try t.expectEqual(x_rope[0], out_rope[0]);
    try t.expectEqual(x_rope[1], out_rope[1]);
    try t.expectEqual(f32ToBf16Rne(-4.0), out_rope[2]);
    try t.expectEqual(f32ToBf16Rne(3.0), out_rope[3]);
    var inplace_rope = x_rope;
    refRope(&inplace_rope, &inplace_rope, &cs, &.{0}, 1, 4, 2, 1, false);
    try t.expectEqualSlices(u16, &out_rope, &inplace_rope);
    var skip_out = [_]u16{ 11, 22, 33, 44 };
    refRope(&x_rope, &skip_out, &cs, &.{-1}, 1, 4, 2, 1, true);
    try t.expectEqualSlices(u16, &.{ 11, 22, 33, 44 }, &skip_out);
    // Uncontracted IEEE-754 RoPE catches FMA contraction: e=0x3f8b, o=0x3fa5, cos/sin(0.7) -> 0x390c vs FMA 0x390d.
    const x_fma = [_]u16{ 0x3f8b, 0x3fa5 };
    var out_fma = [_]u16{ 0, 0 };
    const cs_fma = [_]f32{ @bitCast(@as(u32, 0x3f43ccb3)), @bitCast(@as(u32, 0x3f24eb73)) };
    refRope(&x_fma, &out_fma, &cs_fma, &.{0}, 1, 2, 0, 1, false);
    const fma_wrong = f32ToBf16Rne(@mulAdd(f32, bf16ToF32(x_fma[0]), cs_fma[0], -(bf16ToF32(x_fma[1]) * cs_fma[1])));
    try t.expectEqual(@as(u16, 0x390c), out_fma[0]);
    try t.expectEqual(@as(u16, 0x390d), fma_wrong);
    try t.expect(out_fma[0] != fma_wrong);

    // RMSNorm K=2: [3, 4] -> mean_sq = 12.5, inv = 1/sqrt(12.5 + 1e-6), weighted by [2, 0.5].
    const x_rms = [_]u16{ f32ToBf16Rne(3.0), f32ToBf16Rne(4.0) };
    const w_rms = [_]f32{ 2.0, 0.5 };
    var out_rms: [2]u16 = undefined;
    refRms(&x_rms, &w_rms, &out_rms, 2, 1e-6);
    const inv = 1.0 / @sqrt(12.5 + 1e-6);
    try t.expectEqual(f32ToBf16Rne(@floatCast(3.0 * inv * 2.0)), out_rms[0]);
    try t.expectEqual(f32ToBf16Rne(@floatCast(4.0 * inv * 0.5)), out_rms[1]);

    // Plain FP64 K=2: exact sum across cancellation values.
    const x_p = [_]u16{ f32ToBf16Rne(1.5), f32ToBf16Rne(-2.0) };
    const w_p = [_]f32{ 4.0, 3.0, -2.0, 5.0 };
    var out_p: [2]f64 = undefined;
    refPlain(&x_p, &w_p, &out_p, 1, 2, 2);
    try t.expectEqual(@as(f64, 0.0), out_p[0]);
    try t.expectEqual(@as(f64, -13.0), out_p[1]);

    // Multi-warp K=256, 512, 7168 coverage matching dsv41_native_rms / dsv41_native_plain tree order.
    for ([_]usize{ 256, 512, 7168 }) |k_dim| {
        const x_big = try t.allocator.alloc(u16, k_dim);
        defer t.allocator.free(x_big);
        const w_big = try t.allocator.alloc(f32, k_dim);
        defer t.allocator.free(w_big);
        const y_big = try t.allocator.alloc(u16, k_dim);
        defer t.allocator.free(y_big);
        for (0..k_dim) |j| {
            const sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
            x_big[j] = f32ToBf16Rne(sign * 2.0);
            w_big[j] = if ((j & 1) == 0) 1.5 else 0.5;
        }
        refRms(x_big, w_big, y_big, k_dim, 1e-6);
        const inv_big = 1.0 / @sqrt(4.0 + 1e-6);
        try t.expectEqual(f32ToBf16Rne(@floatCast(2.0 * inv_big * 1.5)), y_big[0]);
        try t.expectEqual(f32ToBf16Rne(@floatCast(-2.0 * inv_big * 0.5)), y_big[k_dim - 1]);
        var dot_out: [1]f64 = undefined;
        refPlain(x_big, w_big, &dot_out, 1, k_dim, 1);
        // Each pair contributes (+2 * 1.5) + (-2 * 0.5) = +2.0, so total = k_dim.
        try t.expectEqual(@as(f64, @floatFromInt(k_dim)), dot_out[0]);
    }
}

test "native_ops missingInAot and replay launch geometry / refusal guards" {
    const t = std.testing;
    const abi = cuda.abi;
    const empty_aot: cuda.aot.Set = .{ .parsed = undefined, .variants = &.{}, .gpa = t.allocator };
    try t.expect(missingInAot(&empty_aot));

    const Fake = struct {
        var calls: usize = 0;
        var gx: u32 = 0;
        var gy: u32 = 0;
        var bx: u32 = 0;
        fn launch(_: abi.Function, x: u32, y: u32, _: u32, tx: u32, _: u32, _: u32, _: u32, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            gx = x;
            gy = y;
            bx = tx;
            return abi.success;
        }
    };
    var driver: cuda.Driver = .{ .lib = undefined, .api = undefined };
    driver.api.cuLaunchKernel = Fake.launch;
    var f: ops.Functions = undefined;
    f.native_ops = .{
        .rope = .{ .d = &driver, .handle = @ptrFromInt(1) },
        .rms = .{ .d = &driver, .handle = @ptrFromInt(2) },
        .plain = .{ .d = &driver, .handle = @ptrFromInt(3) },
    };
    try t.expect(f.native_ops.available());
    const o: ops.Ops = .{ .f = &f, .s = .{ .d = &driver, .handle = null } };
    const s2 = [_]i64{ 4, 512 };
    const s1 = [_]i64{4};
    const s3 = [_]i64{ 4, 32, 512 };
    const tb: Tensor = .{ .ptr = 0x1000, .dtype = .bf16, .shape = &s2, .stride = &.{ 512, 1 } };
    const tf: Tensor = .{ .ptr = 0x2000, .dtype = .f32, .shape = &s2, .stride = &.{ 512, 1 } };
    const td: Tensor = .{ .ptr = 0x3000, .dtype = .f64, .shape = &.{ 4, 32 }, .stride = &.{ 32, 1 } };
    const tp: Tensor = .{ .ptr = 0x4000, .dtype = .i64, .shape = &s1, .stride = &.{1} };
    const tq: Tensor = .{ .ptr = 0x5000, .dtype = .bf16, .shape = &s3, .stride = &.{ 32 * 512, 512, 1 } };

    Fake.calls = 0;
    try t.expect(try replayRope(o, &.{ .{ .tensor = tq }, .{ .int = 32 * 512 }, .{ .int = 512 }, .{ .tensor = tq }, .{ .int = 32 * 512 }, .{ .int = 512 }, .{ .tensor = tf }, .{ .int = 64 }, .{ .tensor = tp }, .{ .int = 32 }, .{ .int = 448 }, .{ .int = 32 }, .{ .boolean = false } }, &.{}));
    try t.expectEqual(@as(usize, 1), Fake.calls);
    try t.expectEqual(@as(u32, 4), Fake.gx);
    try t.expectEqual(@as(u32, 8), Fake.gy);
    try t.expectEqual(@as(u32, 128), Fake.bx);

    try t.expect(try replayRms(o, &.{ .{ .tensor = tb }, .{ .int = 512 }, .{ .tensor = tf }, .{ .tensor = tb }, .{ .int = 512 }, .{ .int = 512 }, .{ .float = 1.0 / 512.0 }, .{ .float = 1e-6 } }, &.{}));
    try t.expectEqual(@as(usize, 2), Fake.calls);
    try t.expectEqual(@as(u32, 256), Fake.bx);

    try t.expect(try replayPlain(o, &.{ .{ .tensor = tb }, .{ .int = 512 }, .{ .tensor = tf }, .{ .int = 512 }, .{ .tensor = td }, .{ .int = 512 }, .{ .int = 32 }, .{ .boolean = false } }, &.{}));
    try t.expectEqual(@as(usize, 3), Fake.calls);
    try t.expectEqual(@as(u32, 32), Fake.gy);
    try t.expectEqual(@as(u32, 256), Fake.bx);

    // Wrong output dtype for plain (f64 when bf16=true) must refuse without launching.
    try t.expectError(error.WrongArgument, replayPlain(o, &.{ .{ .tensor = tb }, .{ .int = 512 }, .{ .tensor = tf }, .{ .int = 512 }, .{ .tensor = td }, .{ .int = 512 }, .{ .int = 32 }, .{ .boolean = true } }, &.{}));
    try t.expectEqual(@as(usize, 3), Fake.calls);
}
