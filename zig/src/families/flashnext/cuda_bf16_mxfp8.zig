//! On-the-fly BF16 -> OCP MXFP8 (E4M3 + UE8M0 group-32) dense projection quantization (THOR-OPT-IN / ACCURACY-PARITY).
//! Gated behind `TF_THOR_DENSE_MXFP8=1` (linear_attn/self_attn/shared_expert) and `TF_THOR_HC_MXFP8=1` (decoder HC down/up).
//! Default OFF (0) preserves exact checkpoint BF16 bits.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const projection = @import("cuda_projection.zig");
const f32ToE4m3 = @import("cuda_bf16_mtp_experts.zig").f32ToE4m3;

const grp = cuda.mxfp8.group; // 32
var logged_dense = std.atomic.Value(bool).init(false);
var logged_hc = std.atomic.Value(bool).init(false);

fn flag(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn denseEnabled() bool {
    return flag("TF_THOR_DENSE_MXFP8");
}

pub fn hcEnabled() bool {
    return flag("TF_THOR_HC_MXFP8");
}

/// MTP draft-only dense/mixer MXFP8 (fc_embedding, fc_hidden, mtp.hyper_connection_mixer): default on when
/// TF_THOR_DENSE_MXFP8=1 (100% target-lossless), kill switch TF_THOR_MTP_MXFP8=0.
pub fn mtpMxfp8Enabled() bool {
    if (!denseEnabled()) return false;
    const raw = std.c.getenv("TF_THOR_MTP_MXFP8") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

/// True for NVIDIA FP4-Local's exact MXFP8 dense projection set (excludes lm_head, embed, ple, norms, routers).
pub fn isDenseTarget(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".linear_attn") != null or
        std.mem.indexOf(u8, name, ".self_attn") != null or
        std.mem.indexOf(u8, name, ".mlp.shared_expert") != null;
}

pub fn isMtpDenseTarget(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mtp.fc_embedding") != null or
        std.mem.indexOf(u8, name, ".mtp.fc_hidden") != null;
}

/// True for decoder hyper-connection projections (excludes final hyper_connection_mixer before lm_head).
pub fn isHcTarget(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "_hyper_connection.input_mix_weight_") != null or
        std.mem.indexOf(u8, name, "_hyper_connection.block_inject_weight") != null;
}

pub fn shouldQuantizeDense(prefix: []const u8) bool {
    return (denseEnabled() and isDenseTarget(prefix)) or (mtpMxfp8Enabled() and isMtpDenseTarget(prefix));
}

fn bf16ToF32(bytes: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
}

/// Quantize one 32-element BF16 group (64 bytes) to E4M3 codes [32] and one UE8M0 scale byte in [10, 134].
/// Uses exact non-clipping power-of-two scale 2^e >= max_abs / 448 (matching NVIDIA ModelOpt MXFP8 gs=32).
pub fn quantizeGroup32(src_bf16: []const u8, codes: []u8) u8 {
    std.debug.assert(src_bf16.len == grp * 2 and codes.len == grp);
    var vals: [grp]f32 = undefined;
    var max_abs: f32 = 0;
    for (0..grp) |i| {
        const v = bf16ToF32(src_bf16, i);
        vals[i] = v;
        const a = @abs(v);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0 or !std.math.isFinite(max_abs)) {
        @memset(codes, 0);
        return 127; // 2^0 = 1.0 (stays inside thor_lane fast path [10, 134])
    }
    const q: f32 = max_abs / 448.0;
    const min_norm: f32 = @bitCast(@as(u32, 10) << 23); // 2^(10 - 127)
    var eb: i32 = 10;
    if (q > min_norm) {
        const u: u32 = @bitCast(q);
        eb = @as(i32, @intCast((u >> 23) & 0xff));
        if ((u & 0x7fffff) != 0) eb += 1;
    }
    // Keep within [10, 134] so both 2^e and 2^-e are normal f32 AND every matrix passes thor_lane.prepare (3..134) fast path.
    const sc: u8 = @intCast(std.math.clamp(eb, 10, 134));
    const inv: f32 = @bitCast(@as(u32, @intCast(254 - @as(u32, sc))) << 23); // exact 2^(-e)
    for (0..grp) |i| codes[i] = f32ToE4m3(vals[i] * inv);
    return sc;
}

const Work = struct {
    src: []const u8,
    codes: []u8,
    scales: []u8,
    k: usize,
    r0: usize,
    r1: usize,

    fn run(w: *const Work) void {
        const ng = w.k / grp;
        for (w.r0..w.r1) |r| {
            const row_src = w.src[r * w.k * 2 ..][0 .. w.k * 2];
            const row_codes = w.codes[r * w.k ..][0..w.k];
            const row_scales = w.scales[r * ng ..][0..ng];
            for (0..ng) |g| {
                row_scales[g] = quantizeGroup32(row_src[g * grp * 2 ..][0 .. grp * 2], row_codes[g * grp ..][0..grp]);
            }
        }
    }
};

/// Quantize BF16 [n, k] matrix (k multiple of 64) on up to 8 threads into E4M3 codes [n, k] + UE8M0 scales [n, k/32].
pub fn quantizeMatrix(src_bf16: []const u8, n: usize, k: usize, codes: []u8, scales: []u8) void {
    std.debug.assert(k % 64 == 0 and src_bf16.len == n * k * 2 and codes.len == n * k and scales.len == n * (k / grp));
    const n_threads: usize = if (n * k >= 262_144) @min(@as(usize, 8), n) else 1;
    if (n_threads <= 1) {
        const w: Work = .{ .src = src_bf16, .codes = codes, .scales = scales, .k = k, .r0 = 0, .r1 = n };
        w.run();
        return;
    }
    const per = (n + n_threads - 1) / n_threads;
    var works: [8]Work = undefined;
    var handles: [8]?std.Thread = @splat(null);
    for (0..n_threads) |t| {
        const r0 = @min(n, t * per);
        const r1 = @min(n, (t + 1) * per);
        works[t] = .{ .src = src_bf16, .codes = codes, .scales = scales, .k = k, .r0 = r0, .r1 = r1 };
        handles[t] = if (r0 < r1) (std.Thread.spawn(.{}, Work.run, .{&works[t]}) catch blk: {
            works[t].run();
            break :blk null;
        }) else null;
    }
    for (handles[0..n_threads]) |h| if (h) |th| th.join();
}

/// Upload BF16 tensor as MXFP8 when `quantize` is true, else exact BF16 dense projection.
pub fn uploadOrDense(a: std.mem.Allocator, d: *const cuda.Driver, t: core.safetensors.Tensor, quantize: bool, is_hc: bool) !projection.Projection {
    return if (quantize) uploadAsMxfp8(a, d, t, is_hc) else projection.dense(a, d, t);
}

/// Quantize a BF16 tensor on host to OCP MXFP8 gs=32 and upload via `projection.mxfp8`.
pub fn uploadAsMxfp8(a: std.mem.Allocator, d: *const cuda.Driver, t: core.safetensors.Tensor, is_hc: bool) !projection.Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    if (is_hc) {
        if (!logged_hc.swap(true, .acq_rel)) std.log.info("flashnext(thor): TF_THOR_HC_MXFP8=1 quantizing decoder HC BF16 projections to OCP MXFP8 gs=32 on load", .{});
    } else {
        if (!logged_dense.swap(true, .acq_rel)) std.log.info("flashnext(thor): TF_THOR_DENSE_MXFP8=1 quantizing dense BF16 projections (linear_attn/self_attn/shared_expert) to OCP MXFP8 gs=32 on load", .{});
    }
    const codes = try a.alloc(u8, count);
    defer a.free(codes);
    const scales = try a.alloc(u8, count / grp);
    defer a.free(scales);
    quantizeMatrix(t.bytes, n, k, codes, scales);
    return projection.mxfp8(
        a,
        d,
        .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = codes },
        .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / grp, 1, 1, 1 }, .bytes = scales },
    );
}

test "quantizeMatrix OCP MXFP8 gs=32 matches FP64 dequantization within E4M3 error bound with zero clipping" {
    const a = std.testing.allocator;
    const n: usize = 64;
    const k: usize = 128;
    const src = try a.alloc(u16, n * k);
    defer a.free(src);
    var prng = std.Random.DefaultPrng.init(20261204);
    for (src, 0..) |*x, i| {
        const raw: f32 = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -2000, 2000))) * 0.0004;
        // Inject sparse transformer-like outliers and exact-zero groups
        const v: f32 = if (i / 32 == 5) 0.0 else if (i % 97 == 0) raw * 12.0 else raw;
        x.* = core.bf16_round.bits(v);
    }
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    const scales = try a.alloc(u8, n * (k / grp));
    defer a.free(scales);
    quantizeMatrix(std.mem.sliceAsBytes(src), n, k, codes, scales);

    var sq_err: f64 = 0;
    var sq_ref: f64 = 0;
    var max_rel: f64 = 0;
    for (0..n) |r| for (0..k / grp) |g| {
        const sc = scales[r * (k / grp) + g];
        try std.testing.expect(sc >= 10 and sc <= 134);
        const s_f64 = std.math.ldexp(@as(f64, 1.0), @as(i32, sc) - 127);
        for (0..grp) |j| {
            const idx = r * k + g * grp + j;
            const c = codes[idx];
            try std.testing.expect((c & 0x7f) != 0x7f); // never NaN
            const orig: f64 = @as(f32, @bitCast(@as(u32, src[idx]) << 16));
            const deq: f64 = core.quant.fp8.e4m3(c) * s_f64;
            const err = @abs(orig - deq);
            sq_err += err * err;
            sq_ref += orig * orig;
            if (@abs(orig) > 0.1) max_rel = @max(max_rel, err / @abs(orig));
        }
    };
    const rel_rms = @sqrt(sq_err / sq_ref);
    try std.testing.expect(rel_rms < 0.032);
    try std.testing.expect(max_rel < 0.07);
}
