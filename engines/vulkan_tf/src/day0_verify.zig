//! Strict 0-ULP GPU verification and Vulkan timestamp-query A-B-B-A benchmarking (<= 4 MiB scratch budget).
const std = @import("std");
const cg = @import("day0_codegen.zig");
const gpu = @import("gpu.zig");
const Allocator = std.mem.Allocator;

/// Hard scratch budget (4 MiB) so idle kernel verification never spikes VRAM or stalls live requests.
pub const max_verify_scratch_bytes: usize = 4 * 1024 * 1024;
pub const tail_sentinel_byte: u8 = 0xa5;

pub const VerifyOutcome = struct {
    passed_exact: bool = false,
    bit_exact: bool = false,
    sentinel_intact: bool = true,
    max_ulp_err: u32 = 0,
    max_abs_err: f32 = 0.0,
    base_us: f64 = 0.0,
    cand_us: f64 = 0.0,
    gain_pct: f64 = 0.0,
    noisy: bool = false,
    scratch_bytes: usize = 0,
};

pub const AbbaResult = struct {
    base_us: f64,
    cand_us: f64,
    gain_pct: f64,
    noisy: bool,
};

/// Caps matrix row count `n` so `n * row_bytes + fixed_overhead <= max_verify_scratch_bytes` (4 MiB).
pub fn capRowsForBudget(raw_n: u32, row_bytes: usize, fixed_overhead: usize) u32 {
    const target = @max(raw_n, 16);
    if (row_bytes == 0 or fixed_overhead >= max_verify_scratch_bytes) return 16;
    const avail = max_verify_scratch_bytes - fixed_overhead;
    if (@as(usize, target) * row_bytes <= avail) return target;
    const fit: u32 = @intCast(@max(@as(usize, 16), avail / row_bytes));
    return @max(@as(u32, 16), (fit / 16) * 16);
}

/// Converts IEEE F32 to BF16 using round-to-nearest-even with NaN quiet-bit preservation.
pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
    const round: u32 = 0x7FFF + ((u >> 16) & 1);
    return @truncate((u +% round) >> 16);
}

/// Converts BF16 bits to F32 exactly.
pub fn bf16ToF32(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

fn ordered16(bits: u16) i32 {
    return if ((bits & 0x8000) != 0)
        -@as(i32, bits & 0x7FFF)
    else
        @as(i32, bits & 0x7FFF);
}

fn isNanBf16(bits: u16) bool {
    return (bits & 0x7FFF) > 0x7F80;
}

fn isNanF16(bits: u16) bool {
    return (bits & 0x7FFF) > 0x7C00;
}

fn hasAnyNan(buf: []const u8, dtype: cg.FloatDType) bool {
    if ((buf.len & 1) != 0) return true;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const bits = std.mem.readInt(u16, buf[i..][0..2], .little);
        const nan = switch (dtype) {
            .bf16 => isNanBf16(bits),
            .f16 => isNanF16(bits),
        };
        if (nan) return true;
    }
    return false;
}

/// Computes exact maximum ULP distance between two BF16 buffers (any NaN mismatch returns maxInt(u32)).
pub fn maxUlpDiffBf16(ref: []const u8, cand: []const u8) u32 {
    if (ref.len != cand.len or (ref.len & 1) != 0) return std.math.maxInt(u32);
    var max_ulp: u32 = 0;
    var i: usize = 0;
    while (i < ref.len) : (i += 2) {
        const a = std.mem.readInt(u16, ref[i..][0..2], .little);
        const b = std.mem.readInt(u16, cand[i..][0..2], .little);
        if (a == b) continue;
        if (isNanBf16(a) or isNanBf16(b)) return std.math.maxInt(u32);
        const diff: u32 = @intCast(@abs(ordered16(a) - ordered16(b)));
        if (diff > max_ulp) max_ulp = diff;
    }
    return max_ulp;
}

/// Computes exact maximum ULP distance between two FP16 buffers (any NaN mismatch returns maxInt(u32)).
pub fn maxUlpDiffF16(ref: []const u8, cand: []const u8) u32 {
    if (ref.len != cand.len or (ref.len & 1) != 0) return std.math.maxInt(u32);
    var max_ulp: u32 = 0;
    var i: usize = 0;
    while (i < ref.len) : (i += 2) {
        const a = std.mem.readInt(u16, ref[i..][0..2], .little);
        const b = std.mem.readInt(u16, cand[i..][0..2], .little);
        if (a == b) continue;
        if (isNanF16(a) or isNanF16(b)) return std.math.maxInt(u32);
        const diff: u32 = @intCast(@abs(ordered16(a) - ordered16(b)));
        if (diff > max_ulp) max_ulp = diff;
    }
    return max_ulp;
}

/// Computes maximum absolute float difference between two BF16 or FP16 byte slices.
pub fn maxAbsDiff(ref: []const u8, cand: []const u8, dtype: cg.FloatDType) f32 {
    if (ref.len != cand.len or (ref.len & 1) != 0) return std.math.inf(f32);
    var max_err: f32 = 0.0;
    var i: usize = 0;
    while (i < ref.len) : (i += 2) {
        const a_bits = std.mem.readInt(u16, ref[i..][0..2], .little);
        const b_bits = std.mem.readInt(u16, cand[i..][0..2], .little);
        if (a_bits == b_bits) continue;
        const af: f32 = switch (dtype) {
            .bf16 => bf16ToF32(a_bits),
            .f16 => @floatCast(@as(f16, @bitCast(a_bits))),
        };
        const bf: f32 = switch (dtype) {
            .bf16 => bf16ToF32(b_bits),
            .f16 => @floatCast(@as(f16, @bitCast(b_bits))),
        };
        if (!std.math.isFinite(af) or !std.math.isFinite(bf)) return std.math.inf(f32);
        const d = @abs(af - bf);
        if (d > max_err) max_err = d;
    }
    return max_err;
}

/// Verifies strict 0-ULP byte-for-byte equality and checks that tail sentinel bytes were untouched.
pub fn verifyOutputBuffers(
    ref: []const u8,
    cand: []const u8,
    dtype: cg.FloatDType,
    tail_region: []const u8,
) VerifyOutcome {
    for (tail_region) |byte| {
        if (byte != tail_sentinel_byte) {
            return .{
                .passed_exact = false,
                .bit_exact = false,
                .sentinel_intact = false,
                .max_ulp_err = std.math.maxInt(u32),
                .max_abs_err = std.math.inf(f32),
            };
        }
    }
    if (hasAnyNan(ref, dtype) or hasAnyNan(cand, dtype)) {
        return .{
            .passed_exact = false,
            .bit_exact = false,
            .sentinel_intact = true,
            .max_ulp_err = std.math.maxInt(u32),
            .max_abs_err = std.math.inf(f32),
        };
    }
    if (std.mem.eql(u8, ref, cand)) {
        return .{ .passed_exact = true, .bit_exact = true, .sentinel_intact = true };
    }
    const ulp = switch (dtype) {
        .bf16 => maxUlpDiffBf16(ref, cand),
        .f16 => maxUlpDiffF16(ref, cand),
    };
    const abs_err = maxAbsDiff(ref, cand, dtype);
    return .{
        .passed_exact = false,
        .bit_exact = false,
        .sentinel_intact = true,
        .max_ulp_err = @max(ulp, 1),
        .max_abs_err = abs_err,
    };
}

/// Drift-cancelling A-B-B-A benchmark analyzer with 25% replicate-spread noise rejection.
pub fn abbaAnalyze(a1_us: f64, b1_us: f64, b2_us: f64, a2_us: f64) AbbaResult {
    const base_us = 0.5 * (a1_us + a2_us);
    const cand_us = 0.5 * (b1_us + b2_us);
    if (!(base_us > 0.0) or !(cand_us > 0.0) or !std.math.isFinite(base_us) or !std.math.isFinite(cand_us)) {
        return .{ .base_us = 0.0, .cand_us = 0.0, .gain_pct = 0.0, .noisy = true };
    }
    const a_spread = @abs(a1_us - a2_us) / base_us;
    const b_spread = @abs(b1_us - b2_us) / cand_us;
    const noisy = (a_spread > 0.25) or (b_spread > 0.25);
    const gain_pct = (base_us - cand_us) / base_us * 100.0;
    return .{ .base_us = base_us, .cand_us = cand_us, .gain_pct = gain_pct, .noisy = noisy };
}

/// Deterministically fills a BF16 or FP16 buffer with finite values in [-1.5, 1.5] including negative zeros.
pub fn fillDeterministicFloat(dst: []u8, dtype: cg.FloatDType, seed: u64) void {
    var s = seed;
    var i: usize = 0;
    while (i + 2 <= dst.len) : (i += 2) {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const r: i32 = @as(i32, @intCast((s >> 40) & 0x3FF)) - 512;
        const val: f32 = @as(f32, @floatFromInt(r)) * 0.0025;
        const bits: u16 = switch (dtype) {
            .bf16 => f32ToBf16(val),
            .f16 => @bitCast(@as(f16, @floatCast(val))),
        };
        std.mem.writeInt(u16, dst[i..][0..2], bits, .little);
    }
}

/// Pure-Zig CPU reference for NaN-proof clamped softcap `cap * tanh(clamp(x / cap, -15, 15))`.
pub fn cpuRefSoftcap(x: f32, cap: f32) f32 {
    if (!(cap > 0.0)) return x;
    const scaled = std.math.clamp(x / cap, -15.0, 15.0);
    return cap * std.math.tanh(scaled);
}

/// Pure-Zig CPU reference BF16 GEMV matching the GPU F32-accumulate + BF16-RNE store contract.
pub fn cpuRefGemvBf16(x: []const u8, w: []const u8, bias: ?[]const u8, out: []u8, n: usize, k: usize) void {
    for (0..n) |r| {
        var acc: f32 = 0.0;
        for (0..k) |j| {
            const xv = bf16ToF32(std.mem.readInt(u16, x[j * 2 ..][0..2], .little));
            const wv = bf16ToF32(std.mem.readInt(u16, w[(r * k + j) * 2 ..][0..2], .little));
            acc = @mulAdd(f32, xv, wv, acc);
        }
        if (bias) |b| acc += bf16ToF32(std.mem.readInt(u16, b[r * 2 ..][0..2], .little));
        std.mem.writeInt(u16, out[r * 2 ..][0..2], f32ToBf16(acc), .little);
    }
}

/// Runs live Vulkan GPU 0-ULP verification + A-B-B-A timestamp-query benchmark within <= 4 MiB scratch.
pub fn verifyOnGpu(
    a: Allocator,
    ctx: *gpu.Context,
    raw_key: cg.KernelKey,
    ref_pipe: gpu.Pipeline,
    cand_pipe: gpu.Pipeline,
    base_g: cg.Day0Genome,
    cand_g: cg.Day0Genome,
) !VerifyOutcome {
    _ = a;
    const key = raw_key.canonical();
    return switch (key.kind) {
        .day0_gemv => verifyGemvGpu(ctx, key, ref_pipe, cand_pipe, base_g, cand_g),
        .day0_qmv => if (key.quant_fmt == .mlx_affine)
            verifyQmvMlxGpu(ctx, key, ref_pipe, cand_pipe, base_g, cand_g)
        else
            .{ .passed_exact = false, .bit_exact = false },
        .day0_add_norm => verifyAddNormGpu(ctx, key, ref_pipe, cand_pipe, base_g, cand_g),
        else => .{ .passed_exact = false, .bit_exact = false },
    };
}

fn timeDispatchUs(ctx: *gpu.Context, reps: u32, comptime encodeFn: anytype, env: anytype, pipe: gpu.Pipeline, g: cg.Day0Genome, out_addr: u64) !f64 {
    try ctx.waitIdle();
    const cb = ctx.beginCommandBuffer();
    cb.writeTimestamp(0);
    var enc = cb.beginCompute();
    enc.setPipeline(pipe);
    for (0..reps) |_| {
        encodeFn(&enc, env, g, out_addr);
        enc.barrier();
    }
    enc.end();
    cb.writeTimestamp(1);
    try cb.commit();
    try ctx.waitIdle();
    var ns: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ns);
    const delta_ns = ns[1] -| ns[0];
    return @as(f64, @floatFromInt(delta_ns)) / (@as(f64, @floatFromInt(@max(reps, 1))) * 1000.0);
}

fn verifyGemvGpu(
    ctx: *gpu.Context,
    key: cg.KernelKey,
    ref_pipe: gpu.Pipeline,
    cand_pipe: gpu.Pipeline,
    base_g: cg.Day0Genome,
    cand_g: cg.Day0Genome,
) !VerifyOutcome {
    const k: u32 = @min(@max(key.k, 64), 4096);
    const fixed_oh = @as(usize, k) * 2 + 4096;
    const row_bytes = @as(usize, k) * 2 + 6;
    const n = capRowsForBudget(key.n, row_bytes, fixed_oh);
    const x_bytes = @as(usize, k) * 2;
    const w_bytes = @as(usize, n) * k * 2;
    const out_bytes = @as(usize, n) * 2;
    const tail_pad: usize = 64;
    const scratch_total = x_bytes + w_bytes + out_bytes + (out_bytes + tail_pad) * 2;
    if (scratch_total > max_verify_scratch_bytes) return .{ .passed_exact = false, .scratch_bytes = scratch_total };

    const x_buf = try ctx.allocHostBuffer(x_bytes);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocHostBuffer(w_bytes);
    defer ctx.freeBuffer(w_buf);
    const b_buf = try ctx.allocHostBuffer(out_bytes);
    defer ctx.freeBuffer(b_buf);
    const r_out = try ctx.allocHostBuffer(out_bytes + tail_pad);
    defer ctx.freeBuffer(r_out);
    const c_out = try ctx.allocHostBuffer(out_bytes + tail_pad);
    defer ctx.freeBuffer(c_out);

    fillDeterministicFloat(x_buf.ptr.?[0..x_bytes], key.dtype, 0x1234_5678);
    fillDeterministicFloat(w_buf.ptr.?[0..w_bytes], key.dtype, 0x8765_4321);
    fillDeterministicFloat(b_buf.ptr.?[0..out_bytes], key.dtype, 0x2468_1357);
    @memset(r_out.ptr.?[0 .. out_bytes + tail_pad], tail_sentinel_byte);
    @memset(c_out.ptr.?[0 .. out_bytes + tail_pad], tail_sentinel_byte);
    ctx.flushMapped(x_buf, 0, x_bytes);
    ctx.flushMapped(w_buf, 0, w_bytes);
    ctx.flushMapped(b_buf, 0, out_bytes);
    ctx.flushMapped(r_out, 0, out_bytes + tail_pad);
    ctx.flushMapped(c_out, 0, out_bytes + tail_pad);

    const Env = struct { x: u64, w: u64, b: u64, n: u32, k: u32, key: cg.KernelKey };
    const env: Env = .{ .x = x_buf.gpu_addr, .w = w_buf.gpu_addr, .b = b_buf.gpu_addr, .n = n, .k = k, .key = key };
    const encode = struct {
        fn call(enc: *gpu.Encoder, e: Env, g: cg.Day0Genome, out_addr: u64) void {
            enc.setAddr(e.x, 0);
            enc.setAddr(e.w, 1);
            enc.setAddr(e.b, 2);
            enc.setAddr(out_addr, 3);
            enc.setU32Pair(e.n, e.k, 4);
            enc.setU32Pair(1, 0, 5);
            var ek = e.key;
            ek.n = e.n;
            ek.k = e.k;
            const d = cg.dispatchGeometry(ek, g, 1);
            enc.dispatchGroups(d[0], d[1], d[2]);
        }
    }.call;

    _ = try timeDispatchUs(ctx, 1, encode, env, ref_pipe, base_g, r_out.gpu_addr);
    _ = try timeDispatchUs(ctx, 1, encode, env, cand_pipe, cand_g, c_out.gpu_addr);
    ctx.invalidateMapped(r_out, 0, out_bytes + tail_pad);
    ctx.invalidateMapped(c_out, 0, out_bytes + tail_pad);

    var outcome = verifyOutputBuffers(
        r_out.ptr.?[0..out_bytes],
        c_out.ptr.?[0..out_bytes],
        key.dtype,
        c_out.ptr.?[out_bytes .. out_bytes + tail_pad],
    );
    outcome.scratch_bytes = scratch_total;
    if (!outcome.bit_exact) return outcome;

    const a1 = try timeDispatchUs(ctx, 8, encode, env, ref_pipe, base_g, r_out.gpu_addr);
    const b1 = try timeDispatchUs(ctx, 8, encode, env, cand_pipe, cand_g, c_out.gpu_addr);
    const b2 = try timeDispatchUs(ctx, 8, encode, env, cand_pipe, cand_g, c_out.gpu_addr);
    const a2 = try timeDispatchUs(ctx, 8, encode, env, ref_pipe, base_g, r_out.gpu_addr);
    const ab = abbaAnalyze(a1, b1, b2, a2);
    outcome.base_us = ab.base_us;
    outcome.cand_us = ab.cand_us;
    outcome.gain_pct = ab.gain_pct;
    outcome.noisy = ab.noisy;
    return outcome;
}

fn verifyAddNormGpu(
    ctx: *gpu.Context,
    key: cg.KernelKey,
    ref_pipe: gpu.Pipeline,
    cand_pipe: gpu.Pipeline,
    base_g: cg.Day0Genome,
    cand_g: cg.Day0Genome,
) !VerifyOutcome {
    const h: u32 = @min(@max(key.k, 64), 8192);
    const rows: u32 = 4;
    const row_bytes = @as(usize, h) * 2;
    const multi_bytes = @as(usize, rows) * row_bytes;
    const tail_pad: usize = 64;
    const scratch_total = multi_bytes * 6 + row_bytes * 2 + tail_pad * 4;
    if (scratch_total > max_verify_scratch_bytes) return .{ .passed_exact = false, .scratch_bytes = scratch_total };

    const h_buf = try ctx.allocHostBuffer(multi_bytes);
    defer ctx.freeBuffer(h_buf);
    const r_buf = try ctx.allocHostBuffer(multi_bytes);
    defer ctx.freeBuffer(r_buf);
    const w_buf = try ctx.allocHostBuffer(row_bytes);
    defer ctx.freeBuffer(w_buf);
    const b_buf = try ctx.allocHostBuffer(row_bytes);
    defer ctx.freeBuffer(b_buf);
    const rho = try ctx.allocHostBuffer(multi_bytes + tail_pad);
    defer ctx.freeBuffer(rho);
    const rxo = try ctx.allocHostBuffer(multi_bytes + tail_pad);
    defer ctx.freeBuffer(rxo);
    const cho = try ctx.allocHostBuffer(multi_bytes + tail_pad);
    defer ctx.freeBuffer(cho);
    const cxo = try ctx.allocHostBuffer(multi_bytes + tail_pad);
    defer ctx.freeBuffer(cxo);

    fillDeterministicFloat(h_buf.ptr.?[0..multi_bytes], key.dtype, 0x1010_2020);
    fillDeterministicFloat(r_buf.ptr.?[0..multi_bytes], key.dtype, 0x3030_4040);
    fillDeterministicFloat(w_buf.ptr.?[0..row_bytes], key.dtype, 0x5050_6060);
    fillDeterministicFloat(b_buf.ptr.?[0..row_bytes], key.dtype, 0x7070_8080);
    @memset(rho.ptr.?[0 .. multi_bytes + tail_pad], tail_sentinel_byte);
    @memset(rxo.ptr.?[0 .. multi_bytes + tail_pad], tail_sentinel_byte);
    @memset(cho.ptr.?[0 .. multi_bytes + tail_pad], tail_sentinel_byte);
    @memset(cxo.ptr.?[0 .. multi_bytes + tail_pad], tail_sentinel_byte);
    ctx.flushMapped(h_buf, 0, multi_bytes);
    ctx.flushMapped(r_buf, 0, multi_bytes);
    ctx.flushMapped(w_buf, 0, row_bytes);
    ctx.flushMapped(b_buf, 0, row_bytes);
    ctx.flushMapped(rho, 0, multi_bytes + tail_pad);
    ctx.flushMapped(rxo, 0, multi_bytes + tail_pad);
    ctx.flushMapped(cho, 0, multi_bytes + tail_pad);
    ctx.flushMapped(cxo, 0, multi_bytes + tail_pad);

    const Env = struct { h: u64, r: u64, w: u64, b: u64, ho: u64, hidden: u32, rows: u32 };
    const env_r: Env = .{ .h = h_buf.gpu_addr, .r = r_buf.gpu_addr, .w = w_buf.gpu_addr, .b = b_buf.gpu_addr, .ho = rho.gpu_addr, .hidden = h, .rows = rows };
    const env_c: Env = .{ .h = h_buf.gpu_addr, .r = r_buf.gpu_addr, .w = w_buf.gpu_addr, .b = b_buf.gpu_addr, .ho = cho.gpu_addr, .hidden = h, .rows = rows };
    const encode = struct {
        fn call(enc: *gpu.Encoder, e: Env, _: cg.Day0Genome, xo_addr: u64) void {
            enc.setAddr(e.h, 0);
            enc.setAddr(e.r, 1);
            enc.setAddr(e.w, 2);
            enc.setAddr(e.b, 3);
            enc.setAddr(e.ho, 4);
            enc.setAddr(xo_addr, 5);
            enc.setU32Pair(e.hidden, e.rows, 6);
            enc.setF32Pair(1e-6, 1.0, 7);
            enc.setU32Pair(1, 0, 8);
            enc.dispatchGroups(1, e.rows, 1);
        }
    }.call;

    _ = try timeDispatchUs(ctx, 1, encode, env_r, ref_pipe, base_g, rxo.gpu_addr);
    _ = try timeDispatchUs(ctx, 1, encode, env_c, cand_pipe, cand_g, cxo.gpu_addr);
    ctx.invalidateMapped(rho, 0, multi_bytes + tail_pad);
    ctx.invalidateMapped(rxo, 0, multi_bytes + tail_pad);
    ctx.invalidateMapped(cho, 0, multi_bytes + tail_pad);
    ctx.invalidateMapped(cxo, 0, multi_bytes + tail_pad);

    var o1 = verifyOutputBuffers(rho.ptr.?[0..multi_bytes], cho.ptr.?[0..multi_bytes], key.dtype, cho.ptr.?[multi_bytes .. multi_bytes + tail_pad]);
    var o2 = verifyOutputBuffers(rxo.ptr.?[0..multi_bytes], cxo.ptr.?[0..multi_bytes], key.dtype, cxo.ptr.?[multi_bytes .. multi_bytes + tail_pad]);
    o2.scratch_bytes = scratch_total;
    if (!o1.bit_exact) {
        o1.scratch_bytes = scratch_total;
        return o1;
    }
    if (!o2.bit_exact) return o2;

    const a1 = try timeDispatchUs(ctx, 8, encode, env_r, ref_pipe, base_g, rxo.gpu_addr);
    const b1 = try timeDispatchUs(ctx, 8, encode, env_c, cand_pipe, cand_g, cxo.gpu_addr);
    const b2 = try timeDispatchUs(ctx, 8, encode, env_c, cand_pipe, cand_g, cxo.gpu_addr);
    const a2 = try timeDispatchUs(ctx, 8, encode, env_r, ref_pipe, base_g, rxo.gpu_addr);
    const ab = abbaAnalyze(a1, b1, b2, a2);
    o2.base_us = ab.base_us;
    o2.cand_us = ab.cand_us;
    o2.gain_pct = ab.gain_pct;
    o2.noisy = ab.noisy;
    return o2;
}

fn verifyQmvMlxGpu(
    ctx: *gpu.Context,
    key: cg.KernelKey,
    ref_pipe: gpu.Pipeline,
    cand_pipe: gpu.Pipeline,
    base_g: cg.Day0Genome,
    cand_g: cg.Day0Genome,
) !VerifyOutcome {
    const grp: u32 = @max(@as(u32, 32), key.group);
    const k: u32 = @max(grp, (@min(@max(key.k, grp), 4096) / grp) * grp);
    const w_words: usize = (@as(usize, k) * key.bits) / 32;
    const g_cnt: usize = @as(usize, k) / grp;
    const row_bytes: usize = w_words * 4 + g_cnt * 4 + 6;
    const x_bytes: usize = @as(usize, k) * 2;
    const tail_pad: usize = 64;
    const n = capRowsForBudget(key.n, row_bytes, x_bytes + tail_pad * 2 + 4096);
    const w_bytes = @as(usize, n) * w_words * 4;
    const sb_bytes = @as(usize, n) * g_cnt * 2;
    const out_bytes = @as(usize, n) * 2;
    const scratch_total = x_bytes + w_bytes + sb_bytes * 2 + out_bytes + (out_bytes + tail_pad) * 2;
    if (scratch_total > max_verify_scratch_bytes) return .{ .passed_exact = false, .scratch_bytes = scratch_total };

    const x_buf = try ctx.allocHostBuffer(x_bytes);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocHostBuffer(w_bytes);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocHostBuffer(sb_bytes);
    defer ctx.freeBuffer(s_buf);
    const zb_buf = try ctx.allocHostBuffer(sb_bytes);
    defer ctx.freeBuffer(zb_buf);
    const b_buf = try ctx.allocHostBuffer(out_bytes);
    defer ctx.freeBuffer(b_buf);
    const r_out = try ctx.allocHostBuffer(out_bytes + tail_pad);
    defer ctx.freeBuffer(r_out);
    const c_out = try ctx.allocHostBuffer(out_bytes + tail_pad);
    defer ctx.freeBuffer(c_out);

    fillDeterministicFloat(x_buf.ptr.?[0..x_bytes], key.dtype, 0x1122_3344);
    for (0..w_bytes) |i| w_buf.ptr.?[i] = @truncate(i *% 37 +% 13);
    fillDeterministicFloat(s_buf.ptr.?[0..sb_bytes], key.dtype, 0x5566_7788);
    fillDeterministicFloat(zb_buf.ptr.?[0..sb_bytes], key.dtype, 0x99aa_bbcc);
    fillDeterministicFloat(b_buf.ptr.?[0..out_bytes], key.dtype, 0xddee_ff00);
    @memset(r_out.ptr.?[0 .. out_bytes + tail_pad], tail_sentinel_byte);
    @memset(c_out.ptr.?[0 .. out_bytes + tail_pad], tail_sentinel_byte);
    ctx.flushMapped(x_buf, 0, x_bytes);
    ctx.flushMapped(w_buf, 0, w_bytes);
    ctx.flushMapped(s_buf, 0, sb_bytes);
    ctx.flushMapped(zb_buf, 0, sb_bytes);
    ctx.flushMapped(b_buf, 0, out_bytes);
    ctx.flushMapped(r_out, 0, out_bytes + tail_pad);
    ctx.flushMapped(c_out, 0, out_bytes + tail_pad);

    const Env = struct { x: u64, w: u64, s: u64, zb: u64, b: u64, n: u32, k: u32, key: cg.KernelKey };
    const env: Env = .{ .x = x_buf.gpu_addr, .w = w_buf.gpu_addr, .s = s_buf.gpu_addr, .zb = zb_buf.gpu_addr, .b = b_buf.gpu_addr, .n = n, .k = k, .key = key };
    const encode = struct {
        fn call(enc: *gpu.Encoder, e: Env, g: cg.Day0Genome, out_addr: u64) void {
            enc.setAddr(e.x, 0);
            enc.setAddr(e.w, 1);
            enc.setAddr(e.s, 2);
            enc.setAddr(e.zb, 3);
            enc.setAddr(e.b, 4);
            enc.setAddr(out_addr, 5);
            enc.setU32Pair(e.n, e.k, 6);
            enc.setU32Pair(1, 0, 7);
            const d = cg.dispatchGeometry(.{ .kind = .day0_qmv, .k = e.k, .n = e.n, .dtype = e.key.dtype, .quant_fmt = .mlx_affine, .bits = e.key.bits, .group = e.key.group }, g, 1);
            enc.dispatchGroups(d[0], d[1], d[2]);
        }
    }.call;

    _ = try timeDispatchUs(ctx, 1, encode, env, ref_pipe, base_g, r_out.gpu_addr);
    _ = try timeDispatchUs(ctx, 1, encode, env, cand_pipe, cand_g, c_out.gpu_addr);
    ctx.invalidateMapped(r_out, 0, out_bytes + tail_pad);
    ctx.invalidateMapped(c_out, 0, out_bytes + tail_pad);

    var outcome = verifyOutputBuffers(r_out.ptr.?[0..out_bytes], c_out.ptr.?[0..out_bytes], key.dtype, c_out.ptr.?[out_bytes .. out_bytes + tail_pad]);
    outcome.scratch_bytes = scratch_total;
    if (!outcome.bit_exact) return outcome;

    const a1 = try timeDispatchUs(ctx, 8, encode, env, ref_pipe, base_g, r_out.gpu_addr);
    const b1 = try timeDispatchUs(ctx, 8, encode, env, cand_pipe, cand_g, c_out.gpu_addr);
    const b2 = try timeDispatchUs(ctx, 8, encode, env, cand_pipe, cand_g, c_out.gpu_addr);
    const a2 = try timeDispatchUs(ctx, 8, encode, env, ref_pipe, base_g, r_out.gpu_addr);
    const ab = abbaAnalyze(a1, b1, b2, a2);
    outcome.base_us = ab.base_us;
    outcome.cand_us = ab.cand_us;
    outcome.gain_pct = ab.gain_pct;
    outcome.noisy = ab.noisy;
    return outcome;
}
