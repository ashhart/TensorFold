//! bench implementation.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const samp = @import("sampler.zig");
const module_owner = @import("bench.zig");
const bf16ToF32 = module_owner.bf16ToF32;
const ceilDiv = module_owner.ceilDiv;
const f16BitsToF32 = module_owner.f16BitsToF32;
const f32ToBf16 = module_owner.f32ToBf16;
const f32ToF16Bits = module_owner.f32ToF16Bits;
const outPrint = module_owner.outPrint;
const passStr = module_owner.passStr;
const randF32 = module_owner.randF32;
pub fn benchPrefillQ4(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_q4_opt: ?gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
    const spv_gq4 = try kmath.buildGemmQ4(a, 64, true);
    defer a.free(spv_gq4);
    const p_gemm_q4 = try ctx.createPipeline(spv_gq4, "gemm_q4", true);
    defer ctx.destroyPipeline(p_gemm_q4);
    var rng = samp.Rng.init(0x9494_0064);
    const gs: usize = 64;
    const groups = k / gs;
    const k_words = k / 8;
    const x_host = try a.alloc(f32, @as(usize, m) * k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = randF32(&rng, -0.5, 0.5);
    const w_host = try a.alloc(u32, @as(usize, n) * k_words);
    defer a.free(w_host);
    for (w_host) |*v| v.* = @truncate(rng.nextU64());
    const s_host = try a.alloc(u16, @as(usize, n) * groups);
    defer a.free(s_host);
    const b_host = try a.alloc(u16, @as(usize, n) * groups);
    defer a.free(b_host);
    for (0..s_host.len) |i| {
        s_host[i] = f32ToBf16(randF32(&rng, 0.005, 0.03));
        b_host[i] = f32ToBf16(randF32(&rng, -0.2, 0.2));
    }
    const x_buf = try ctx.allocDeviceBuffer(x_host.len * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const y_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(y_buf);
    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));
    const gx = ceilDiv(n, kmath.GEMM_Q4_TILE_N);
    const gy = ceilDiv(m, kmath.GEMM_Q4_TILE_M);
    for (0..2) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_gemm_q4);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setU32Pair(k, n, 5);
        enc.setU32Pair(m, 0, 6);
        enc.dispatchGroups(gx, gy, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const iters: u32 = 10;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_gemm_q4);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setU32Pair(k, n, 5);
        enc.setU32Pair(m, 0, 6);
        enc.dispatchGroups(gx, gy, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();
    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const tflops = if (avg_ns > 0.0) flops / (avg_ns * 1e3) else 0.0;
    const y_host = try a.alloc(f32, @as(usize, m) * n);
    defer a.free(y_host);
    try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));
    var max_err: f32 = 0.0;
    for (0..64) |si| {
        const mr: usize = (si * 7) % m;
        const nr: usize = (si * 193 + 11) % n;
        var acc: f64 = 0.0;
        const w_row = w_host[nr * k_words ..][0..k_words];
        const s_row = s_host[nr * groups ..][0..groups];
        const b_row = b_host[nr * groups ..][0..groups];
        for (0..k_words) |wi| {
            const word = w_row[wi];
            const g = (wi * 8) / gs;
            const sc: f64 = bf16ToF32(s_row[g]);
            const bi: f64 = bf16ToF32(b_row[g]);
            for (0..8) |ni| {
                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                acc += (q * sc + bi) * @as(f64, x_host[mr * k + wi * 8 + ni]);
            }
        }
        const err = @abs(y_host[mr * n + nr] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }
    var all_ok = max_err < 1e-3 and std.math.isFinite(max_err);
    outPrint("[6a] Q4 Prefill GEMM     (M={d},N={d},K={d}): {d:6.3} ms | {d:6.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        m, n, k, avg_ns / 1e6, tflops, max_err, passStr(all_ok),
    });
    // Fused Q4 -> FP16 -> WMMA prefill path (zero temp FP16 weight buffer).
    if (p_wmma_q4_opt) |p_wmma_q4| {
        const spv_f2h = try kops.buildF32ToF16(a);
        defer a.free(spv_f2h);
        const p_f2h = try ctx.createPipeline(spv_f2h, "f32_to_f16", false);
        defer ctx.destroyPipeline(p_f2h);
        const xf16_buf = try ctx.allocDeviceBuffer(@as(usize, m) * k * 2);
        defer ctx.freeBuffer(xf16_buf);
        const w_gx = ceilDiv(n, kmath.GEMM_F16_TILE_N);
        const w_gy = ceilDiv(m, kmath.GEMM_F16_TILE_M);
        // Warmup.
        for (0..2) |_| {
            const wcb = ctx.beginCommandBuffer();
            var wenc = wcb.beginCompute();
            wenc.setPipeline(p_f2h);
            wenc.setBuffer(x_buf, 0, 0);
            wenc.setBuffer(xf16_buf, 0, 1);
            wenc.setU32Pair(m * k, 0, 2);
            wenc.dispatchGroups(ceilDiv(m * k, kops.conv_elems_per_wg), 1, 1);
            wenc.barrier();
            wenc.setPipeline(p_wmma_q4);
            wenc.setBuffer(xf16_buf, 0, 0);
            wenc.setBuffer(w_buf, 0, 1);
            wenc.setBuffer(s_buf, 0, 2);
            wenc.setBuffer(b_buf, 0, 3);
            wenc.setBuffer(y_buf, 0, 4);
            wenc.setU32Pair(m, n, 5);
            wenc.setU32Pair(k, 0, 6);
            wenc.dispatchGroups(w_gx, w_gy, 1);
            wenc.end();
            try wcb.commit();
            try ctx.waitIdle();
        }
        const cb2 = ctx.beginCommandBuffer();
        var enc2 = cb2.beginCompute();
        enc2.writeTimestamp(0);
        for (0..iters) |_| {
            enc2.setPipeline(p_wmma_q4);
            enc2.setBuffer(xf16_buf, 0, 0);
            enc2.setBuffer(w_buf, 0, 1);
            enc2.setBuffer(s_buf, 0, 2);
            enc2.setBuffer(b_buf, 0, 3);
            enc2.setBuffer(y_buf, 0, 4);
            enc2.setU32Pair(m, n, 5);
            enc2.setU32Pair(k, 0, 6);
            enc2.dispatchGroups(w_gx, w_gy, 1);
            enc2.barrier();
        }
        enc2.writeTimestamp(1);
        enc2.end();
        try cb2.commit();
        try ctx.waitIdle();
        var ts2: [2]u64 = .{ 0, 0 };
        try ctx.readTimestampNs(0, 2, &ts2);
        const avg2_ns: f64 = @as(f64, @floatFromInt(ts2[1] -| ts2[0])) / @as(f64, @floatFromInt(iters));
        const tflops2 = if (avg2_ns > 0.0) flops / (avg2_ns * 1e3) else 0.0;
        try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));
        var wmma_err: f32 = 0.0;
        for (0..64) |si| {
            const mr: usize = (si * 7) % m;
            const nr: usize = (si * 193 + 11) % n;
            var acc: f64 = 0.0;
            const w_row = w_host[nr * k_words ..][0..k_words];
            const s_row = s_host[nr * groups ..][0..groups];
            const b_row = b_host[nr * groups ..][0..groups];
            for (0..k_words) |wi| {
                const word = w_row[wi];
                const g = (wi * 8) / gs;
                const sc: f64 = bf16ToF32(s_row[g]);
                const bi: f64 = bf16ToF32(b_row[g]);
                for (0..8) |ni| {
                    const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                    acc += (q * sc + bi) * @as(f64, x_host[mr * k + wi * 8 + ni]);
                }
            }
            const err = @abs(y_host[mr * n + nr] - @as(f32, @floatCast(acc)));
            if (err > wmma_err) wmma_err = err;
        }
        const ok2 = wmma_err < 2e-2 and std.math.isFinite(wmma_err);
        if (!ok2) all_ok = false;
        outPrint("[6b] Fused Q4 WMMA       (M={d},N={d},K={d}): {d:6.3} ms | {d:6.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
            m, n, k, avg2_ns / 1e6, tflops2, wmma_err, passStr(ok2),
        });
    }
    return all_ok;
}

pub fn benchWmmaQ4Only(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_q4: gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0x9494_0256);
    const gs: usize = 64;
    const groups = k / gs;
    const k_words = k / 8;
    const a_host = try a.alloc(u16, @as(usize, m) * k);
    defer a.free(a_host);
    for (a_host) |*v| v.* = f32ToF16Bits(randF32(&rng, -0.5, 0.5));
    const w_host = try a.alloc(u32, @as(usize, n) * k_words);
    defer a.free(w_host);
    for (w_host) |*v| v.* = @truncate(rng.nextU64());
    const s_host = try a.alloc(u16, @as(usize, n) * groups);
    defer a.free(s_host);
    const b_host = try a.alloc(u16, @as(usize, n) * groups);
    defer a.free(b_host);
    for (0..s_host.len) |i| {
        s_host[i] = f32ToBf16(randF32(&rng, 0.005, 0.03));
        b_host[i] = f32ToBf16(randF32(&rng, -0.2, 0.2));
    }
    const a_buf = try ctx.allocDeviceBuffer(a_host.len * 2);
    defer ctx.freeBuffer(a_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const y_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(y_buf);
    try ctx.upload(a_buf, 0, std.mem.sliceAsBytes(a_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));
    const gx = ceilDiv(n, kmath.GEMM_F16_TILE_N);
    const gy = ceilDiv(m, kmath.GEMM_F16_TILE_M);
    for (0..2) |_| {
        const wcb = ctx.beginCommandBuffer();
        var wenc = wcb.beginCompute();
        wenc.setPipeline(p_wmma_q4);
        wenc.setBuffer(a_buf, 0, 0);
        wenc.setBuffer(w_buf, 0, 1);
        wenc.setBuffer(s_buf, 0, 2);
        wenc.setBuffer(b_buf, 0, 3);
        wenc.setBuffer(y_buf, 0, 4);
        wenc.setU32Pair(m, n, 5);
        wenc.setU32Pair(k, 0, 6);
        wenc.dispatchGroups(gx, gy, 1);
        wenc.end();
        try wcb.commit();
        try ctx.waitIdle();
    }
    const iters: u32 = 10;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_wmma_q4);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setU32Pair(m, n, 5);
        enc.setU32Pair(k, 0, 6);
        enc.dispatchGroups(gx, gy, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();
    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const tflops = if (avg_ns > 0.0) flops / (avg_ns * 1e3) else 0.0;
    const y_host = try a.alloc(f32, @as(usize, m) * n);
    defer a.free(y_host);
    try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));
    var max_err: f32 = 0.0;
    for (0..64) |si| {
        const mr: usize = if (si == 63) m - 1 else (si * 17) % m;
        const nr: usize = if (si == 63) n - 1 else (si * 193 + 11) % n;
        var acc: f64 = 0.0;
        const w_row = w_host[nr * k_words ..][0..k_words];
        const s_row = s_host[nr * groups ..][0..groups];
        const b_row = b_host[nr * groups ..][0..groups];
        for (0..k_words) |wi| {
            const word = w_row[wi];
            const g = (wi * 8) / gs;
            const sc: f64 = bf16ToF32(s_row[g]);
            const bi: f64 = bf16ToF32(b_row[g]);
            for (0..8) |ni| {
                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                acc += (q * sc + bi) * @as(f64, f16BitsToF32(a_host[mr * k + wi * 8 + ni]));
            }
        }
        const err = @abs(y_host[mr * n + nr] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }
    const ok = max_err < 2e-2 and std.math.isFinite(max_err);
    outPrint("[6c] Fused Q4 WMMA       (M={d},N={d},K={d}): {d:6.3} ms | {d:6.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        m, n, k, avg_ns / 1e6, tflops, max_err, passStr(ok),
    });
    return ok;
}

pub fn benchWmmaBf16(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_bf16: gpu.Pipeline, is_native: bool, m: u32, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0xBF16_0256);
    const a_elems: usize = @as(usize, m) * k;
    const b_elems: usize = @as(usize, n) * k;
    const c_elems: usize = @as(usize, m) * n;
    const a_host = try a.alloc(u16, a_elems);
    defer a.free(a_host);
    for (a_host) |*v| v.* = if (is_native) f32ToBf16(randF32(&rng, -0.5, 0.5)) else f32ToF16Bits(randF32(&rng, -0.5, 0.5));
    const b_host = try a.alloc(u16, b_elems);
    defer a.free(b_host);
    for (b_host) |*v| v.* = f32ToBf16(randF32(&rng, -0.5, 0.5));
    const a_buf = try ctx.allocDeviceBuffer(a_elems * 2);
    defer ctx.freeBuffer(a_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_elems * 2);
    defer ctx.freeBuffer(b_buf);
    const c_buf = try ctx.allocDeviceBuffer(c_elems * 4);
    defer ctx.freeBuffer(c_buf);
    try ctx.upload(a_buf, 0, std.mem.sliceAsBytes(a_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));
    const gx = ceilDiv(n, kmath.GEMM_F16_TILE_N);
    const gy = ceilDiv(m, kmath.GEMM_F16_TILE_M);
    for (0..2) |_| {
        const wcb = ctx.beginCommandBuffer();
        var wenc = wcb.beginCompute();
        wenc.setPipeline(p_wmma_bf16);
        wenc.setBuffer(a_buf, 0, 0);
        wenc.setBuffer(b_buf, 0, 1);
        wenc.setBuffer(c_buf, 0, 2);
        wenc.setU32Pair(m, n, 3);
        wenc.setU32Pair(k, 0, 4);
        wenc.dispatchGroups(gx, gy, 1);
        wenc.end();
        try wcb.commit();
        try ctx.waitIdle();
    }
    const iters: u32 = 10;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_wmma_bf16);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(b_buf, 0, 1);
        enc.setBuffer(c_buf, 0, 2);
        enc.setU32Pair(m, n, 3);
        enc.setU32Pair(k, 0, 4);
        enc.dispatchGroups(gx, gy, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();
    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const tflops = if (avg_ns > 0.0) flops / (avg_ns * 1e3) else 0.0;
    const c_host = try a.alloc(f32, c_elems);
    defer a.free(c_host);
    try ctx.download(c_buf, 0, std.mem.sliceAsBytes(c_host));
    var max_err: f32 = 0.0;
    for (0..64) |si| {
        const mr: usize = if (si == 63) m - 1 else (si * 17) % m;
        const nr: usize = if (si == 63) n - 1 else (si * 193 + 11) % n;
        var acc: f64 = 0.0;
        for (0..k) |kk| {
            const av: f64 = if (is_native) bf16ToF32(a_host[mr * k + kk]) else f16BitsToF32(a_host[mr * k + kk]);
            const bv: f64 = bf16ToF32(b_host[nr * k + kk]);
            acc += av * bv;
        }
        const err = @abs(c_host[mr * n + nr] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }
    const ok = max_err < 2e-2 and std.math.isFinite(max_err);
    outPrint("[6d] Fused BF16 WMMA     (M={d},N={d},K={d}): {d:6.3} ms | {d:6.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        m, n, k, avg_ns / 1e6, tflops, max_err, passStr(ok),
    });
    return ok;
}

pub fn benchExtHostAndDma(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
    var all_ok = true;
    // 7a. Zero-copy VK_EXT_external_memory_host verification.
    if (ctx.caps.has_ext_host_mem) {
        const align_req: usize = @intCast(@max(ctx.caps.min_host_ptr_align, os.pageSize()));
        const test_elems: usize = 65536;
        const test_bytes: usize = ((test_elems * 4 + align_req - 1) / align_req) * align_req;
        const raw = try a.alloc(u8, test_bytes + align_req);
        defer a.free(raw);
        const base_addr = (@intFromPtr(raw.ptr) + align_req - 1) & ~(align_req - 1);
        const aligned_ptr: [*]u8 = @ptrFromInt(base_addr);
        const host_f32: [*]f32 = @ptrCast(@alignCast(aligned_ptr));
        for (0..test_elems) |i| host_f32[i] = @as(f32, @floatFromInt(i % 251)) * 0.25 - 10.0;
        const ext_buf = ctx.tryAllocBufferNoCopy(aligned_ptr, test_bytes) orelse
            try ctx.allocBufferNoCopy(aligned_ptr, test_bytes);
        defer ctx.freeBuffer(ext_buf);
        const spv_add = try kops.buildResidualAdd(a);
        defer a.free(spv_add);
        const p_add = try ctx.createPipeline(spv_add, "residual_add", false);
        defer ctx.destroyPipeline(p_add);
        const out_buf = try ctx.allocDeviceBuffer(test_elems * 4);
        defer ctx.freeBuffer(out_buf);
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_add);
        enc.setBuffer(ext_buf, 0, 0);
        enc.setBuffer(ext_buf, 0, 1);
        enc.setBuffer(out_buf, 0, 2);
        enc.setU32Pair(@intCast(test_elems), 0, 3);
        enc.dispatchGroups(ceilDiv(@intCast(test_elems), kops.vec_wg_size), 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
        const got = try a.alloc(f32, test_elems);
        defer a.free(got);
        try ctx.download(out_buf, 0, std.mem.sliceAsBytes(got));
        var max_err: f32 = 0.0;
        for (0..test_elems) |i| {
            const e = @abs(got[i] - host_f32[i] * 2.0);
            if (e > max_err) max_err = e;
        }
        const ok = max_err < 1e-5;
        if (!ok) all_ok = false;
        outPrint("[7a] ExtHostMem ZeroCopy ({d} KiB, ext_imported={}, device_local={}): max_err={e:.2} [{s}]\n", .{
            test_bytes / 1024, ext_buf.external_host, ext_buf.device_local, max_err, passStr(ok),
        });
    } else {
        outPrint("[7a] ExtHostMem ZeroCopy : SKIPPED (VK_EXT_external_memory_host unavailable)\n", .{});
    }
    // 7b. Dedicated DMA Transfer Queue bandwidth.
    const dma_bytes: usize = 64 * 1024 * 1024;
    const src_buf = try ctx.allocDeviceBuffer(dma_bytes);
    defer ctx.freeBuffer(src_buf);
    const dst_buf = try ctx.allocDeviceBuffer(dma_bytes);
    defer ctx.freeBuffer(dst_buf);
    const dma_ns = try ctx.dmaCopyBenchNs(dst_buf, src_buf, dma_bytes, 10);
    const dma_ms = dma_ns / 1e6;
    const dma_gbps = if (dma_ns > 0.0) (2.0 * @as(f64, @floatFromInt(dma_bytes))) / dma_ns else 0.0;
    const q_label: []const u8 = if (ctx.caps.transfer_family != null) "dedicated SDMA" else "compute queue";
    outPrint("[7b] DMA Transfer Copy   (64 MiB, {s}): {d:6.3} ms | {d:6.1} GB/s (R+W)\n", .{
        q_label, dma_ms, dma_gbps,
    });
    return all_ok;
}
