//! bench implementation.
const std = @import("std");
const gpu = @import("gpu.zig");
const kmath = @import("kernels_math.zig");
const kpack = @import("kernels_pack.zig");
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
pub fn benchWmmaQk4M16(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_m16: gpu.Pipeline, p_splitk_reduce: ?gpu.Pipeline, tag: []const u8, m: u32, n: u32, k: u32, split_k: u32) !bool {
    var rng = samp.Rng.init(0x70A4_0016 +% split_k);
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
    const spv_pack = try kpack.buildPackQk4(a, 64, true);
    defer a.free(spv_pack);
    const p_pack = try ctx.createPipeline(spv_pack, "pack_qk4_wmma_m16", false);
    defer ctx.destroyPipeline(p_pack);
    const a_buf = try ctx.allocDeviceBuffer(a_host.len * 2);
    defer ctx.freeBuffer(a_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const packed_bytes = kpack.qk4ByteSize(n, k);
    const qk4_buf = try ctx.allocDeviceBuffer(packed_bytes);
    defer ctx.freeBuffer(qk4_buf);
    const c_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(c_buf);
    const use_sk = split_k > 1 and p_splitk_reduce != null;
    const sk_eff: u32 = if (use_sk) split_k else 1;
    const sk_buf: ?gpu.Buffer = if (use_sk) try ctx.allocDeviceBuffer(@as(usize, m) * n * sk_eff * 4) else null;
    defer if (sk_buf) |sb| ctx.freeBuffer(sb);
    try ctx.upload(a_buf, 0, std.mem.sliceAsBytes(a_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));
    {
        const total_tiles: u32 = @intCast(kpack.qk4TileCount(n, k));
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_pack);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(s_buf, 0, 1);
        enc.setBuffer(b_buf, 0, 2);
        enc.setBuffer(qk4_buf, 0, 3);
        enc.setU32Pair(k, n, 4);
        enc.dispatchGroups(ceilDiv(total_tiles, kpack.PACK_WG_SIZE), 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const gx = ceilDiv(n, kpack.WMMA_TILE_N);
    const gy = ceilDiv(m, kpack.WMMA_M16_TILE_M);
    const total_elems = m * n;
    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_wmma_m16);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
        enc.setBuffer(if (use_sk) sk_buf.? else c_buf, 0, 2);
        enc.setU32Pair(m, n, 3);
        enc.setU32Pair(k, sk_eff, 4);
        enc.dispatchGroups(gx, gy, sk_eff);
        if (use_sk) {
            enc.barrier();
            enc.setPipeline(p_splitk_reduce.?);
            enc.setBuffer(sk_buf.?, 0, 0);
            enc.setBuffer(c_buf, 0, 1);
            enc.setU32Pair(total_elems, sk_eff, 2);
            enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
        }
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const iters: u32 = 20;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_wmma_m16);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
        enc.setBuffer(if (use_sk) sk_buf.? else c_buf, 0, 2);
        enc.setU32Pair(m, n, 3);
        enc.setU32Pair(k, sk_eff, 4);
        enc.dispatchGroups(gx, gy, sk_eff);
        if (use_sk) {
            enc.barrier();
            enc.setPipeline(p_splitk_reduce.?);
            enc.setBuffer(sk_buf.?, 0, 0);
            enc.setBuffer(c_buf, 0, 1);
            enc.setU32Pair(total_elems, sk_eff, 2);
            enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
        }
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();
    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const avg_ms = avg_ns / 1e6;
    const raw_bytes: f64 = @floatFromInt(packed_bytes + a_host.len * 2 + @as(usize, m) * n * 4);
    const raw_gbps = if (avg_ns > 0.0) raw_bytes / avg_ns else 0.0;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const tflops = if (avg_ns > 0.0) flops / (avg_ns * 1e3) else 0.0;
    const c_host = try a.alloc(f32, @as(usize, m) * n);
    defer a.free(c_host);
    try ctx.download(c_buf, 0, std.mem.sliceAsBytes(c_host));
    var max_err: f32 = 0.0;
    const n_step: usize = @max(@as(usize, 1), @as(usize, n) / 32);
    for (0..m) |mr| {
        const a_row = a_host[mr * k ..][0..k];
        var nc: usize = 0;
        while (nc < n) : (nc += n_step) {
            var acc: f64 = 0.0;
            const w_row = w_host[nc * k_words ..][0..k_words];
            const s_row = s_host[nc * groups ..][0..groups];
            const b_row = b_host[nc * groups ..][0..groups];
            for (0..k_words) |wi| {
                const word = w_row[wi];
                const g = (wi * 8) / gs;
                const sc: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(s_row[g])));
                const bi: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(b_row[g])));
                for (0..8) |ni| {
                    const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                    const w_f16: f64 = f16BitsToF32(f32ToF16Bits(@floatCast(q * sc + bi)));
                    acc += @as(f64, f16BitsToF32(a_row[wi * 8 + ni])) * w_f16;
                }
            }
            const err = @abs(c_host[mr * n + nc] - @as(f32, @floatCast(acc)));
            if (err > max_err) max_err = err;
        }
    }
    const ok = max_err < 2e-2 and std.math.isFinite(max_err);
    outPrint("{s} ({d}x{d}x{d}, sk={d}): {d:6.3} ms | {d:6.1} GB/s raw | {d:5.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        tag, m, n, k, sk_eff, avg_ms, raw_gbps, tflops, max_err, passStr(ok),
    });
    return ok;
}

pub fn benchWmmaQk4(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_qk4: gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0x70A4_0256);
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
    const spv_pack = try kpack.buildPackQk4(a, 64, true);
    defer a.free(spv_pack);
    const p_pack = try ctx.createPipeline(spv_pack, "pack_qk4_wmma", false);
    defer ctx.destroyPipeline(p_pack);
    const a_buf = try ctx.allocDeviceBuffer(a_host.len * 2);
    defer ctx.freeBuffer(a_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const qk4_buf = try ctx.allocDeviceBuffer(kpack.qk4ByteSize(n, k));
    defer ctx.freeBuffer(qk4_buf);
    const c_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(c_buf);
    try ctx.upload(a_buf, 0, std.mem.sliceAsBytes(a_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));
    {
        const total_tiles: u32 = @intCast(kpack.qk4TileCount(n, k));
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_pack);
        enc.setBuffer(w_buf, 0, 0);
        enc.setBuffer(s_buf, 0, 1);
        enc.setBuffer(b_buf, 0, 2);
        enc.setBuffer(qk4_buf, 0, 3);
        enc.setU32Pair(k, n, 4);
        enc.dispatchGroups(ceilDiv(total_tiles, kpack.PACK_WG_SIZE), 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const gx = ceilDiv(n, kpack.WMMA_TILE_N);
    const gy = ceilDiv(m, kpack.WMMA_TILE_M);
    for (0..2) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_wmma_qk4);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
        enc.setBuffer(c_buf, 0, 2);
        enc.setU32Pair(m, n, 3);
        enc.setU32Pair(k, 0, 4);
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
        enc.setPipeline(p_wmma_qk4);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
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
    const c_host = try a.alloc(f32, @as(usize, m) * n);
    defer a.free(c_host);
    try ctx.download(c_buf, 0, std.mem.sliceAsBytes(c_host));
    var max_err: f32 = 0.0;
    var mr: usize = 0;
    while (mr < m) : (mr += @max(@as(usize, 1), @as(usize, m) / 8)) {
        var nc: usize = 0;
        while (nc < n) : (nc += @max(@as(usize, 1), @as(usize, n) / 16)) {
            var acc: f64 = 0.0;
            const a_row = a_host[mr * k ..][0..k];
            const w_row = w_host[nc * k_words ..][0..k_words];
            const s_row = s_host[nc * groups ..][0..groups];
            const b_row = b_host[nc * groups ..][0..groups];
            for (0..k_words) |wi| {
                const word = w_row[wi];
                const g = (wi * 8) / gs;
                const sc: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(s_row[g])));
                const bi: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(b_row[g])));
                for (0..8) |ni| {
                    const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                    const w_f16: f64 = f16BitsToF32(f32ToF16Bits(@floatCast(q * sc + bi)));
                    acc += @as(f64, f16BitsToF32(a_row[wi * 8 + ni])) * w_f16;
                }
            }
            const err = @abs(c_host[mr * n + nc] - @as(f32, @floatCast(acc)));
            if (err > max_err) max_err = err;
        }
    }
    const ok = max_err < 2e-2 and std.math.isFinite(max_err);
    outPrint("[6b] WMMA QK4 Prefill    ({d}x{d}x{d}): {d:6.3} ms | {d:5.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        m, n, k, avg_ns / 1e6, tflops, max_err, passStr(ok),
    });
    return ok;
}

pub fn cpuFwht128(in: []const f32, out: []f32) void {
    @memcpy(out, in);
    const inv_sqrt_128: f32 = 0.08838834764831845;
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |j| {
                const u = out[base + j];
                const v = out[base + j + stride];
                out[base + j] = u + v;
                out[base + j + stride] = u - v;
            }
        }
    }
    for (out) |*v| v.* *= inv_sqrt_128;
}

pub fn benchTfq3Fwht(a: std.mem.Allocator, ctx: *gpu.Context, n: u32, k: u32) !bool {
    const spv_fwht = try kmath.buildFwht128(a);
    defer a.free(spv_fwht);
    const p_fwht = try ctx.createPipeline(spv_fwht, "fwht128", false);
    defer ctx.destroyPipeline(p_fwht);
    const spv_tfq3 = try kmath.buildGemvTfq3(a);
    defer a.free(spv_tfq3);
    const p_tfq3 = try ctx.createPipeline(spv_tfq3, "gemv_tfq3", true);
    defer ctx.destroyPipeline(p_tfq3);
    var rng = samp.Rng.init(0x7F03_1280);
    const x_host = try a.alloc(f32, k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = randF32(&rng, -0.5, 0.5);
    const x_rot_cpu = try a.alloc(f32, k);
    defer a.free(x_rot_cpu);
    const num_blocks = k / 128;
    for (0..num_blocks) |bi| {
        cpuFwht128(x_host[bi * 128 ..][0..128], x_rot_cpu[bi * 128 ..][0..128]);
    }
    const blk32 = k / 32;
    const row_words = blk32 * 3;
    const w_host = try a.alloc(u32, @as(usize, n) * row_words);
    defer a.free(w_host);
    for (w_host) |*v| v.* = @truncate(rng.nextU64());
    const s_host = try a.alloc(u16, @as(usize, n) * blk32);
    defer a.free(s_host);
    const b_host = try a.alloc(u16, @as(usize, n) * blk32);
    defer a.free(b_host);
    for (0..s_host.len) |i| {
        s_host[i] = f32ToF16Bits(randF32(&rng, 0.01, 0.05));
        b_host[i] = f32ToF16Bits(randF32(&rng, -0.2, 0.2));
    }
    const x_buf = try ctx.allocDeviceBuffer(@as(usize, k) * 4);
    defer ctx.freeBuffer(x_buf);
    const x_rot_buf = try ctx.allocDeviceBuffer(@as(usize, k) * 4);
    defer ctx.freeBuffer(x_rot_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const y_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_buf);
    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));
    const gx = ceilDiv(n, kmath.GEMV_ROWS_PER_WG);
    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(x_rot_buf, 0, 1);
        enc.setU32Pair(num_blocks, 0, 2);
        enc.dispatchGroups(num_blocks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_tfq3);
        enc.setBuffer(x_rot_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setU32Pair(k, n, 5);
        enc.dispatchGroups(gx, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const iters: u32 = 30;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(x_rot_buf, 0, 1);
        enc.setU32Pair(num_blocks, 0, 2);
        enc.dispatchGroups(num_blocks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_tfq3);
        enc.setBuffer(x_rot_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(s_buf, 0, 2);
        enc.setBuffer(b_buf, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setU32Pair(k, n, 5);
        enc.dispatchGroups(gx, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();
    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const avg_ms = avg_ns / 1e6;
    const raw_bytes: f64 = @floatFromInt(w_host.len * 4 + s_host.len * 2 + b_host.len * 2 + @as(usize, k) * 4 + @as(usize, n) * 4);
    const fp16_eq_bytes: f64 = @floatFromInt(@as(usize, n) * @as(usize, k) * 2);
    const raw_gbps = if (avg_ns > 0.0) raw_bytes / avg_ns else 0.0;
    const eq_gbps = if (avg_ns > 0.0) fp16_eq_bytes / avg_ns else 0.0;
    // Verify FWHT output and TFQ3 GEMV output against CPU reference.
    const x_rot_gpu = try a.alloc(f32, k);
    defer a.free(x_rot_gpu);
    try ctx.download(x_rot_buf, 0, std.mem.sliceAsBytes(x_rot_gpu));
    var fwht_err: f32 = 0.0;
    for (0..k) |i| {
        const e = @abs(x_rot_gpu[i] - x_rot_cpu[i]);
        if (e > fwht_err) fwht_err = e;
    }
    const y_host = try a.alloc(f32, n);
    defer a.free(y_host);
    try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));
    var max_err: f32 = fwht_err;
    const step: usize = @max(@as(usize, 1), @as(usize, n) / 128);
    var row: usize = 0;
    while (row < n) : (row += step) {
        var acc: f64 = 0.0;
        const w_row = w_host[row * row_words ..][0..row_words];
        const s_row = s_host[row * blk32 ..][0..blk32];
        const b_row = b_host[row * blk32 ..][0..blk32];
        for (0..blk32) |bi| {
            const w0 = w_row[bi * 3];
            const w1 = w_row[bi * 3 + 1];
            const w2 = w_row[bi * 3 + 2];
            const sc: f64 = f16BitsToF32(s_row[bi]);
            const bv: f64 = f16BitsToF32(b_row[bi]);
            for (0..32) |i| {
                const bp = i * 3;
                const q: u32 = if (i < 10)
                    (w0 >> @intCast(bp)) & 7
                else if (i == 10)
                    (w0 >> 30) | ((w1 & 1) << 2)
                else if (i < 21)
                    (w1 >> @intCast(bp - 32)) & 7
                else if (i == 21)
                    (w1 >> 31) | ((w2 & 3) << 1)
                else
                    (w2 >> @intCast(bp - 64)) & 7;
                const val = @as(f64, @floatFromInt(q)) * sc + bv;
                acc += val * @as(f64, x_rot_cpu[bi * 32 + i]);
            }
        }
        const err = @abs(y_host[row] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }
    const ok = max_err < 2e-3 and std.math.isFinite(max_err);
    outPrint("[4] TFQ3 + FWHT-128 GEMV ({d}x{d}): {d:6.3} ms | {d:6.1} GB/s raw ({d:6.1} GB/s FP16-eq) | max_err={e:.2} [{s}]\n", .{
        n, k, avg_ms, raw_gbps, eq_gbps, max_err, passStr(ok),
    });
    return ok;
}

pub fn benchGemmF16(a: std.mem.Allocator, ctx: *gpu.Context, pipe: gpu.Pipeline, label: []const u8, m: u32, n: u32, k: u32, b_trans: bool, pass_flags: bool, iters: u32) !bool {
    const slot4_hi: u32 = if (pass_flags and b_trans) 1 else 0;
    var rng = samp.Rng.init(0x51A0_0000 ^ m ^ (n << 1) ^ @as(u32, if (b_trans) 1 else 0));
    const a_elems: usize = @as(usize, m) * @as(usize, k);
    const b_elems: usize = @as(usize, k) * @as(usize, n);
    const c_elems: usize = @as(usize, m) * @as(usize, n);
    const a_host = try a.alloc(u16, a_elems);
    defer a.free(a_host);
    for (a_host) |*v| v.* = f32ToF16Bits(randF32(&rng, -0.5, 0.5));
    const b_host = try a.alloc(u16, b_elems);
    defer a.free(b_host);
    for (b_host) |*v| v.* = f32ToF16Bits(randF32(&rng, -0.5, 0.5));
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
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(b_buf, 0, 1);
        enc.setBuffer(c_buf, 0, 2);
        enc.setU32Pair(m, n, 3);
        enc.setU32Pair(k, slot4_hi, 4);
        enc.dispatchGroups(gx, gy, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(pipe);
        enc.setBuffer(a_buf, 0, 0);
        enc.setBuffer(b_buf, 0, 1);
        enc.setBuffer(c_buf, 0, 2);
        enc.setU32Pair(m, n, 3);
        enc.setU32Pair(k, slot4_hi, 4);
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
    const avg_ms = avg_ns / 1e6;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const tflops = if (avg_ns > 0.0) flops / (avg_ns * 1e3) else 0.0;
    // Download and verify 64 sampled coordinates across the matrix including boundaries.
    const c_host = try a.alloc(f32, c_elems);
    defer a.free(c_host);
    try ctx.download(c_buf, 0, std.mem.sliceAsBytes(c_host));
    var max_err: f32 = 0.0;
    for (0..64) |si| {
        const rr: usize = if (si == 63) m - 1 else (si * 137) % m;
        const cc: usize = if (si == 63) n - 1 else (si * 251 + 17) % n;
        var acc: f64 = 0.0;
        for (0..k) |kk| {
            const av: f64 = f16BitsToF32(a_host[rr * k + kk]);
            const bv: f64 = if (b_trans) f16BitsToF32(b_host[cc * k + kk]) else f16BitsToF32(b_host[kk * n + cc]);
            acc += av * bv;
        }
        const err = @abs(c_host[rr * n + cc] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }
    const ok = max_err < 1e-2 and std.math.isFinite(max_err);
    outPrint("[5] {s:<20} ({d}x{d}x{d}, {s}): {d:6.3} ms | {d:6.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        label, m, n, k, if (b_trans) "NT" else "NN", avg_ms, tflops, max_err, passStr(ok),
    });
    return ok;
}
