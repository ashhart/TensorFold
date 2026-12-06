//! Part 1 of 7 of bench.zig: std to benchGemvQ4.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const vk = @import("vk.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const xdna_npu = @import("xdna_npu.zig");
const samp = @import("sampler.zig");
const ceilDiv = kops.ceilDiv;
const benchExtHostAndDma = @import("bench_05.zig").benchExtHostAndDma;
const benchGemmF16 = @import("bench_04.zig").benchGemmF16;
const benchGemmQk4M8 = @import("bench_02.zig").benchGemmQk4M8;
const benchGemvQk4 = @import("bench_02.zig").benchGemvQk4;
const benchGemvQk4MallStream = @import("bench_02.zig").benchGemvQk4MallStream;
const benchGqaDecodeAttn = @import("bench_06.zig").benchGqaDecodeAttn;
const benchMoeBucketParFold = @import("bench_07.zig").benchMoeBucketParFold;
const benchPrefillQ4 = @import("bench_04.zig").benchPrefillQ4;
const benchTfq3Fwht = @import("bench_03.zig").benchTfq3Fwht;
const benchWmmaBf16 = @import("bench_04.zig").benchWmmaBf16;
const benchWmmaQ4Only = @import("bench_04.zig").benchWmmaQ4Only;
const benchWmmaQk4 = @import("bench_03.zig").benchWmmaQk4;
const benchWmmaQk4M16 = @import("bench_03.zig").benchWmmaQk4M16;
const benchXdnaVcnInterop = @import("bench_02.zig").benchXdnaVcnInterop;
const dumpIsaSection = @import("bench_06.zig").dumpIsaSection;
const verifyTransformerOps = @import("bench_05.zig").verifyTransformerOps;

// Live Vulkan GPU verification, roofline benchmark, and RDNA ISA inspection suite.
pub const std = @import("std");

pub fn outPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    os.writeStdout(s);
}

pub fn vendorName(vid: u32) []const u8 {
    return switch (vid) {
        0x1002 => "AMD",
        0x10DE => "NVIDIA",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        0x13B5 => "ARM",
        else => "Unknown",
    };
}

pub fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

pub fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn randF32(rng: *samp.Rng, lo: f32, hi: f32) f32 {
    return lo + rng.nextF32() * (hi - lo);
}

pub fn passStr(ok: bool) []const u8 {
    return if (ok) "PASS" else "FAIL";
}

pub fn printDeviceInfo(ctx: *const gpu.Context) void {
    const c = ctx.caps;
    const api_maj = vk.apiVersionMajor(c.api_version);
    const api_min = vk.apiVersionMinor(c.api_version);
    const api_pat = vk.apiVersionPatch(c.api_version);
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;

    outPrint("========================================================================\n", .{});
    outPrint("TensorFold vulkan_tf GPU Device Info\n", .{});
    outPrint("========================================================================\n", .{});
    outPrint("GPU Name        : {s}\n", .{ctx.deviceName()});
    outPrint("Vendor / Device : {s} (0x{x:0>4} / 0x{x:0>4})\n", .{ vendorName(c.vendor_id), c.vendor_id, c.device_id });
    outPrint("Vulkan API      : {d}.{d}.{d} (driver 0x{x})\n", .{ api_maj, api_min, api_pat, c.driver_version });
    outPrint("Memory Topology : UMA={} | ReBAR={} | ExtHostMem={} (align={d} B)\n", .{
        c.is_uma, c.has_rebar, c.has_ext_host_mem, c.min_host_ptr_align,
    });
    outPrint("VRAM / Heaps    : device_local={d:.2} GiB | host_vis_local={d:.2} GiB | host_cached={d:.2} GiB | max_alloc={d:.2} GiB\n", .{
        @as(f64, @floatFromInt(c.device_local_bytes)) / gib,
        @as(f64, @floatFromInt(c.host_visible_local_bytes)) / gib,
        @as(f64, @floatFromInt(c.host_cached_bytes)) / gib,
        @as(f64, @floatFromInt(c.max_alloc_bytes)) / gib,
    });
    outPrint("Compute Caps    : subgroup={d} (ctrl={}, range={d}..{d}) | BF16={} | ExecProps={} | RayQuery={}\n", .{
        c.subgroup_size, c.has_subgroup_size_ctrl, c.min_subgroup_size, c.max_subgroup_size, c.has_bf16, c.has_exec_props, c.has_ray_query,
    });
    outPrint("Hardware WMMA   : FP16xFP16+F32={} | FP16xFP16+F16={} | I8xI8+I32={}\n", .{
        c.has_wmma_fp16_f32, c.has_wmma_fp16_f16, c.has_wmma_i8_i32,
    });
    if (c.transfer_family) |tf| {
        outPrint("Queue Families  : compute={d} (queues={d}) | transfer={d} (dedicated SDMA) | ts_period={d:.3} ns\n", .{
            c.compute_family, c.compute_queue_count, tf, c.timestamp_period_ns,
        });
    } else {
        outPrint("Queue Families  : compute={d} (queues={d}) | transfer=shared | ts_period={d:.3} ns\n", .{
            c.compute_family, c.compute_queue_count, c.timestamp_period_ns,
        });
    }
    var vdec_buf: [64]u8 = undefined;
    var venc_buf: [64]u8 = undefined;
    const vdec_s = if (c.video_decode_family) |vf|
        std.fmt.bufPrint(&vdec_buf, "fam={d}(q={d},h264={},h265={},av1={})", .{
            vf, c.video_decode_queue_count, c.has_video_decode_h264, c.has_video_decode_h265, c.has_video_decode_av1,
        }) catch "yes"
    else
        "none";
    const venc_s = if (c.video_encode_family) |vf|
        std.fmt.bufPrint(&venc_buf, "fam={d}(q={d},h264={},h265={},av1={})", .{
            vf, c.video_encode_queue_count, c.has_video_encode_h264, c.has_video_encode_h265, c.has_video_encode_av1,
        }) catch "yes"
    else
        "none";
    outPrint("VCN / Interop   : vdec={s} | venc={s} | ExtMemWin32={}\n", .{ vdec_s, venc_s, c.has_ext_mem_win32 });
    if (xdna_npu.probe(ctx.a)) |npu| {
        outPrint("XDNA / NPU      : {s} (0x{x:0>4} / 0x{x:0>4}, {d}x{d}={d} tiles, {d} TOPS) | {s} | proto={s} | dev_open={}\n", .{
            npu.arch_name,
            npu.vendor_id,
            npu.device_id,
            npu.cols,
            npu.rows,
            npu.compute_tiles,
            npu.peak_tops,
            npu.backend,
            npu.protocol.label(),
            npu.device_open_ok,
        });
    } else {
        outPrint("XDNA / NPU      : none detected on host\n", .{});
    }
    outPrint("========================================================================\n", .{});
}

pub fn runHwInteropBench(a: std.mem.Allocator, ctx: *gpu.Context, dump_isa: bool) !u8 {
    printDeviceInfo(ctx);
    var failures: u32 = 0;

    outPrint("[HW 1] MALL-Preserving Nontemporal QK4 Streaming GEMV (8192x8192)...\n", .{});
    if (!try benchGemvQk4MallStream(a, ctx, 8192, 8192, dump_isa)) failures += 1;

    outPrint("[HW 2] AMD XDNA 2 NPU (MCDM) + Zero-Copy Win32 ExtMem + VCN Media...\n", .{});
    if (!try benchXdnaVcnInterop(a, ctx)) failures += 1;

    outPrint("========================================================================\n", .{});
    outPrint("Hardware Interop Summary: {s} ({d} failure(s))\n", .{ if (failures == 0) "ALL PASSED" else "FAILED", failures });
    outPrint("========================================================================\n", .{});
    return if (failures == 0) 0 else 1;
}

pub fn runBench(a: std.mem.Allocator, ctx: *gpu.Context, dump_isa: bool) !u8 {
    return runBenchEx(a, ctx, dump_isa);
}

pub fn runBenchEx(a: std.mem.Allocator, ctx: *gpu.Context, dump_isa: bool) !u8 {
    printDeviceInfo(ctx);

    var failures: u32 = 0;

    // 1. FP16 GEMV (8192x8192).
    const spv_f16 = try kmath.buildGemvF16(a);
    defer a.free(spv_f16);
    const p_gemv_f16 = try ctx.createPipeline(spv_f16, "gemv_f16", true);
    defer ctx.destroyPipeline(p_gemv_f16);
    if (!try benchGemvDense(a, ctx, p_gemv_f16, false, 8192, 8192)) failures += 1;

    // 2. BF16 GEMV (8192x8192).
    const spv_bf16 = try kmath.buildGemvBf16(a);
    defer a.free(spv_bf16);
    const p_gemv_bf16 = try ctx.createPipeline(spv_bf16, "gemv_bf16", true);
    defer ctx.destroyPipeline(p_gemv_bf16);
    if (!try benchGemvDense(a, ctx, p_gemv_bf16, true, 8192, 8192)) failures += 1;

    // 3. Q4 Affine g64 GEMV + Pre-Packed QK4 144B Tile GEMV (8192x8192).
    const spv_q4 = try kmath.buildGemvQ4(a, 64, true);
    defer a.free(spv_q4);
    const p_gemv_q4 = try ctx.createPipeline(spv_q4, "gemv_q4", true);
    defer ctx.destroyPipeline(p_gemv_q4);
    if (!try benchGemvQ4(a, ctx, p_gemv_q4, 8192, 8192)) failures += 1;
    if (!try benchGemvQk4(a, ctx, 8192, 8192)) failures += 1;
    if (!try benchGemmQk4M8(a, ctx, 8, 8192, 8192)) failures += 1;

    var p_wmma_qk4_m16: ?gpu.Pipeline = null;
    var p_splitk_reduce: ?gpu.Pipeline = null;
    if (ctx.caps.has_wmma_fp16_f32) {
        const spv_wqk4_m16 = try kpack.buildGemmWmmaQk4M16(a);
        defer a.free(spv_wqk4_m16);
        p_wmma_qk4_m16 = ctx.createPipeline(spv_wqk4_m16, "gemm_wmma_qk4_m16", true) catch null;
        if (p_wmma_qk4_m16 != null) {
            const spv_skr = try kpack.buildSplitKReduce(a);
            defer a.free(spv_skr);
            p_splitk_reduce = try ctx.createPipeline(spv_skr, "splitk_reduce", false);
        }
    }
    defer if (p_wmma_qk4_m16) |pw| ctx.destroyPipeline(pw);
    defer if (p_splitk_reduce) |pr| ctx.destroyPipeline(pr);
    if (p_wmma_qk4_m16) |pw| {
        if (!try benchWmmaQk4M16(a, ctx, pw, p_splitk_reduce, "[3d] WMMA QK4 M16", 8, 8192, 8192, 1)) failures += 1;
        if (!try benchWmmaQk4M16(a, ctx, pw, p_splitk_reduce, "[3e] WMMA QK4 M16 Split-K", 8, 5120, 5120, 4)) failures += 1;
    } else {
        outPrint("[3d] WMMA QK4 M16 GEMM   : SKIPPED (VK_KHR_cooperative_matrix FP16->F32 unavailable)\n", .{});
    }

    // 4. TFQ3 3-bit GEMV + FWHT-128 (8192x8192).
    if (!try benchTfq3Fwht(a, ctx, 8192, 8192)) failures += 1;

    // 5. Hardware WMMA FP16 GEMM (NN, NT, Double-Buf) + WMMA Q4/QK4/BF16 + SIMD fallback check.
    var p_wmma_nn: ?gpu.Pipeline = null;
    var p_wmma_nt: ?gpu.Pipeline = null;
    var p_wmma_db: ?gpu.Pipeline = null;
    var p_wmma_q4: ?gpu.Pipeline = null;
    var p_wmma_qk4: ?gpu.Pipeline = null;
    var p_wmma_bf16: ?gpu.Pipeline = null;
    if (ctx.caps.has_wmma_fp16_f32) {
        const spv_nn = try kmath.buildGemmWmmaF16NN(a);
        defer a.free(spv_nn);
        p_wmma_nn = ctx.createPipeline(spv_nn, "gemm_wmma_f16_nn", true) catch null;

        const spv_nt = try kmath.buildGemmWmmaF16NT(a);
        defer a.free(spv_nt);
        p_wmma_nt = ctx.createPipeline(spv_nt, "gemm_wmma_f16_nt", true) catch null;

        const spv_db = try kpack.buildGemmWmmaF16DoubleBuf(a);
        defer a.free(spv_db);
        p_wmma_db = ctx.createPipeline(spv_db, "gemm_wmma_f16_db", true) catch null;

        const spv_wq4 = try kmath.buildGemmWmmaQ4(a, 64, true);
        defer a.free(spv_wq4);
        p_wmma_q4 = ctx.createPipeline(spv_wq4, "gemm_wmma_q4", true) catch null;

        const spv_wqk4 = try kpack.buildGemmWmmaQk4(a);
        defer a.free(spv_wqk4);
        p_wmma_qk4 = ctx.createPipeline(spv_wqk4, "gemm_wmma_qk4", true) catch null;

        const spv_wbf = try kmath.buildGemmWmmaBf16(a);
        defer a.free(spv_wbf);
        p_wmma_bf16 = ctx.createPipeline(spv_wbf, "gemm_wmma_bf16", true) catch null;
    }
    defer if (p_wmma_nn) |pw| ctx.destroyPipeline(pw);
    defer if (p_wmma_nt) |pw| ctx.destroyPipeline(pw);
    defer if (p_wmma_db) |pw| ctx.destroyPipeline(pw);
    defer if (p_wmma_q4) |pw| ctx.destroyPipeline(pw);
    defer if (p_wmma_qk4) |pw| ctx.destroyPipeline(pw);
    defer if (p_wmma_bf16) |pw| ctx.destroyPipeline(pw);

    const spv_simd = try kmath.buildGemmSimdF16(a);
    defer a.free(spv_simd);
    const p_simd = try ctx.createPipeline(spv_simd, "gemm_simd_f16", false);
    defer ctx.destroyPipeline(p_simd);

    if (p_wmma_nn) |pw| {
        if (!try benchGemmF16(a, ctx, pw, "WMMA FP16 GEMM", 2048, 2048, 2048, false, false, 10)) failures += 1;
        if (!try benchGemmF16(a, ctx, pw, "WMMA FP16 GEMM", 4096, 4096, 4096, false, false, 5)) failures += 1;
    }
    if (p_wmma_nt) |pw| {
        if (!try benchGemmF16(a, ctx, pw, "WMMA FP16 GEMM", 2048, 2048, 2048, true, false, 10)) failures += 1;
        if (!try benchGemmF16(a, ctx, pw, "WMMA FP16 GEMM", 4096, 4096, 4096, true, false, 5)) failures += 1;
    }
    if (p_wmma_db) |pw| {
        if (!try benchGemmF16(a, ctx, pw, "WMMA FP16 DblBuf", 4096, 4096, 4096, true, false, 5)) failures += 1;
    }
    if (p_wmma_nn == null and p_wmma_nt == null) {
        outPrint("[5a] WMMA FP16 GEMM       : SKIPPED (VK_KHR_cooperative_matrix FP16->F32 unavailable)\n", .{});
    }
    if (!try benchGemmF16(a, ctx, p_simd, "SIMD FP16 GEMM", 2048, 2048, 2048, true, true, 3)) failures += 1;

    // 6. Q4/QK4 Prefill GEMM (M=64 & M=256) and Fused BF16 WMMA Prefill (M=256).
    if (!try benchPrefillQ4(a, ctx, p_wmma_q4, 64, 4096, 4096)) failures += 1;
    if (p_wmma_q4) |pwq| {
        if (!try benchWmmaQ4Only(a, ctx, pwq, 256, 4096, 4096)) failures += 1;
    }
    if (p_wmma_qk4) |pwqk| {
        if (!try benchWmmaQk4(a, ctx, pwqk, 256, 4096, 4096)) failures += 1;
    }
    if (p_wmma_bf16) |pwbf| {
        if (!try benchWmmaBf16(a, ctx, pwbf, 256, 4096, 4096)) failures += 1;
    }

    // 7. Zero-copy VK_EXT_external_memory_host verification + Dedicated DMA Transfer Queue bandwidth.
    if (!try benchExtHostAndDma(a, ctx)) failures += 1;

    // 8. Transformer op correctness checks + GQA decode bandwidth benchmark.
    const spv_gqa_dec = try kops.buildGqaDecodeAttn(a);
    defer a.free(spv_gqa_dec);
    const p_gqa_dec = try ctx.createPipeline(spv_gqa_dec, "gqa_decode_attn", true);
    defer ctx.destroyPipeline(p_gqa_dec);

    if (!try verifyTransformerOps(a, ctx, p_gqa_dec)) failures += 1;
    if (!try benchGqaDecodeAttn(a, ctx, p_gqa_dec, 8, 2, 256, 512)) failures += 1;

    // 9b. Inkling-2 MoE expert-bucket sort: fused 2-dispatch vs 3-dispatch par_bucket.
    if (!try benchMoeBucketParFold(a, ctx)) failures += 1;

    // 10. Live RDNA ISA + VGPR/SGPR/LDS disassembly dump.
    dumpIsaSection(a, ctx, p_gemv_q4, p_gemv_f16, p_wmma_nt, p_wmma_q4, p_wmma_qk4_m16, p_gqa_dec, dump_isa);

    outPrint("========================================================================\n", .{});
    outPrint("Benchmark Summary: {s} ({d} failure(s))\n", .{ if (failures == 0) "ALL PASSED" else "FAILED", failures });
    outPrint("========================================================================\n", .{});
    return if (failures == 0) 0 else 1;
}

pub fn benchGemvDense(a: std.mem.Allocator, ctx: *gpu.Context, pipe: gpu.Pipeline, is_bf16: bool, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(if (is_bf16) 0xB16B00B5 else 0xF16CAFE1);
    const x_host = try a.alloc(f32, k);
    defer a.free(x_host);
    for (x_host) |*v| v.* = randF32(&rng, -0.5, 0.5);

    const w_elems: usize = @as(usize, n) * @as(usize, k);
    const w_host = try a.alloc(u16, w_elems);
    defer a.free(w_host);
    for (w_host) |*v| {
        const rf = randF32(&rng, -0.25, 0.25);
        v.* = if (is_bf16) f32ToBf16(rf) else f32ToF16Bits(rf);
    }

    const x_buf = try ctx.allocDeviceBuffer(@as(usize, k) * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_elems * 2);
    defer ctx.freeBuffer(w_buf);
    const y_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));

    const gx = ceilDiv(n, kmath.GEMV_ROWS_PER_WG);
    // Warmup.
    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(y_buf, 0, 2);
        enc.setU32Pair(k, n, 3);
        enc.dispatchGroups(gx, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    // GPU timestamped benchmark.
    const iters: u32 = 20;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(pipe);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(y_buf, 0, 2);
        enc.setU32Pair(k, n, 3);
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
    const bytes: f64 = @floatFromInt(w_elems * 2 + @as(usize, k) * 4 + @as(usize, n) * 4);
    const gbps = if (avg_ns > 0.0) bytes / avg_ns else 0.0;

    const y_host = try a.alloc(f32, n);
    defer a.free(y_host);
    try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));

    var max_err: f32 = 0.0;
    const step: usize = @max(@as(usize, 1), @as(usize, n) / 128);
    var row: usize = 0;
    while (row < n) : (row += step) {
        var acc: f64 = 0.0;
        const w_row = w_host[row * k ..][0..k];
        for (0..k) |j| {
            const wv: f64 = if (is_bf16) bf16ToF32(w_row[j]) else f16BitsToF32(w_row[j]);
            acc += wv * @as(f64, x_host[j]);
        }
        const err = @abs(y_host[row] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }

    const ok = max_err < 1e-3 and std.math.isFinite(max_err);
    const tag = if (is_bf16) "[2] BF16 GEMV" else "[1] FP16 GEMV";
    outPrint("{s:<24} ({d}x{d}): {d:6.3} ms | {d:6.1} GB/s | max_err={e:.2} [{s}]\n", .{
        tag, n, k, avg_ms, gbps, max_err, passStr(ok),
    });
    return ok;
}

pub fn benchGemvQ4(a: std.mem.Allocator, ctx: *gpu.Context, pipe: gpu.Pipeline, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0x9464_0001);
    const gs: usize = 64;
    const groups = k / gs;
    const k_words = k / 8;

    const x_host = try a.alloc(f32, k);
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

    const x_buf = try ctx.allocDeviceBuffer(@as(usize, k) * 4);
    defer ctx.freeBuffer(x_buf);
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
        enc.setPipeline(pipe);
        enc.setBuffer(x_buf, 0, 0);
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
        enc.setPipeline(pipe);
        enc.setBuffer(x_buf, 0, 0);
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

    const y_host = try a.alloc(f32, n);
    defer a.free(y_host);
    try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));

    var max_err: f32 = 0.0;
    const step: usize = @max(@as(usize, 1), @as(usize, n) / 128);
    var row: usize = 0;
    while (row < n) : (row += step) {
        var acc: f64 = 0.0;
        const w_row = w_host[row * k_words ..][0..k_words];
        const s_row = s_host[row * groups ..][0..groups];
        const b_row = b_host[row * groups ..][0..groups];
        for (0..k_words) |wi| {
            const word = w_row[wi];
            const g = (wi * 8) / gs;
            const sc: f64 = bf16ToF32(s_row[g]);
            const bi: f64 = bf16ToF32(b_row[g]);
            for (0..8) |ni| {
                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                acc += (q * sc + bi) * @as(f64, x_host[wi * 8 + ni]);
            }
        }
        const err = @abs(y_host[row] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }

    const ok = max_err < 1e-3 and std.math.isFinite(max_err);
    outPrint("[3] Q4 Affine g64 GEMV   ({d}x{d}): {d:6.3} ms | {d:6.1} GB/s raw ({d:6.1} GB/s FP16-eq) | max_err={e:.2} [{s}]\n", .{
        n, k, avg_ms, raw_gbps, eq_gbps, max_err, passStr(ok),
    });
    return ok;
}
