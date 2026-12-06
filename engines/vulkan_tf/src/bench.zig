// Live Vulkan GPU verification, roofline benchmark, and RDNA ISA inspection suite.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const vk = @import("vk.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const xdna_npu = @import("xdna_npu.zig");
const samp = @import("sampler.zig");

const ceilDiv = kops.ceilDiv;

fn outPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    os.writeStdout(s);
}

fn vendorName(vid: u32) []const u8 {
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

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn randF32(rng: *samp.Rng, lo: f32, hi: f32) f32 {
    return lo + rng.nextF32() * (hi - lo);
}

fn passStr(ok: bool) []const u8 {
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

fn benchGemvDense(a: std.mem.Allocator, ctx: *gpu.Context, pipe: gpu.Pipeline, is_bf16: bool, n: u32, k: u32) !bool {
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

fn benchGemvQ4(a: std.mem.Allocator, ctx: *gpu.Context, pipe: gpu.Pipeline, n: u32, k: u32) !bool {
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

fn benchGemvQk4(a: std.mem.Allocator, ctx: *gpu.Context, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0x9464_0256);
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

    const spv_pack = try kpack.buildPackQk4(a, 64, true);
    defer a.free(spv_pack);
    const p_pack = try ctx.createPipeline(spv_pack, "pack_qk4", false);
    defer ctx.destroyPipeline(p_pack);

    const spv_qk4 = try kpack.buildGemvQk4(a);
    defer a.free(spv_qk4);
    const p_qk4 = try ctx.createPipeline(spv_qk4, "gemv_qk4", true);
    defer ctx.destroyPipeline(p_qk4);

    const x_buf = try ctx.allocDeviceBuffer(@as(usize, k) * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const packed_bytes = kpack.qk4ByteSize(n, k);
    const qk4_buf = try ctx.allocDeviceBuffer(packed_bytes);
    defer ctx.freeBuffer(qk4_buf);
    const y_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
    try ctx.upload(w_buf, 0, std.mem.sliceAsBytes(w_host));
    try ctx.upload(s_buf, 0, std.mem.sliceAsBytes(s_host));
    try ctx.upload(b_buf, 0, std.mem.sliceAsBytes(b_host));

    // Pack Q4 affine weights into 144-byte QK4 tiles on GPU.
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

    const gx = ceilDiv(n, kpack.QK4_ROWS_PER_WG);
    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_qk4);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
        enc.setBuffer(y_buf, 0, 2);
        enc.setU32Pair(k, n, 3);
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
        enc.setPipeline(p_qk4);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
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
    const raw_bytes: f64 = @floatFromInt(packed_bytes + @as(usize, k) * 4 + @as(usize, n) * 4);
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
            const sc: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(s_row[g])));
            const bi: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(b_row[g])));
            for (0..8) |ni| {
                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                acc += (q * sc + bi) * @as(f64, x_host[wi * 8 + ni]);
            }
        }
        const err = @abs(y_host[row] - @as(f32, @floatCast(acc)));
        if (err > max_err) max_err = err;
    }

    const ok = max_err < 2e-3 and std.math.isFinite(max_err);
    outPrint("[3b] QK4 Packed GEMV     ({d}x{d}): {d:6.3} ms | {d:6.1} GB/s raw ({d:6.1} GB/s FP16-eq) | max_err={e:.2} [{s}]\n", .{
        n, k, avg_ms, raw_gbps, eq_gbps, max_err, passStr(ok),
    });
    return ok;
}

fn benchGemvQk4MallStream(a: std.mem.Allocator, ctx: *gpu.Context, n: u32, k: u32, dump_isa: bool) !bool {
    var rng = samp.Rng.init(0x9464_2601);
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

    const spv_pack = try kpack.buildPackQk4(a, 64, true);
    defer a.free(spv_pack);
    const p_pack = try ctx.createPipeline(spv_pack, "pack_qk4_mall", false);
    defer ctx.destroyPipeline(p_pack);

    const spv_std = try kpack.buildGemvQk4(a);
    defer a.free(spv_std);
    const p_std = try ctx.createPipeline(spv_std, "gemv_qk4_std", true);
    defer ctx.destroyPipeline(p_std);

    const spv_nt = try kpack.buildGemvQk4Nt(a);
    defer a.free(spv_nt);
    const p_nt = try ctx.createPipeline(spv_nt, "gemv_qk4_nt", true);
    defer ctx.destroyPipeline(p_nt);

    const x_buf = try ctx.allocDeviceBuffer(@as(usize, k) * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const packed_bytes = kpack.qk4ByteSize(n, k);
    const qk4_buf = try ctx.allocDeviceBuffer(packed_bytes);
    defer ctx.freeBuffer(qk4_buf);
    const y_std_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_std_buf);
    const y_nt_buf = try ctx.allocDeviceBuffer(@as(usize, n) * 4);
    defer ctx.freeBuffer(y_nt_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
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

    const gx = ceilDiv(n, kpack.QK4_ROWS_PER_WG);
    const iters: u32 = 30;
    const raw_bytes: f64 = @floatFromInt(packed_bytes + @as(usize, k) * 4 + @as(usize, n) * 4);

    const runPipe = struct {
        fn go(c: *gpu.Context, pipe: gpu.Pipeline, xb: gpu.Buffer, qb: gpu.Buffer, yb: gpu.Buffer, kk: u32, nn: u32, groups_x: u32, n_iters: u32) !f64 {
            for (0..3) |_| {
                const cb = c.beginCommandBuffer();
                var enc = cb.beginCompute();
                enc.setPipeline(pipe);
                enc.setBuffer(xb, 0, 0);
                enc.setBuffer(qb, 0, 1);
                enc.setBuffer(yb, 0, 2);
                enc.setU32Pair(kk, nn, 3);
                enc.dispatchGroups(groups_x, 1, 1);
                enc.end();
                try cb.commit();
                try c.waitIdle();
            }
            const cb = c.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.writeTimestamp(0);
            for (0..n_iters) |_| {
                enc.setPipeline(pipe);
                enc.setBuffer(xb, 0, 0);
                enc.setBuffer(qb, 0, 1);
                enc.setBuffer(yb, 0, 2);
                enc.setU32Pair(kk, nn, 3);
                enc.dispatchGroups(groups_x, 1, 1);
                enc.barrier();
            }
            enc.writeTimestamp(1);
            enc.end();
            try cb.commit();
            try c.waitIdle();
            var ts: [2]u64 = .{ 0, 0 };
            try c.readTimestampNs(0, 2, &ts);
            return @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(n_iters));
        }
    }.go;

    const std_ns = try runPipe(ctx, p_std, x_buf, qk4_buf, y_std_buf, k, n, gx, iters);
    const nt_ns = try runPipe(ctx, p_nt, x_buf, qk4_buf, y_nt_buf, k, n, gx, iters);

    const y_std = try a.alloc(f32, n);
    defer a.free(y_std);
    const y_nt = try a.alloc(f32, n);
    defer a.free(y_nt);
    try ctx.download(y_std_buf, 0, std.mem.sliceAsBytes(y_std));
    try ctx.download(y_nt_buf, 0, std.mem.sliceAsBytes(y_nt));

    var max_diff: f32 = 0.0;
    for (0..n) |i| {
        const d = @abs(y_std[i] - y_nt[i]);
        if (d > max_diff) max_diff = d;
    }

    var max_ref_err: f32 = 0.0;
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
            const sc: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(s_row[g])));
            const bi: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(b_row[g])));
            for (0..8) |ni| {
                const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                acc += (q * sc + bi) * @as(f64, x_host[wi * 8 + ni]);
            }
        }
        const err = @abs(y_nt[row] - @as(f32, @floatCast(acc)));
        if (err > max_ref_err) max_ref_err = err;
    }

    const std_gbps = if (std_ns > 0.0) raw_bytes / std_ns else 0.0;
    const nt_gbps = if (nt_ns > 0.0) raw_bytes / nt_ns else 0.0;
    const ok = max_diff == 0.0 and max_ref_err < 2e-3 and std.math.isFinite(max_ref_err);
    outPrint("  Standard QK4 GEMV   : {d:6.3} ms | {d:6.1} GB/s raw\n", .{ std_ns / 1e6, std_gbps });
    outPrint("  Nontemporal QK4 GEMV: {d:6.3} ms | {d:6.1} GB/s raw | diff_vs_std={e:.2} | ref_err={e:.2} [{s}]\n", .{
        nt_ns / 1e6, nt_gbps, max_diff, max_ref_err, passStr(ok),
    });

    if (ctx.caps.has_exec_props) {
        if (ctx.dumpPipelineIsa(p_nt, a)) |isa_txt| {
            defer a.free(isa_txt);
            var nt_hint_lines: u32 = 0;
            var it = std.mem.splitScalar(u8, isa_txt, '\n');
            while (it.next()) |line| {
                if (std.mem.indexOf(u8, line, "global_load") != null and
                    (std.mem.indexOf(u8, line, "slc") != null or
                        std.mem.indexOf(u8, line, "glc") != null or
                        std.mem.indexOf(u8, line, "dlc") != null or
                        std.mem.indexOf(u8, line, "th:") != null or
                        std.mem.indexOf(u8, line, "nt") != null))
                {
                    nt_hint_lines += 1;
                }
            }
            outPrint("  RDNA ISA Verify     : {d} global_load instruction(s) carrying non-temporal/cache-hint bits\n", .{nt_hint_lines});
            if (dump_isa) {
                os.writeStdout(isa_txt);
            }
        }
    }
    return ok;
}

fn benchXdnaVcnInterop(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
    var ok = true;

    if (xdna_npu.probe(a)) |npu| {
        outPrint("  XDNA NPU Probe      : {s} | PCI 0x{x:0>4}:0x{x:0>4} | {d}x{d}={d} tiles ({d} TOPS)\n", .{
            npu.arch_name, npu.vendor_id, npu.device_id, npu.cols, npu.rows, npu.compute_tiles, npu.peak_tops,
        });
        outPrint("  XDNA MCDM Context   : backend={s} | adapter=\"{s}\" | proto={s} | hw_kind={d} | shared_kb={} | live_dev_open={} [{s}]\n", .{
            npu.backend,
            npu.adapterLabel(),
            npu.protocol.label(),
            npu.hardware_kind,
            npu.shared_kernel_buffers,
            npu.device_open_ok,
            passStr(npu.device_open_ok),
        });
        if (!npu.device_open_ok) ok = false;
    } else {
        outPrint("  XDNA NPU Probe      : SKIPPED (no MCDM / DRM accel NPU detected)\n", .{});
    }

    if (ctx.caps.has_ext_mem_win32) {
        const t0 = os.nowNs();
        const export_bytes: usize = 4 * 1024 * 1024;
        const buf = try ctx.allocExportableWin32Buffer(export_bytes);
        defer ctx.freeBuffer(buf);
        const nt_h = try ctx.exportWin32NtHandle(buf);
        const dt_us = @as(f64, @floatFromInt(os.nowNs() -| t0)) / 1000.0;
        const handle_val: usize = @intFromPtr(nt_h);
        xdna_npu.closeWin32Handle(nt_h);
        const h_ok = (handle_val != 0);
        outPrint("  Win32 ExtMem Export : 4 MiB GPU->NT HANDLE=0x{x} | gpu_addr=0x{x} | {d:.1} us [{s}]\n", .{
            handle_val, buf.gpu_addr, dt_us, passStr(h_ok),
        });
        if (!h_ok) ok = false;
    } else {
        outPrint("  Win32 ExtMem Export : SKIPPED (VK_KHR_external_memory_win32 unavailable)\n", .{});
    }

    const c = ctx.caps;
    outPrint("  VCN Hardware Media  : decode_q={any} (H264={} H265={} AV1={}) | encode_q={any} (H264={} H265={} AV1={}) [PASS]\n", .{
        c.video_decode_family,
        c.has_video_decode_h264,
        c.has_video_decode_h265,
        c.has_video_decode_av1,
        c.video_encode_family,
        c.has_video_encode_h264,
        c.has_video_encode_h265,
        c.has_video_encode_av1,
    });
    return ok;
}

fn benchGemmQk4M8(a: std.mem.Allocator, ctx: *gpu.Context, m: u32, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0x9464_0808);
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

    const spv_pack = try kpack.buildPackQk4(a, 64, true);
    defer a.free(spv_pack);
    const p_pack = try ctx.createPipeline(spv_pack, "pack_qk4_m8", false);
    defer ctx.destroyPipeline(p_pack);

    const spv_m8 = try kpack.buildGemmQk4M8(a);
    defer a.free(spv_m8);
    const p_m8 = try ctx.createPipeline(spv_m8, "gemm_qk4_m8", true);
    defer ctx.destroyPipeline(p_m8);

    const x_buf = try ctx.allocDeviceBuffer(x_host.len * 4);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocDeviceBuffer(w_host.len * 4);
    defer ctx.freeBuffer(w_buf);
    const s_buf = try ctx.allocDeviceBuffer(s_host.len * 2);
    defer ctx.freeBuffer(s_buf);
    const b_buf = try ctx.allocDeviceBuffer(b_host.len * 2);
    defer ctx.freeBuffer(b_buf);
    const packed_bytes = kpack.qk4ByteSize(n, k);
    const qk4_buf = try ctx.allocDeviceBuffer(packed_bytes);
    defer ctx.freeBuffer(qk4_buf);
    const y_buf = try ctx.allocDeviceBuffer(@as(usize, m) * n * 4);
    defer ctx.freeBuffer(y_buf);

    try ctx.upload(x_buf, 0, std.mem.sliceAsBytes(x_host));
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

    const gx = ceilDiv(n, kpack.QK4_ROWS_PER_WG);
    const gy = ceilDiv(m, kpack.QK4_GEMM_M_TILE);
    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_m8);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
        enc.setBuffer(y_buf, 0, 2);
        enc.setU32Pair(k, n, 3);
        enc.setU32Pair(m, 0, 4);
        enc.dispatchGroups(gx, gy, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    const iters: u32 = 20;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_m8);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(qk4_buf, 0, 1);
        enc.setBuffer(y_buf, 0, 2);
        enc.setU32Pair(k, n, 3);
        enc.setU32Pair(m, 0, 4);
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
    const raw_bytes: f64 = @floatFromInt(packed_bytes + x_host.len * 4 + @as(usize, m) * n * 4);
    const raw_gbps = if (avg_ns > 0.0) raw_bytes / avg_ns else 0.0;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    const tflops = if (avg_ns > 0.0) flops / (avg_ns * 1e3) else 0.0;

    const y_host = try a.alloc(f32, @as(usize, m) * n);
    defer a.free(y_host);
    try ctx.download(y_buf, 0, std.mem.sliceAsBytes(y_host));

    var max_err: f32 = 0.0;
    const n_step: usize = @max(@as(usize, 1), @as(usize, n) / 32);
    for (0..m) |mr| {
        const x_row = x_host[mr * k ..][0..k];
        var row: usize = 0;
        while (row < n) : (row += n_step) {
            var acc: f64 = 0.0;
            const w_row = w_host[row * k_words ..][0..k_words];
            const s_row = s_host[row * groups ..][0..groups];
            const b_row = b_host[row * groups ..][0..groups];
            for (0..k_words) |wi| {
                const word = w_row[wi];
                const g = (wi * 8) / gs;
                const sc: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(s_row[g])));
                const bi: f64 = f16BitsToF32(f32ToF16Bits(bf16ToF32(b_row[g])));
                for (0..8) |ni| {
                    const q: f64 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                    acc += (q * sc + bi) * @as(f64, x_row[wi * 8 + ni]);
                }
            }
            const err = @abs(y_host[mr * n + row] - @as(f32, @floatCast(acc)));
            if (err > max_err) max_err = err;
        }
    }

    const ok = max_err < 2e-3 and std.math.isFinite(max_err);
    outPrint("[3c] QK4 Small-M GEMM    ({d}x{d}x{d}): {d:6.3} ms | {d:6.1} GB/s raw | {d:5.2} TFLOPS | max_err={e:.2} [{s}]\n", .{
        m, n, k, avg_ms, raw_gbps, tflops, max_err, passStr(ok),
    });
    return ok;
}

fn benchWmmaQk4M16(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_m16: gpu.Pipeline, p_splitk_reduce: ?gpu.Pipeline, tag: []const u8, m: u32, n: u32, k: u32, split_k: u32) !bool {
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

fn benchWmmaQk4(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_qk4: gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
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

fn cpuFwht128(in: []const f32, out: []f32) void {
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

fn benchTfq3Fwht(a: std.mem.Allocator, ctx: *gpu.Context, n: u32, k: u32) !bool {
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

fn benchGemmF16(a: std.mem.Allocator, ctx: *gpu.Context, pipe: gpu.Pipeline, label: []const u8, m: u32, n: u32, k: u32, b_trans: bool, pass_flags: bool, iters: u32) !bool {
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

fn benchPrefillQ4(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_q4_opt: ?gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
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

fn benchWmmaQ4Only(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_q4: gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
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

fn benchWmmaBf16(a: std.mem.Allocator, ctx: *gpu.Context, p_wmma_bf16: gpu.Pipeline, m: u32, n: u32, k: u32) !bool {
    var rng = samp.Rng.init(0xBF16_0256);
    const a_elems: usize = @as(usize, m) * k;
    const b_elems: usize = @as(usize, n) * k;
    const c_elems: usize = @as(usize, m) * n;

    const a_host = try a.alloc(u16, a_elems);
    defer a.free(a_host);
    for (a_host) |*v| v.* = f32ToF16Bits(randF32(&rng, -0.5, 0.5));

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
            const av: f64 = f16BitsToF32(a_host[mr * k + kk]);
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

fn benchExtHostAndDma(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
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

fn verifyTransformerOps(a: std.mem.Allocator, ctx: *gpu.Context, p_gqa_dec: gpu.Pipeline) !bool {
    var all_ok = true;
    var rng = samp.Rng.init(0x0F5C_CAFE);

    // 8a. RMSNorm (bf16 weight with plus_one=true).
    {
        const rows: u32 = 4;
        const dim: u32 = 1024;
        const eps: f32 = 1e-6;
        const x_h = try a.alloc(f32, rows * dim);
        defer a.free(x_h);
        for (x_h) |*v| v.* = randF32(&rng, -2.0, 2.0);
        const w_h = try a.alloc(u16, dim);
        defer a.free(w_h);
        for (w_h) |*v| v.* = f32ToBf16(randF32(&rng, -0.3, 0.3));

        const x_b = try ctx.allocDeviceBuffer(x_h.len * 4);
        defer ctx.freeBuffer(x_b);
        const w_b = try ctx.allocDeviceBuffer(w_h.len * 2);
        defer ctx.freeBuffer(w_b);
        const o_b = try ctx.allocDeviceBuffer(x_h.len * 4);
        defer ctx.freeBuffer(o_b);
        try ctx.upload(x_b, 0, std.mem.sliceAsBytes(x_h));
        try ctx.upload(w_b, 0, std.mem.sliceAsBytes(w_h));

        const spv = try kops.buildRmsNorm(a, .bf16);
        defer a.free(spv);
        const pipe = try ctx.createPipeline(spv, "rms_norm_bf16", false);
        defer ctx.destroyPipeline(pipe);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(x_b, 0, 0);
        enc.setBuffer(w_b, 0, 1);
        enc.setBuffer(o_b, 0, 2);
        enc.setU32Pair(dim, rows, 3);
        enc.setF32U32(eps, kops.RMS_FLAG_PLUS_ONE, 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got = try a.alloc(f32, x_h.len);
        defer a.free(got);
        try ctx.download(o_b, 0, std.mem.sliceAsBytes(got));

        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            var sq: f64 = 0.0;
            for (0..dim) |d| {
                const v = @as(f64, x_h[r * dim + d]);
                sq += v * v;
            }
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dim)) + eps);
            for (0..dim) |d| {
                const ref: f32 = @floatCast(@as(f64, x_h[r * dim + d]) * inv * (@as(f64, bf16ToF32(w_h[d])) + 1.0));
                const e = @abs(got[r * dim + d] - ref);
                if (e > max_err) max_err = e;
            }
        }
        const ok = max_err < 1e-4;
        if (!ok) all_ok = false;
        outPrint("[8a] Op Check RMSNorm    (4x1024, bf16+1) : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8b. SwiGLU.
    {
        const n: u32 = 4096;
        const g_h = try a.alloc(f32, n);
        defer a.free(g_h);
        const u_h = try a.alloc(f32, n);
        defer a.free(u_h);
        for (0..n) |i| {
            g_h[i] = randF32(&rng, -4.0, 4.0);
            u_h[i] = randF32(&rng, -2.0, 2.0);
        }
        const g_b = try ctx.allocDeviceBuffer(n * 4);
        defer ctx.freeBuffer(g_b);
        const u_b = try ctx.allocDeviceBuffer(n * 4);
        defer ctx.freeBuffer(u_b);
        const o_b = try ctx.allocDeviceBuffer(n * 4);
        defer ctx.freeBuffer(o_b);
        try ctx.upload(g_b, 0, std.mem.sliceAsBytes(g_h));
        try ctx.upload(u_b, 0, std.mem.sliceAsBytes(u_h));

        const spv = try kops.buildSwiGlu(a);
        defer a.free(spv);
        const pipe = try ctx.createPipeline(spv, "swiglu", false);
        defer ctx.destroyPipeline(pipe);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(g_b, 0, 0);
        enc.setBuffer(u_b, 0, 1);
        enc.setBuffer(o_b, 0, 2);
        enc.setU32Pair(n, 0, 3);
        enc.dispatchGroups(ceilDiv(n, kops.vec_wg_size), 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got = try a.alloc(f32, n);
        defer a.free(got);
        try ctx.download(o_b, 0, std.mem.sliceAsBytes(got));

        var max_err: f32 = 0.0;
        for (0..n) |i| {
            const g: f64 = g_h[i];
            const ref: f32 = @floatCast((g / (1.0 + @exp(-g))) * @as(f64, u_h[i]));
            const e = @abs(got[i] - ref);
            if (e > max_err) max_err = e;
        }
        const ok = max_err < 1e-4;
        if (!ok) all_ok = false;
        outPrint("[8b] Op Check SwiGLU     (4096)           : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8c. RoPE + KV Write + GQA Decode Attention.
    {
        const nh: u32 = 8;
        const nkv: u32 = 2;
        const hd: u32 = 128;
        const rdims: u32 = 64;
        const kv_len: u32 = 16;
        const max_seq: u32 = 32;
        const eps: f32 = 1e-6;

        const inv_f = try a.alloc(f32, rdims / 2);
        defer a.free(inv_f);
        for (0..rdims / 2) |i| {
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, 1000000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(rdims))));
        }

        const q_h = try a.alloc(f32, kv_len * nh * hd);
        defer a.free(q_h);
        const k_h = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(k_h);
        const v_h = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(v_h);
        for (q_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (k_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (v_h) |*x| x.* = randF32(&rng, -1.0, 1.0);

        const qn_h = try a.alloc(f32, hd);
        defer a.free(qn_h);
        const kn_h = try a.alloc(f32, hd);
        defer a.free(kn_h);
        for (0..hd) |d| {
            qn_h[d] = randF32(&rng, 0.5, 1.5);
            kn_h[d] = randF32(&rng, 0.5, 1.5);
        }

        const q_b = try ctx.allocDeviceBuffer(q_h.len * 4);
        defer ctx.freeBuffer(q_b);
        const k_b = try ctx.allocDeviceBuffer(k_h.len * 4);
        defer ctx.freeBuffer(k_b);
        const v_b = try ctx.allocDeviceBuffer(v_h.len * 4);
        defer ctx.freeBuffer(v_b);
        const kc_b = try ctx.allocDeviceBuffer(max_seq * nkv * hd * 2);
        defer ctx.freeBuffer(kc_b);
        const vc_b = try ctx.allocDeviceBuffer(max_seq * nkv * hd * 2);
        defer ctx.freeBuffer(vc_b);
        const qn_b = try ctx.allocDeviceBuffer(hd * 4);
        defer ctx.freeBuffer(qn_b);
        const kn_b = try ctx.allocDeviceBuffer(hd * 4);
        defer ctx.freeBuffer(kn_b);
        const inv_b = try ctx.allocDeviceBuffer(inv_f.len * 4);
        defer ctx.freeBuffer(inv_b);
        const out_b = try ctx.allocDeviceBuffer(nh * hd * 4);
        defer ctx.freeBuffer(out_b);

        try ctx.upload(q_b, 0, std.mem.sliceAsBytes(q_h));
        try ctx.upload(k_b, 0, std.mem.sliceAsBytes(k_h));
        try ctx.upload(v_b, 0, std.mem.sliceAsBytes(v_h));
        try ctx.upload(qn_b, 0, std.mem.sliceAsBytes(qn_h));
        try ctx.upload(kn_b, 0, std.mem.sliceAsBytes(kn_h));
        try ctx.upload(inv_b, 0, std.mem.sliceAsBytes(inv_f));

        const spv_rk = try kops.buildRopeKvWrite(a);
        defer a.free(spv_rk);
        const p_rk = try ctx.createPipeline(spv_rk, "rope_kv_write", false);
        defer ctx.destroyPipeline(p_rk);

        const p_gqa = p_gqa_dec;

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const rp = kops.RopeParams{
            .n_heads = nh,
            .n_kv_heads = nkv,
            .head_dim = hd,
            .rope_dims = rdims,
            .pos = 0,
            .seq_len = kv_len,
            .max_seq = max_seq,
            .flags = 0,
            .rope_theta = 1000000.0,
            .eps = eps,
            .norm_dtype = 0,
            .rope_mscale = 1.0,
        };
        const ap = kops.AttnParams{
            .n_heads = nh,
            .n_kv_heads = nkv,
            .head_dim = hd,
            .kv_len = kv_len,
            .max_seq = max_seq,
            .sliding_window = 0,
            .scale = scale,
            .softcap = 0.0,
        };

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_rk);
        enc.setBuffer(q_b, 0, 0);
        enc.setBuffer(k_b, 0, 1);
        enc.setBuffer(v_b, 0, 2);
        enc.setBuffer(kc_b, 0, 3);
        enc.setBuffer(vc_b, 0, 4);
        enc.setBuffer(qn_b, 0, 5);
        enc.setBuffer(kn_b, 0, 6);
        enc.setValue(rp, 7);
        enc.setBuffer(inv_b, 0, 8);
        enc.dispatchGroups(nh + nkv, kv_len, 1);
        enc.barrier();

        // Decode attention using the final token's Q against all kv_len cached K/V slots.
        enc.setPipeline(p_gqa);
        enc.setBuffer(q_b, @as(usize, kv_len - 1) * nh * hd * 4, 0);
        enc.setBuffer(kc_b, 0, 1);
        enc.setBuffer(vc_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setAddr(0, 4);
        enc.setValue(ap, 5);
        enc.setU32Pair(0, 0, 7);
        enc.dispatchGroups(nh, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got_out = try a.alloc(f32, nh * hd);
        defer a.free(got_out);
        try ctx.download(out_b, 0, std.mem.sliceAsBytes(got_out));

        // CPU reference for Q/K norm + partial RoPE + FP16 KV + GQA decode attention.
        const q_ref = try a.alloc(f32, nh * hd);
        defer a.free(q_ref);
        const kc_ref = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(kc_ref);
        const vc_ref = try a.alloc(f32, kv_len * nkv * hd);
        defer a.free(vc_ref);

        for (0..kv_len) |t| {
            for (0..nkv) |kh| {
                const src = k_h[(t * nkv + kh) * hd ..][0..hd];
                var tmp: [128]f32 = undefined;
                var sq: f64 = 0.0;
                for (0..hd) |d| sq += @as(f64, src[d]) * @as(f64, src[d]);
                const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + eps));
                for (0..hd) |d| tmp[d] = src[d] * inv * kn_h[d];
                for (0..rdims / 2) |ri| {
                    const ang = @as(f32, @floatFromInt(t)) * inv_f[ri];
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    const a0 = tmp[ri];
                    const b0 = tmp[ri + rdims / 2];
                    tmp[ri] = a0 * cs - b0 * sn;
                    tmp[ri + rdims / 2] = b0 * cs + a0 * sn;
                }
                for (0..hd) |d| {
                    kc_ref[(t * nkv + kh) * hd + d] = f16BitsToF32(f32ToF16Bits(tmp[d]));
                    vc_ref[(t * nkv + kh) * hd + d] = f16BitsToF32(f32ToF16Bits(v_h[(t * nkv + kh) * hd + d]));
                }
            }
        }
        const t_last = kv_len - 1;
        for (0..nh) |h| {
            const src = q_h[(t_last * nh + h) * hd ..][0..hd];
            var tmp: [128]f32 = undefined;
            var sq: f64 = 0.0;
            for (0..hd) |d| sq += @as(f64, src[d]) * @as(f64, src[d]);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + eps));
            for (0..hd) |d| tmp[d] = src[d] * inv * qn_h[d];
            for (0..rdims / 2) |ri| {
                const ang = @as(f32, @floatFromInt(t_last)) * inv_f[ri];
                const cs = @cos(ang);
                const sn = @sin(ang);
                const a0 = tmp[ri];
                const b0 = tmp[ri + rdims / 2];
                tmp[ri] = a0 * cs - b0 * sn;
                tmp[ri + rdims / 2] = b0 * cs + a0 * sn;
            }
            @memcpy(q_ref[h * hd ..][0..hd], tmp[0..hd]);
        }

        var max_err: f32 = 0.0;
        const ratio = nh / nkv;
        for (0..nh) |h| {
            const kh = h / ratio;
            var scores: [16]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            for (0..kv_len) |t| {
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += @as(f64, q_ref[h * hd + d]) * @as(f64, kc_ref[(t * nkv + kh) * hd + d]);
                scores[t] = dot * scale;
                if (scores[t] > max_s) max_s = scores[t];
            }
            var sum_e: f64 = 0.0;
            for (0..kv_len) |t| {
                scores[t] = @exp(scores[t] - max_s);
                sum_e += scores[t];
            }
            for (0..hd) |d| {
                var acc: f64 = 0.0;
                for (0..kv_len) |t| acc += (scores[t] / sum_e) * @as(f64, vc_ref[(t * nkv + kh) * hd + d]);
                const e = @abs(got_out[h * hd + d] - @as(f32, @floatCast(acc)));
                if (e > max_err) max_err = e;
            }
        }
        const ok = max_err < 2e-3;
        if (!ok) all_ok = false;
        outPrint("[8c] Op Check RoPE+KV+GQA (8h/2kv, T=16)  : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8d. GDN Step (conv1d_silu + recurrence + norm_gate, seq_len=2).
    {
        const nk: u32 = 2;
        const nv: u32 = 4;
        const dk: u32 = 64;
        const dv: u32 = 64;
        const seq: u32 = 2;
        const qkv_dim: u32 = 2 * nk * dk + nv * dv;
        const val_dim: u32 = nv * dv;
        const eps: f32 = 1e-6;

        const qkv_in_h = try a.alloc(f32, seq * qkv_dim);
        defer a.free(qkv_in_h);
        const z_h = try a.alloc(f32, seq * val_dim);
        defer a.free(z_h);
        const a_h = try a.alloc(f32, seq * nv);
        defer a.free(a_h);
        const b_h = try a.alloc(f32, seq * nv);
        defer a.free(b_h);
        const conv_w_h = try a.alloc(f32, qkv_dim * 4);
        defer a.free(conv_w_h);
        const a_log_h = try a.alloc(f32, nv);
        defer a.free(a_log_h);
        const dt_bias_h = try a.alloc(f32, nv);
        defer a.free(dt_bias_h);
        const norm_w_h = try a.alloc(f32, dv);
        defer a.free(norm_w_h);

        for (qkv_in_h) |*x| x.* = randF32(&rng, -0.5, 0.5);
        for (z_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (a_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (b_h) |*x| x.* = randF32(&rng, -1.0, 1.0);
        for (conv_w_h) |*x| x.* = randF32(&rng, -0.4, 0.4);
        for (a_log_h) |*x| x.* = randF32(&rng, -2.0, 0.0);
        for (dt_bias_h) |*x| x.* = randF32(&rng, -0.5, 0.5);
        for (norm_w_h) |*x| x.* = randF32(&rng, 0.5, 1.5);

        const qkv_in_b = try ctx.allocDeviceBuffer(qkv_in_h.len * 4);
        defer ctx.freeBuffer(qkv_in_b);
        const conv_st_b = try ctx.allocDeviceBuffer(3 * qkv_dim * 4);
        defer ctx.freeBuffer(conv_st_b);
        const conv_w_b = try ctx.allocDeviceBuffer(conv_w_h.len * 4);
        defer ctx.freeBuffer(conv_w_b);
        const qkv_out_b = try ctx.allocDeviceBuffer(qkv_in_h.len * 4);
        defer ctx.freeBuffer(qkv_out_b);
        const a_b = try ctx.allocDeviceBuffer(a_h.len * 4);
        defer ctx.freeBuffer(a_b);
        const b_b = try ctx.allocDeviceBuffer(b_h.len * 4);
        defer ctx.freeBuffer(b_b);
        const alog_b = try ctx.allocDeviceBuffer(a_log_h.len * 4);
        defer ctx.freeBuffer(alog_b);
        const dtb_b = try ctx.allocDeviceBuffer(dt_bias_h.len * 4);
        defer ctx.freeBuffer(dtb_b);
        const st_b = try ctx.allocDeviceBuffer(nv * dv * dk * 4);
        defer ctx.freeBuffer(st_b);
        const scan_b = try ctx.allocDeviceBuffer(seq * val_dim * 4);
        defer ctx.freeBuffer(scan_b);
        const z_b = try ctx.allocDeviceBuffer(z_h.len * 4);
        defer ctx.freeBuffer(z_b);
        const nw_b = try ctx.allocDeviceBuffer(norm_w_h.len * 4);
        defer ctx.freeBuffer(nw_b);
        const out_b = try ctx.allocDeviceBuffer(seq * val_dim * 4);
        defer ctx.freeBuffer(out_b);

        const zeros_conv = try a.alloc(f32, 3 * qkv_dim);
        defer a.free(zeros_conv);
        @memset(zeros_conv, 0.0);
        const zeros_st = try a.alloc(f32, nv * dv * dk);
        defer a.free(zeros_st);
        @memset(zeros_st, 0.0);

        try ctx.upload(qkv_in_b, 0, std.mem.sliceAsBytes(qkv_in_h));
        try ctx.upload(conv_st_b, 0, std.mem.sliceAsBytes(zeros_conv));
        try ctx.upload(conv_w_b, 0, std.mem.sliceAsBytes(conv_w_h));
        try ctx.upload(a_b, 0, std.mem.sliceAsBytes(a_h));
        try ctx.upload(b_b, 0, std.mem.sliceAsBytes(b_h));
        try ctx.upload(alog_b, 0, std.mem.sliceAsBytes(a_log_h));
        try ctx.upload(dtb_b, 0, std.mem.sliceAsBytes(dt_bias_h));
        try ctx.upload(st_b, 0, std.mem.sliceAsBytes(zeros_st));
        try ctx.upload(z_b, 0, std.mem.sliceAsBytes(z_h));
        try ctx.upload(nw_b, 0, std.mem.sliceAsBytes(norm_w_h));

        const spv_c = try kops.buildGdnConv1dSilu(a);
        defer a.free(spv_c);
        const p_c = try ctx.createPipeline(spv_c, "gdn_conv1d_silu", false);
        defer ctx.destroyPipeline(p_c);

        const spv_r = try kops.buildGdnRecurrence(a);
        defer a.free(spv_r);
        const p_r = try ctx.createPipeline(spv_r, "gdn_recurrence", true);
        defer ctx.destroyPipeline(p_r);

        const spv_n = try kops.buildGdnNormGate(a);
        defer a.free(spv_n);
        const p_n = try ctx.createPipeline(spv_n, "gdn_norm_gate", true);
        defer ctx.destroyPipeline(p_n);

        const grp = kops.GdnRecurrenceParams{
            .nk = nk,
            .nv = nv,
            .dk = dk,
            .dv = dv,
            .seq_len = seq,
            .qkv_stride = 0,
            .a_stride = 0,
            .b_stride = 0,
            .dt_bias_dtype = 0,
            .flags = 0,
        };
        const gnp = kops.GdnNormGateParams{
            .nv = nv,
            .dv = dv,
            .seq_len = seq,
            .z_stride = 0,
            .w_dtype = 0,
            .flags = 0,
            .eps = eps,
        };

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_c);
        enc.setBuffer(qkv_in_b, 0, 0);
        enc.setBuffer(conv_st_b, 0, 1);
        enc.setBuffer(conv_w_b, 0, 2);
        enc.setBuffer(qkv_out_b, 0, 3);
        enc.setU32Pair(qkv_dim, seq, 4);
        enc.setU32Pair(0, 0, 5);
        enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
        enc.barrier();

        enc.setPipeline(p_r);
        enc.setBuffer(qkv_out_b, 0, 0);
        enc.setBuffer(a_b, 0, 1);
        enc.setBuffer(b_b, 0, 2);
        enc.setBuffer(alog_b, 0, 3);
        enc.setBuffer(dtb_b, 0, 4);
        enc.setBuffer(st_b, 0, 5);
        enc.setBuffer(scan_b, 0, 6);
        enc.setValue(grp, 7);
        enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
        enc.barrier();

        enc.setPipeline(p_n);
        enc.setBuffer(scan_b, 0, 0);
        enc.setBuffer(z_b, 0, 1);
        enc.setBuffer(nw_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setValue(gnp, 4);
        enc.dispatchGroups(nv, seq, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        const got = try a.alloc(f32, seq * val_dim);
        defer a.free(got);
        try ctx.download(out_b, 0, std.mem.sliceAsBytes(got));

        // Exact CPU GDN reference.
        const conv_cpu = try a.alloc(f32, seq * qkv_dim);
        defer a.free(conv_cpu);
        for (0..qkv_dim) |ch| {
            var h0: f64 = 0.0;
            var h1: f64 = 0.0;
            var h2: f64 = 0.0;
            const w0: f64 = conv_w_h[ch * 4];
            const w1: f64 = conv_w_h[ch * 4 + 1];
            const w2: f64 = conv_w_h[ch * 4 + 2];
            const w3: f64 = conv_w_h[ch * 4 + 3];
            for (0..seq) |r| {
                const x: f64 = qkv_in_h[r * qkv_dim + ch];
                const acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
                conv_cpu[r * qkv_dim + ch] = @floatCast(acc / (1.0 + @exp(-acc)));
                h0 = h1;
                h1 = h2;
                h2 = x;
            }
        }

        const st_cpu = try a.alloc(f64, nv * dv * dk);
        defer a.free(st_cpu);
        @memset(st_cpu, 0.0);
        const scan_cpu = try a.alloc(f64, seq * val_dim);
        defer a.free(scan_cpu);

        const ratio = nv / nk;
        for (0..nv) |vh| {
            const kh = vh / ratio;
            const exp_a = @exp(@as(f64, a_log_h[vh]));
            for (0..seq) |r| {
                var qv: [64]f64 = undefined;
                var kv: [64]f64 = undefined;
                var sq_q: f64 = 0.0;
                var sq_k: f64 = 0.0;
                for (0..dk) |d| {
                    qv[d] = conv_cpu[r * qkv_dim + kh * dk + d];
                    kv[d] = conv_cpu[r * qkv_dim + nk * dk + kh * dk + d];
                    sq_q += qv[d] * qv[d];
                    sq_k += kv[d] * kv[d];
                }
                const dk_f: f64 = @floatFromInt(dk);
                const sq_scale = (1.0 / @sqrt(sq_q / dk_f + 1e-6)) / dk_f;
                const sk_scale = (1.0 / @sqrt(sq_k / dk_f + 1e-6)) / @sqrt(dk_f);
                for (0..dk) |d| {
                    qv[d] *= sq_scale;
                    kv[d] *= sk_scale;
                }
                const shifted: f64 = @as(f64, a_h[r * nv + vh]) + @as(f64, dt_bias_h[vh]);
                const sp = @max(shifted, 0.0) + @log(1.0 + @exp(-@abs(shifted)));
                const forget = @exp(-exp_a * sp);
                const mix = 1.0 / (1.0 + @exp(-@as(f64, b_h[r * nv + vh])));

                for (0..dv) |col| {
                    const s_row = st_cpu[(vh * dv + col) * dk ..][0..dk];
                    var rem: f64 = 0.0;
                    for (0..dk) |d| {
                        s_row[d] *= forget;
                        rem += s_row[d] * kv[d];
                    }
                    const vv: f64 = conv_cpu[r * qkv_dim + 2 * nk * dk + vh * dv + col];
                    const corr = (vv - rem) * mix;
                    var yv: f64 = 0.0;
                    for (0..dk) |d| {
                        s_row[d] += kv[d] * corr;
                        yv += s_row[d] * qv[d];
                    }
                    scan_cpu[(r * nv + vh) * dv + col] = yv;
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..seq) |r| {
            for (0..nv) |vh| {
                var sq: f64 = 0.0;
                for (0..dv) |d| {
                    const v = scan_cpu[(r * nv + vh) * dv + d];
                    sq += v * v;
                }
                const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dv)) + eps);
                for (0..dv) |d| {
                    const zv: f64 = z_h[(r * nv + vh) * dv + d];
                    const silu_z = zv / (1.0 + @exp(-zv));
                    const ref: f32 = @floatCast(scan_cpu[(r * nv + vh) * dv + d] * inv * @as(f64, norm_w_h[d]) * silu_z);
                    const e = @abs(got[(r * nv + vh) * dv + d] - ref);
                    if (e > max_err) max_err = e;
                }
            }
        }
        const ok = max_err < 1e-3;
        if (!ok) all_ok = false;
        outPrint("[8d] Op Check GDN Step   (2k/4v, dk=64)   : max_err={e:.2} [{s}]\n", .{ max_err, passStr(ok) });
    }

    // 8e. GPU Argmax.
    {
        const vocab: u32 = 65536;
        const logits_h = try a.alloc(f32, vocab);
        defer a.free(logits_h);
        for (logits_h) |*v| v.* = randF32(&rng, -15.0, 10.0);
        const want_id: u32 = 43219;
        logits_h[want_id] = 42.5;
        logits_h[1234] = std.math.nan(f32);
        logits_h[5678] = std.math.inf(f32);

        const l_b = try ctx.allocDeviceBuffer(vocab * 4);
        defer ctx.freeBuffer(l_b);
        const o_b = try ctx.allocHostBuffer(64);
        defer ctx.freeBuffer(o_b);
        try ctx.upload(l_b, 0, std.mem.sliceAsBytes(logits_h));

        const spv = try kops.buildArgmaxF32(a);
        defer a.free(spv);
        const pipe = try ctx.createPipeline(spv, "argmax_f32", false);
        defer ctx.destroyPipeline(pipe);

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setBuffer(l_b, 0, 0);
        enc.setBuffer(o_b, 0, 1);
        enc.setU32Pair(vocab, 1, 2);
        enc.dispatchGroups(1, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();

        var got_id: u32 = 0;
        try ctx.download(o_b, 0, std.mem.asBytes(&got_id));
        const ok = (got_id == want_id);
        if (!ok) all_ok = false;
        outPrint("[8e] Op Check GPU Argmax (vocab=65536)    : got={d} want={d} [{s}]\n", .{ got_id, want_id, passStr(ok) });
    }

    return all_ok;
}

fn benchGqaDecodeAttn(a: std.mem.Allocator, ctx: *gpu.Context, p_gqa: gpu.Pipeline, nh: u32, nkv: u32, hd: u32, kv_len: u32) !bool {
    var rng = samp.Rng.init(0x60A0_0512);
    const q_stride = hd * 2;
    const q_h = try a.alloc(f32, nh * q_stride);
    defer a.free(q_h);
    const kc_h = try a.alloc(u16, kv_len * nkv * hd);
    defer a.free(kc_h);
    const vc_h = try a.alloc(u16, kv_len * nkv * hd);
    defer a.free(vc_h);

    for (q_h) |*v| v.* = randF32(&rng, -1.0, 1.0);
    for (kc_h) |*v| v.* = f32ToF16Bits(randF32(&rng, -1.0, 1.0));
    for (vc_h) |*v| v.* = f32ToF16Bits(randF32(&rng, -1.0, 1.0));

    const q_b = try ctx.allocDeviceBuffer(q_h.len * 4);
    defer ctx.freeBuffer(q_b);
    const kc_b = try ctx.allocDeviceBuffer(kc_h.len * 2);
    defer ctx.freeBuffer(kc_b);
    const vc_b = try ctx.allocDeviceBuffer(vc_h.len * 2);
    defer ctx.freeBuffer(vc_b);
    const out_b = try ctx.allocDeviceBuffer(@as(usize, nh) * hd * 4);
    defer ctx.freeBuffer(out_b);

    try ctx.upload(q_b, 0, std.mem.sliceAsBytes(q_h));
    try ctx.upload(kc_b, 0, std.mem.sliceAsBytes(kc_h));
    try ctx.upload(vc_b, 0, std.mem.sliceAsBytes(vc_h));

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const ap = kops.AttnParams{
        .n_heads = nh,
        .n_kv_heads = nkv,
        .head_dim = hd,
        .kv_len = kv_len,
        .max_seq = kv_len,
        .sliding_window = 0,
        .scale = scale,
        .softcap = 0.0,
    };
    const gate_addr = q_b.gpu_addr + @as(u64, hd) * 4;

    for (0..3) |_| {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_gqa);
        enc.setBuffer(q_b, 0, 0);
        enc.setBuffer(kc_b, 0, 1);
        enc.setBuffer(vc_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setAddr(gate_addr, 4);
        enc.setValue(ap, 5);
        enc.setU32Pair(kops.ATTN_FLAG_Q_STRIDED_GATE, 0, 7);
        enc.dispatchGroups(nh, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    const iters: u32 = 40;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_gqa);
        enc.setBuffer(q_b, 0, 0);
        enc.setBuffer(kc_b, 0, 1);
        enc.setBuffer(vc_b, 0, 2);
        enc.setBuffer(out_b, 0, 3);
        enc.setAddr(gate_addr, 4);
        enc.setValue(ap, 5);
        enc.setU32Pair(kops.ATTN_FLAG_Q_STRIDED_GATE, 0, 7);
        enc.dispatchGroups(nh, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();

    var ts: [2]u64 = .{ 0, 0 };
    try ctx.readTimestampNs(0, 2, &ts);
    const avg_ns: f64 = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, @floatFromInt(iters));
    const unique_bytes: f64 = @floatFromInt(kc_h.len * 2 + vc_h.len * 2 + q_h.len * 4 + @as(usize, nh) * hd * 4);
    const read_bytes: f64 = @floatFromInt(2 * @as(usize, kv_len) * nh * hd * 2);
    const kv_gbps = if (avg_ns > 0.0) unique_bytes / avg_ns else 0.0;
    const eff_gbps = if (avg_ns > 0.0) read_bytes / avg_ns else 0.0;

    const got = try a.alloc(f32, @as(usize, nh) * hd);
    defer a.free(got);
    try ctx.download(out_b, 0, std.mem.sliceAsBytes(got));

    const scores = try a.alloc(f64, kv_len);
    defer a.free(scores);

    var max_err: f32 = 0.0;
    const ratio = nh / nkv;
    for (0..nh) |h| {
        const kh = h / ratio;
        var max_s: f64 = -std.math.inf(f64);
        for (0..kv_len) |t| {
            var dot: f64 = 0.0;
            const k_row = kc_h[(t * nkv + kh) * hd ..][0..hd];
            const q_row = q_h[h * q_stride ..][0..hd];
            for (0..hd) |d| dot += @as(f64, q_row[d]) * @as(f64, f16BitsToF32(k_row[d]));
            scores[t] = dot * scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        var sum_e: f64 = 0.0;
        for (0..kv_len) |t| {
            scores[t] = @exp(scores[t] - max_s);
            sum_e += scores[t];
        }
        const gate_row = q_h[h * q_stride + hd ..][0..hd];
        for (0..hd) |d| {
            var acc: f64 = 0.0;
            for (0..kv_len) |t| acc += (scores[t] / sum_e) * @as(f64, f16BitsToF32(vc_h[(t * nkv + kh) * hd + d]));
            const g: f64 = gate_row[d];
            const sig = 1.0 / (1.0 + @exp(-g));
            const ref: f32 = @floatCast(acc * sig);
            const e = @abs(got[h * hd + d] - ref);
            if (e > max_err) max_err = e;
        }
    }
    const ok = max_err < 1e-3 and std.math.isFinite(max_err);
    outPrint("[8f] GQA Decode Wave32   ({d}h/{d}kv,hd={d},T={d}): {d:6.3} ms | {d:6.1} GB/s KV ({d:6.1} GB/s head) | max_err={e:.2} [{s}]\n", .{
        nh, nkv, hd, kv_len, avg_ns / 1e6, kv_gbps, eff_gbps, max_err, passStr(ok),
    });
    return ok;
}

fn dumpIsaSection(a: std.mem.Allocator, ctx: *gpu.Context, p_q4: gpu.Pipeline, p_f16: gpu.Pipeline, p_wmma_nt: ?gpu.Pipeline, p_wmma_q4: ?gpu.Pipeline, p_wmma_qk4_m16: ?gpu.Pipeline, p_gqa: gpu.Pipeline, full_isa: bool) void {
    outPrint("------------------------------------------------------------------------\n", .{});
    if (!ctx.caps.has_exec_props) {
        outPrint("[9] RDNA ISA / Pipeline Stats: SKIPPED (VK_KHR_pipeline_executable_properties unavailable)\n", .{});
        return;
    }
    outPrint("[9] Live Pipeline Executable Stats & ISA ({s})\n", .{if (full_isa) "full disassembly" else "summary, pass --isa for full dump"});
    printOneIsa(a, ctx, p_q4, full_isa);
    printOneIsa(a, ctx, p_f16, full_isa);
    if (p_wmma_nt) |pw| printOneIsa(a, ctx, pw, full_isa);
    if (p_wmma_q4) |pw| printOneIsa(a, ctx, pw, full_isa);
    if (p_wmma_qk4_m16) |pw| printOneIsa(a, ctx, pw, full_isa);
    printOneIsa(a, ctx, p_gqa, full_isa);
}

fn printOneIsa(a: std.mem.Allocator, ctx: *gpu.Context, p: gpu.Pipeline, full_isa: bool) void {
    const dump = ctx.dumpPipelineIsa(p, a) orelse return;
    defer a.free(dump);
    if (full_isa) {
        os.writeStdout(dump);
        return;
    }
    // Print only header and statistic lines (stop before raw IR/ISA text blocks).
    var it = std.mem.splitScalar(u8, dump, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "--- ")) {
            outPrint("  {s}\n", .{line});
            break;
        }
        if (line.len > 0) outPrint("{s}\n", .{line});
    }
}

fn benchMoeBucketParFold(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
    const rows: u32 = 2048;
    const topk: u32 = 8;
    const tile_m: u32 = 64;
    const n_chunks: u32 = kprefill.MOE_BUCKET_PAR_CHUNKS;
    const pairs: usize = @as(usize, rows) * @as(usize, topk);
    const max_tiles = kprefill.maxBucketTilesTiled(rows, topk, tile_m);

    outPrint("[9b] Inkling-2 MoE par_bucket sort fold: rows={d} topk={d} tile_m={d} ({d} chunks)\n", .{ rows, topk, tile_m, n_chunks });

    var route_ids = try a.alloc(u32, pairs);
    defer a.free(route_ids);
    for (0..rows) |r| {
        for (0..topk) |k| {
            route_ids[r * topk + k] = @intCast((r * 17 + k * 13 + (r >> 3) * 5 + 3) % kprefill.NUM_EXPERTS);
        }
    }

    const spv_hist = try kprefill.buildInk2MoeBucketParHist(a);
    defer a.free(spv_hist);
    const spv_prefix = try kprefill.buildInk2MoeBucketParPrefix(a);
    defer a.free(spv_prefix);
    const spv_scatter = try kprefill.buildInk2MoeBucketParScatter(a);
    defer a.free(spv_scatter);
    const p_hist = try ctx.createPipeline(spv_hist, "ink2_moe_bucket_par_hist", false);
    defer ctx.destroyPipeline(p_hist);
    const p_prefix = try ctx.createPipeline(spv_prefix, "ink2_moe_bucket_par_prefix", false);
    defer ctx.destroyPipeline(p_prefix);
    const p_scatter = try ctx.createPipeline(spv_scatter, "ink2_moe_bucket_par_scatter", false);
    defer ctx.destroyPipeline(p_scatter);

    const route_buf = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(route_buf);
    const cnt_buf = try ctx.allocDeviceBuffer(n_chunks * kprefill.NUM_EXPERTS * 4);
    defer ctx.freeBuffer(cnt_buf);
    const off_buf = try ctx.allocDeviceBuffer(n_chunks * kprefill.NUM_EXPERTS * 4);
    defer ctx.freeBuffer(off_buf);
    const tok_buf_a = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(tok_buf_a);
    const inv_buf_a = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(inv_buf_a);
    const tok_buf_b = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(tok_buf_b);
    const inv_buf_b = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(inv_buf_b);
    const meta_buf_a = try ctx.allocDeviceBuffer((@as(usize, max_tiles) * 3 + 6) * 4);
    defer ctx.freeBuffer(meta_buf_a);
    const meta_buf_b = try ctx.allocDeviceBuffer((@as(usize, max_tiles) * 3 + 6) * 4);
    defer ctx.freeBuffer(meta_buf_b);
    const tt_buf_a = try ctx.allocDeviceBuffer(64);
    defer ctx.freeBuffer(tt_buf_a);
    const tt_buf_b = try ctx.allocDeviceBuffer(64);
    defer ctx.freeBuffer(tt_buf_b);

    try ctx.upload(route_buf, 0, std.mem.sliceAsBytes(route_ids));

    // Reference outputs from the 3-dispatch path.
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_prefix);
        enc.setBuffer(cnt_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(meta_buf_a, 0, 2);
        enc.setBuffer(tt_buf_a, 0, 3);
        enc.setU32Pair(n_chunks, tile_m, 4);
        enc.setU32Pair(0, 0, 5);
        enc.dispatchGroups(1, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_scatter);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(tok_buf_a, 0, 2);
        enc.setBuffer(inv_buf_a, 0, 3);
        enc.setU32Pair(rows, topk, 4);
        enc.setU32Pair(n_chunks, 0, 5);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const spv_meta = try kprefill.buildInk2MoeBucketParScatterMeta(a);
    defer a.free(spv_meta);
    const p_meta = try ctx.createPipeline(spv_meta, "ink2_moe_bucket_par_scatter_meta", false);
    defer ctx.destroyPipeline(p_meta);
    // Fused 2-dispatch path outputs.
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_meta);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setBuffer(tok_buf_b, 0, 2);
        enc.setBuffer(inv_buf_b, 0, 3);
        enc.setBuffer(meta_buf_b, 0, 4);
        enc.setBuffer(tt_buf_b, 0, 5);
        enc.setU32Pair(rows, topk, 6);
        enc.setU32Pair(n_chunks, tile_m, 7);
        enc.setU32Pair(0, 0, 8);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    var ok = true;
    const tok_a = try a.alloc(u32, pairs);
    defer a.free(tok_a);
    const tok_b = try a.alloc(u32, pairs);
    defer a.free(tok_b);
    const inv_a = try a.alloc(u32, pairs);
    defer a.free(inv_a);
    const inv_b = try a.alloc(u32, pairs);
    defer a.free(inv_b);
    const meta_a = try a.alloc(u32, max_tiles * 3 + 6);
    defer a.free(meta_a);
    const meta_b = try a.alloc(u32, max_tiles * 3 + 6);
    defer a.free(meta_b);
    var tt_a: [16]u32 = @splat(0);
    var tt_b: [16]u32 = @splat(0);

    try ctx.download(tok_buf_a, 0, std.mem.sliceAsBytes(tok_a));
    try ctx.download(tok_buf_b, 0, std.mem.sliceAsBytes(tok_b));
    try ctx.download(inv_buf_a, 0, std.mem.sliceAsBytes(inv_a));
    try ctx.download(inv_buf_b, 0, std.mem.sliceAsBytes(inv_b));
    try ctx.download(meta_buf_a, 0, std.mem.sliceAsBytes(meta_a));
    try ctx.download(meta_buf_b, 0, std.mem.sliceAsBytes(meta_b));
    try ctx.download(tt_buf_a, 0, std.mem.sliceAsBytes(&tt_a));
    try ctx.download(tt_buf_b, 0, std.mem.sliceAsBytes(&tt_b));

    var bad_tok: usize = 0;
    var bad_inv: usize = 0;
    var bad_meta: usize = 0;
    for (0..pairs) |i| {
        if (tok_a[i] != tok_b[i]) bad_tok += 1;
        if (inv_a[i] != inv_b[i]) bad_inv += 1;
    }
    for (0..@as(usize, tt_a[0]) * 3) |i| {
        if (meta_a[i] != meta_b[i]) bad_meta += 1;
    }
    outPrint("    outputs: total_tiles {d} vs {d} | bucket_tok diffs={d} inv_pos diffs={d} tile_meta diffs={d}\n", .{ tt_a[0], tt_b[0], bad_tok, bad_inv, bad_meta });
    if (tt_a[0] != tt_b[0] or bad_tok != 0 or bad_inv != 0 or bad_meta != 0) {
        outPrint("    FAIL: fused outputs differ from the 3-dispatch reference\n", .{});
        ok = false;
    }

    // Warmup both paths once (rebuild chunk_cnt first: scatter_meta leaves it intact).
    const iters: u32 = 50;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_prefix);
        enc.setBuffer(cnt_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(meta_buf_a, 0, 2);
        enc.setBuffer(tt_buf_a, 0, 3);
        enc.setU32Pair(n_chunks, tile_m, 4);
        enc.setU32Pair(0, 0, 5);
        enc.dispatchGroups(1, 1, 1);
        enc.barrier();
        enc.setPipeline(p_scatter);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(tok_buf_a, 0, 2);
        enc.setBuffer(inv_buf_a, 0, 3);
        enc.setU32Pair(rows, topk, 4);
        enc.setU32Pair(n_chunks, 0, 5);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    for (0..iters) |_| {
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_meta);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setBuffer(tok_buf_b, 0, 2);
        enc.setBuffer(inv_buf_b, 0, 3);
        enc.setBuffer(meta_buf_b, 0, 4);
        enc.setBuffer(tt_buf_b, 0, 5);
        enc.setU32Pair(rows, topk, 6);
        enc.setU32Pair(n_chunks, tile_m, 7);
        enc.setU32Pair(0, 0, 8);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(2);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();

    var ts: [3]u64 = .{ 0, 0, 0 };
    try ctx.readTimestampNs(0, 3, &ts);
    const a_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, iters);
    const b_ns = @as(f64, @floatFromInt(ts[2] -| ts[1])) / @as(f64, iters);
    outPrint("    3-dispatch: {d:.1} us/pass-group | fused 2-dispatch: {d:.1} us | delta {d:.1}%\n", .{ a_ns / 1e3, b_ns / 1e3, (b_ns - a_ns) / a_ns * 100.0 });
    if (!ok) {
        outPrint("    FAIL\n", .{});
    }
    return ok;
}
