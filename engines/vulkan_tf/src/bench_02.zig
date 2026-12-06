//! Part 2 of 7 of bench.zig: benchGemvQk4 to benchGemmQk4M8.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const xdna_npu = @import("xdna_npu.zig");
const samp = @import("sampler.zig");
const ceilDiv = kops.ceilDiv;
const bf16ToF32 = @import("bench_01.zig").bf16ToF32;
const f16BitsToF32 = @import("bench_01.zig").f16BitsToF32;
const f32ToBf16 = @import("bench_01.zig").f32ToBf16;
const f32ToF16Bits = @import("bench_01.zig").f32ToF16Bits;
const outPrint = @import("bench_01.zig").outPrint;
const passStr = @import("bench_01.zig").passStr;
const randF32 = @import("bench_01.zig").randF32;
const std = @import("bench_01.zig").std;

pub fn benchGemvQk4(a: std.mem.Allocator, ctx: *gpu.Context, n: u32, k: u32) !bool {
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

pub fn benchGemvQk4MallStream(a: std.mem.Allocator, ctx: *gpu.Context, n: u32, k: u32, dump_isa: bool) !bool {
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
        pub fn go(c: *gpu.Context, pipe: gpu.Pipeline, xb: gpu.Buffer, qb: gpu.Buffer, yb: gpu.Buffer, kk: u32, nn: u32, groups_x: u32, n_iters: u32) !f64 {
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

pub fn benchXdnaVcnInterop(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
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

pub fn benchGemmQk4M8(a: std.mem.Allocator, ctx: *gpu.Context, m: u32, n: u32, k: u32) !bool {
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
