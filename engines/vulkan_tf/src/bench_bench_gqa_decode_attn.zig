//! bench implementation.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kops = @import("kernels_ops.zig");
const samp = @import("sampler.zig");
const module_owner = @import("bench.zig");
const f16BitsToF32 = module_owner.f16BitsToF32;
const f32ToF16Bits = module_owner.f32ToF16Bits;
const outPrint = module_owner.outPrint;
const passStr = module_owner.passStr;
const randF32 = module_owner.randF32;
pub fn benchGqaDecodeAttn(a: std.mem.Allocator, ctx: *gpu.Context, p_gqa: gpu.Pipeline, nh: u32, nkv: u32, hd: u32, kv_len: u32) !bool {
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

pub fn dumpIsaSection(a: std.mem.Allocator, ctx: *gpu.Context, p_q4: gpu.Pipeline, p_f16: gpu.Pipeline, p_wmma_nt: ?gpu.Pipeline, p_wmma_q4: ?gpu.Pipeline, p_wmma_qk4_m16: ?gpu.Pipeline, p_gqa: gpu.Pipeline, full_isa: bool) void {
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

pub fn printOneIsa(a: std.mem.Allocator, ctx: *gpu.Context, p: gpu.Pipeline, full_isa: bool) void {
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
