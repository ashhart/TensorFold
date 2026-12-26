//! Byte-identity and planted-control checks for the shared Metal split-K merge helper on Qwen3.5 and Gemma 4.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

const qwen_fn = "custom_kernel_qwen35_attn_merge_float_float_float_int32_t_bfloat16_t";
const sentinel_u32: u32 = 0xdeadbeef;
const sentinel_u16: u16 = 0xa55a;

const qwen_baseline_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\typedef bfloat bfloat16_t;
    \\[[kernel]] void qwen35_attn_merge_ref(
    \\  const device float* PM [[buffer(0)]],
    \\  const device float* PL [[buffer(1)]],
    \\  const device float* PO [[buffer(2)]],
    \\  const device int32_t* dims [[buffer(3)]],
    \\  device bfloat16_t* OUT [[buffer(4)]],
    \\  uint lane [[thread_index_in_simdgroup]],
    \\  uint3 tg [[threadgroup_position_in_grid]]) {
    \\  constexpr int D = 256;
    \\  const int qh = int(tg.y), w = int(tg.z);
    \\  const int W = dims[1], NCH = dims[3];
    \\  constexpr int DPL = D / 32;
    \\  const int base = (qh * W + w) * NCH;
    \\  float mx_ = -INFINITY;
    \\  for (int c = 0; c < NCH; c++) mx_ = metal::max(mx_, PM[base + c]);
    \\  float lsum = 0.0f, acc[DPL];
    \\  for (int i = 0; i < DPL; i++) acc[i] = 0.0f;
    \\  for (int c = 0; c < NCH; c++) {
    \\    const float e = PL[base + c] > 0.0f ? metal::exp(PM[base + c] - mx_) : 0.0f;
    \\    lsum = fma(PL[base + c], e, lsum);
    \\    for (int i = 0; i < DPL; i++) acc[i] = fma(PO[size_t(base + c) * D + int(lane) * DPL + i], e, acc[i]);
    \\  }
    \\  for (int i = 0; i < DPL; i++) OUT[((w * 8) + qh) * D + int(lane) * DPL + i] = bfloat(acc[i] / lsum);
    \\}
;

fn gemmaHeader(a: std.mem.Allocator, dh: usize, nq: usize) ![]u8 {
    return std.fmt.allocPrint(a,
        \\#define D 2560
        \\#define T 256
        \\#define DH {d}
        \\#define NQ {d}
        \\#define NK 2
        \\#define VK 0
        \\#define W 4096
        \\#define HK 2
        \\#define G {d}
        \\#define CK 64
        \\#define S 1
        \\#define BLK 4
        \\#define SCALE 1.0f
        \\#define GELU_C0 0.7978845608028654f
        \\#define GELU_C1 0.044715f
        \\#define EB 4
        \\
    , .{ dh, nq, nq / 2 });
}

const gemma_baseline_body =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\inline void gemma_row_sums_ref(const device bfloat* row, int len, device float* XS, int stride, int r, uint t,
    \\                               uint nt) {
    \\  if (stride == 0) return;
    \\  for (int g = int(t); g < len / 64; g += int(nt)) {
    \\    float acc = 0.0f;
    \\    for (int i = 0; i < 64; i++) acc += float(row[g * 64 + i]);
    \\    XS[g * stride + r] = acc;
    \\  }
    \\}
    \\kernel void gemma_attention_merge_ref(const device float* PM [[buffer(0)]], const device float* PL [[buffer(1)]],
    \\                                      const device float* PO [[buffer(2)]], const device int* META [[buffer(3)]],
    \\                                      device bfloat* OUT [[buffer(4)]], device float* XS [[buffer(5)]],
    \\                                      constant int& xst [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
    \\                                      uint3 tg [[threadgroup_position_in_grid]]) {
    \\  const int qh = int(tg.y), r = int(tg.z);
    \\  const int NCH = META[1], R = META[3];
    \\  constexpr int DPL = DH / 32;
    \\  const size_t base = (size_t(qh) * R + r) * NCH;
    \\  float top = -INFINITY;
    \\  for (int c = 0; c < NCH; c++) top = metal::max(top, PM[base + c]);
    \\  float lsum = 0.0f, acc[DPL];
    \\  for (int i = 0; i < DPL; i++) acc[i] = 0.0f;
    \\  for (int c = 0; c < NCH; c++) {
    \\    const float e = PL[base + c] > 0.0f ? metal::exp(PM[base + c] - top) : 0.0f;
    \\    lsum = fma(PL[base + c], e, lsum);
    \\    for (int i = 0; i < DPL; i++) acc[i] = fma(PO[(base + c) * DH + lane * DPL + i], e, acc[i]);
    \\  }
    \\  for (int i = 0; i < DPL; i++) OUT[(size_t(r) * NQ + qh) * DH + lane * DPL + i] = bfloat(acc[i] / lsum);
    \\  if (xst == 0) return;
    \\  simdgroup_barrier(mem_flags::mem_device);
    \\  gemma_row_sums_ref(OUT + (size_t(r) * NQ + qh) * DH, DH, XS + qh * (DH / 64) * xst, xst, r, lane, 32);
    \\}
;

fn qwenMergeSource() ![]const u8 {
    for (sources.qwen35.all) |k| {
        if (std.mem.eql(u8, k.key, "attn_merge")) return k.source;
    }
    return error.MissingQwenMerge;
}

const Inputs = struct {
    pm: []f32,
    pl: []f32,
    po: []f32,

    fn deinit(x: Inputs, a: std.mem.Allocator) void {
        a.free(x.pm);
        a.free(x.pl);
        a.free(x.po);
    }
};

fn makeInputs(a: std.mem.Allocator, nq: usize, rows: usize, nch: usize, dh: usize, seed: u64, empty_chunk: bool) !Inputs {
    const slots = nq * rows * nch;
    const pm = try a.alloc(f32, slots);
    errdefer a.free(pm);
    const pl = try a.alloc(f32, slots);
    errdefer a.free(pl);
    const po = try a.alloc(f32, slots * dh);
    errdefer a.free(po);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..nq) |qh| {
        for (0..rows) |r| {
            for (0..nch) |c| {
                const slot = (qh * rows + r) * nch + c;
                if (empty_chunk and nch > 1 and c == nch - 1 and (r + qh) % 2 == 0) {
                    // Empty chunk with large PM and nonzero PO tests the PL > 0.0f guard.
                    pm[slot] = 100.0;
                    pl[slot] = 0.0;
                } else {
                    pm[slot] = (rng.float(f32) - 0.5) * 24.0;
                    pl[slot] = 0.25 + rng.float(f32) * 8.0;
                }
                for (0..dh) |d| {
                    po[slot * dh + d] = (rng.float(f32) - 0.5) * 6.0;
                }
            }
        }
    }
    return .{ .pm = pm, .pl = pl, .po = po };
}

fn runQwen(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, in: Inputs, nq: usize, rows: usize, nch: usize) ![]u8 {
    const dh = 256;
    const dims = [_]i32{ 0, @intCast(rows), 0, @intCast(nch) };
    const out_len = rows * nq * dh;
    const b_pm = try device.buffer(in.pm.len * 4, mtl.ResourceOptions.shared);
    defer b_pm.deinit();
    const b_pl = try device.buffer(in.pl.len * 4, mtl.ResourceOptions.shared);
    defer b_pl.deinit();
    const b_po = try device.buffer(in.po.len * 4, mtl.ResourceOptions.shared);
    defer b_po.deinit();
    const b_dims = try device.buffer(dims.len * 4, mtl.ResourceOptions.shared);
    defer b_dims.deinit();
    const b_out = try device.buffer(out_len * 2, mtl.ResourceOptions.shared);
    defer b_out.deinit();
    @memcpy(b_pm.contents()[0 .. in.pm.len * 4], std.mem.sliceAsBytes(in.pm));
    @memcpy(b_pl.contents()[0 .. in.pl.len * 4], std.mem.sliceAsBytes(in.pl));
    @memcpy(b_po.contents()[0 .. in.po.len * 4], std.mem.sliceAsBytes(in.po));
    @memcpy(b_dims.contents()[0 .. dims.len * 4], std.mem.sliceAsBytes(&dims));
    @memset(std.mem.bytesAsSlice(u16, b_out.contents()[0 .. out_len * 2]), sentinel_u16);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(b_pm, 0, 0);
    e.setBuffer(b_pl, 0, 1);
    e.setBuffer(b_po, 0, 2);
    e.setBuffer(b_dims, 0, 3);
    e.setBuffer(b_out, 0, 4);
    e.dispatchGroups(.{ .width = 1, .height = nq, .depth = rows }, .{ .width = 32 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return a.dupe(u8, b_out.contents()[0 .. out_len * 2]);
}

const GemmaOut = struct { out: []u8, xs: []u8 };

fn runGemma(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, in: Inputs, dh: usize, nq: usize, rows: usize, nch: usize, xst: i32) !GemmaOut {
    const meta = [_]i32{ 0, @intCast(nch), 0, @intCast(rows) };
    const out_len = rows * nq * dh;
    const xs_len = nq * (dh / 64) * @as(usize, @intCast(@max(xst, 1)));
    const b_pm = try device.buffer(in.pm.len * 4, mtl.ResourceOptions.shared);
    defer b_pm.deinit();
    const b_pl = try device.buffer(in.pl.len * 4, mtl.ResourceOptions.shared);
    defer b_pl.deinit();
    const b_po = try device.buffer(in.po.len * 4, mtl.ResourceOptions.shared);
    defer b_po.deinit();
    const b_meta = try device.buffer(meta.len * 4, mtl.ResourceOptions.shared);
    defer b_meta.deinit();
    const b_out = try device.buffer(out_len * 2, mtl.ResourceOptions.shared);
    defer b_out.deinit();
    const b_xs = try device.buffer(xs_len * 4, mtl.ResourceOptions.shared);
    defer b_xs.deinit();
    @memcpy(b_pm.contents()[0 .. in.pm.len * 4], std.mem.sliceAsBytes(in.pm));
    @memcpy(b_pl.contents()[0 .. in.pl.len * 4], std.mem.sliceAsBytes(in.pl));
    @memcpy(b_po.contents()[0 .. in.po.len * 4], std.mem.sliceAsBytes(in.po));
    @memcpy(b_meta.contents()[0 .. meta.len * 4], std.mem.sliceAsBytes(&meta));
    @memset(std.mem.bytesAsSlice(u16, b_out.contents()[0 .. out_len * 2]), sentinel_u16);
    @memset(std.mem.bytesAsSlice(u32, b_xs.contents()[0 .. xs_len * 4]), sentinel_u32);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(b_pm, 0, 0);
    e.setBuffer(b_pl, 0, 1);
    e.setBuffer(b_po, 0, 2);
    e.setBuffer(b_meta, 0, 3);
    e.setBuffer(b_out, 0, 4);
    e.setBuffer(b_xs, 0, 5);
    e.setValue(xst, 6);
    e.dispatchGroups(.{ .width = 1, .height = nq, .depth = rows }, .{ .width = 32 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return .{
        .out = try a.dupe(u8, b_out.contents()[0 .. out_len * 2]),
        .xs = try a.dupe(u8, b_xs.contents()[0 .. xs_len * 4]),
    };
}

test "split-k merge exact: Qwen3.5 and Gemma 4 match baselines byte-for-byte with failing controls" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch |err| {
        if (err == error.NoDevice) return error.SkipZigTest;
        return err;
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    // 1. Qwen3.5 attn_merge byte equality.
    const qwen_ref_lib = try mtl.Library.fromSource(device, qwen_baseline_src, mtl.CompileOptions.mlx());
    defer qwen_ref_lib.deinit();
    const qwen_ref_pipe = try mtl.Pipeline.init(device, qwen_ref_lib, "qwen35_attn_merge_ref", false);
    defer qwen_ref_pipe.deinit();
    const qwen_new_src = try qwenMergeSource();
    const qwen_new_lib = try mtl.Library.fromSource(device, qwen_new_src, mtl.CompileOptions.mlx());
    defer qwen_new_lib.deinit();
    const qwen_new_pipe = try mtl.Pipeline.init(device, qwen_new_lib, qwen_fn, false);
    defer qwen_new_pipe.deinit();

    for ([_]usize{ 1, 2, 4 }) |rows| {
        for ([_]usize{ 1, 4, 7 }) |nch| {
            const in = try makeInputs(a, 8, rows, nch, 256, 0x225100 + rows * 17 + nch, nch > 1);
            defer in.deinit(a);
            const want = try runQwen(a, device, queue, qwen_ref_pipe, in, 8, rows, nch);
            defer a.free(want);
            const got = try runQwen(a, device, queue, qwen_new_pipe, in, 8, rows, nch);
            defer a.free(got);
            try std.testing.expectEqualSlices(u8, want, got);
        }
    }

    // 2. Gemma 4 gemma_attention_merge byte equality (DH=256 and DH=512, xst=0 and xst>0).
    for ([_]usize{ 256, 512 }) |dh| {
        const hdr = try gemmaHeader(a, dh, 8);
        defer a.free(hdr);
        const ref_src = try std.mem.concat(a, u8, &.{ hdr, gemma_baseline_body });
        defer a.free(ref_src);
        const new_src = try std.mem.concat(a, u8, &.{ hdr, sources.gemma4_glue });
        defer a.free(new_src);
        const ref_lib = try mtl.Library.fromSource(device, ref_src, mtl.CompileOptions.mlx());
        defer ref_lib.deinit();
        const ref_pipe = try mtl.Pipeline.init(device, ref_lib, "gemma_attention_merge_ref", false);
        defer ref_pipe.deinit();
        const new_lib = try mtl.Library.fromSource(device, new_src, mtl.CompileOptions.mlx());
        defer new_lib.deinit();
        const new_pipe = try mtl.Pipeline.init(device, new_lib, "gemma_attention_merge", false);
        defer new_pipe.deinit();
        for ([_]usize{ 1, 3 }) |rows| {
            for ([_]usize{ 1, 4 }) |nch| {
                const in = try makeInputs(a, 8, rows, nch, dh, 0x2251a0 + dh + rows * 13 + nch, nch > 1);
                defer in.deinit(a);
                for ([_]i32{ 0, @intCast(rows + 2) }) |xst| {
                    const want = try runGemma(a, device, queue, ref_pipe, in, dh, 8, rows, nch, xst);
                    defer a.free(want.out);
                    defer a.free(want.xs);
                    const got = try runGemma(a, device, queue, new_pipe, in, dh, 8, rows, nch, xst);
                    defer a.free(got.out);
                    defer a.free(got.xs);
                    try std.testing.expectEqualSlices(u8, want.out, got.out);
                    try std.testing.expectEqualSlices(u8, want.xs, got.xs);
                    if (xst == 0) {
                        for (std.mem.bytesAsSlice(u32, got.xs)) |v| try std.testing.expectEqual(sentinel_u32, v);
                    }
                }
            }
        }
    }

    // 3. Planted control A: dropping PL > 0.0f guard must break byte equality on empty chunks.
    const guard_old = "const float e = PL[base + c] > 0.0f ? metal::exp(PM[base + c] - top) : 0.0f;";
    const guard_bad = "const float e = metal::exp(PM[base + c] - top);";
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, qwen_new_src, guard_old));
    const qwen_bad_src = try std.mem.replaceOwned(u8, a, qwen_new_src, guard_old, guard_bad);
    defer a.free(qwen_bad_src);
    const qwen_bad_lib = try mtl.Library.fromSource(device, qwen_bad_src, mtl.CompileOptions.mlx());
    defer qwen_bad_lib.deinit();
    const qwen_bad_pipe = try mtl.Pipeline.init(device, qwen_bad_lib, qwen_fn, false);
    defer qwen_bad_pipe.deinit();
    const ctl_in = try makeInputs(a, 8, 2, 4, 256, 0xbad001, true);
    defer ctl_in.deinit(a);
    const ctl_want = try runQwen(a, device, queue, qwen_ref_pipe, ctl_in, 8, 2, 4);
    defer a.free(ctl_want);
    const ctl_bad = try runQwen(a, device, queue, qwen_bad_pipe, ctl_in, 8, 2, 4);
    defer a.free(ctl_bad);
    try std.testing.expect(!std.mem.eql(u8, ctl_want, ctl_bad));

    // 4. Planted control B: mutating Gemma output row stride must break byte equality.
    const hdr256 = try gemmaHeader(a, 256, 8);
    defer a.free(hdr256);
    const g_full = try std.mem.concat(a, u8, &.{ hdr256, sources.gemma4_glue });
    defer a.free(g_full);
    const stride_old = "device bfloat* out = OUT + (size_t(r) * NQ + qh) * DH;";
    const stride_bad = "device bfloat* out = OUT + (size_t(qh) * META[3] + r) * DH;";
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, g_full, stride_old));
    const g_bad_src = try std.mem.replaceOwned(u8, a, g_full, stride_old, stride_bad);
    defer a.free(g_bad_src);
    const g_ref_src = try std.mem.concat(a, u8, &.{ hdr256, gemma_baseline_body });
    defer a.free(g_ref_src);
    const g_ref_lib = try mtl.Library.fromSource(device, g_ref_src, mtl.CompileOptions.mlx());
    defer g_ref_lib.deinit();
    const g_ref_pipe = try mtl.Pipeline.init(device, g_ref_lib, "gemma_attention_merge_ref", false);
    defer g_ref_pipe.deinit();
    const g_bad_lib = try mtl.Library.fromSource(device, g_bad_src, mtl.CompileOptions.mlx());
    defer g_bad_lib.deinit();
    const g_bad_pipe = try mtl.Pipeline.init(device, g_bad_lib, "gemma_attention_merge", false);
    defer g_bad_pipe.deinit();
    const g_want = try runGemma(a, device, queue, g_ref_pipe, ctl_in, 256, 8, 2, 4, 0);
    defer a.free(g_want.out);
    defer a.free(g_want.xs);
    const g_bad = try runGemma(a, device, queue, g_bad_pipe, ctl_in, 256, 8, 2, 4, 0);
    defer a.free(g_bad.out);
    defer a.free(g_bad.xs);
    try std.testing.expect(!std.mem.eql(u8, g_want.out, g_bad.out));
}
