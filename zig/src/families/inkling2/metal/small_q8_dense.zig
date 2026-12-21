//! Load-time GPU symmetric Q8/64 dense weights (48 layers + unembed) and M5+ NAX kernels for Inkling 2 Small.
const std = @import("std");
const mtl = @import("metal");
const exl3_src = @import("inkling2_exl3_metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const st = @import("small_state.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
const QuantArgs = extern struct { groups: u32 };
const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
const Dense6Args = extern struct { rows: u32, k: u32, nq: u32, nk: u32, nv: u32, nr: u32, ns: u32, ng: u32 };
const BfDyn3Args = extern struct { rows: u32, k: u32, n0: u32, n1: u32, n2: u32, pad: u32 = 0 };
const DsparkLogitsQ8Args = extern struct { count: u32, phi_stride: u32, base_stride: u32, streams: u32 };

pub const q6_rows: usize = st.query_width + st.kv_width + st.kv_width + st.rel_width + st.heads + st.query_width;
pub const wo_w_off: usize = q6_rows * st.hidden;
pub const wo_s_off: usize = (q6_rows * (st.hidden / 64)) * 4;
const layer_w_bytes: usize = wo_w_off + st.hidden * st.query_width;
const layer_s_bytes: usize = wo_s_off + (st.hidden * (st.query_width / 64)) * 4;

pub const LayerQ8 = struct {
    w: mtl.Buffer,
    s: mtl.Buffer,
    pub fn deinit(l: *LayerQ8) void {
        l.s.deinit();
        l.w.deinit();
    }
};

pub const Pack = struct {
    gpa: std.mem.Allocator,
    layers: []LayerQ8,
    unembed_w: mtl.Buffer,
    unembed_s: mtl.Buffer,
    quant: mtl.Pipeline,
    dense_r1: mtl.Pipeline,
    dense_r8: mtl.Pipeline,
    dense_r16: mtl.Pipeline,
    dense6_r1: mtl.Pipeline,
    dense6_r8: mtl.Pipeline,
    dense6_r16: mtl.Pipeline,
    logits_r1: mtl.Pipeline,
    logits_r8: mtl.Pipeline,
    logits_r16: mtl.Pipeline,
    q8_deq_bf16: mtl.Pipeline,
    bf16_dyn: mtl.Pipeline,
    bf16_dyn3: mtl.Pipeline,
    dspark_logits_q8: mtl.Pipeline,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, w: anytype, vocab: u32) !Pack {
        const src = try std.mem.concat(gpa, u8, &.{ exl3_src.dense_units, q8_metal_source });
        defer gpa.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [_][:0]const u8{
            "tf_ink2_small_quant_q8",
            "tf_ink2_small_q8_dense_1",
            "tf_ink2_small_q8_dense_8",
            "tf_ink2_small_q8_dense_16",
            "tf_ink2_small_q8_dense6_1",
            "tf_ink2_small_q8_dense6_8",
            "tf_ink2_small_q8_dense6_16",
            "tf_ink2_small_q8_logits_1",
            "tf_ink2_small_q8_logits_8",
            "tf_ink2_small_q8_logits_16",
            "tf_ink2_small_q8_deq_bf16",
            "tf_ink2_small_bf16_dyn",
            "tf_ink2_small_bf16_dyn3",
            "tf_ink2_small_dspark_logits_q8",
        };
        var p: [names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (p[0..made]) |pipe| pipe.deinit();
        for (names, &p) |name, *dst| {
            dst.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }

        const layers = try gpa.alloc(LayerQ8, w.layers.len);
        errdefer gpa.free(layers);
        var built: usize = 0;
        errdefer for (layers[0..built]) |*l| l.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        for (layers) |*l| {
            const wb = try device.buffer(layer_w_bytes, opts);
            errdefer wb.deinit();
            const sb = try device.buffer(layer_s_bytes, opts);
            l.* = .{ .w = wb, .s = sb };
            built += 1;
        }
        const uw_bytes = @as(usize, vocab) * st.hidden;
        const us_bytes = @as(usize, vocab) * (st.hidden / 64) * 4;
        const unembed_w = try device.buffer(uw_bytes, opts);
        errdefer unembed_w.deinit();
        const unembed_s = try device.buffer(us_bytes, opts);
        errdefer unembed_s.deinit();

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (w.layers, layers) |*src_l, *dst_l| {
            const mats = [_]struct { t: ck.Tensor, w_off: usize, s_off: usize }{
                .{ .t = src_l.attn.wq, .w_off = 0, .s_off = 0 },
                .{ .t = src_l.attn.wk, .w_off = st.query_width * st.hidden, .s_off = st.query_width * (st.hidden / 64) * 4 },
                .{ .t = src_l.attn.wv, .w_off = (st.query_width + st.kv_width) * st.hidden, .s_off = (st.query_width + st.kv_width) * (st.hidden / 64) * 4 },
                .{ .t = src_l.attn.wr, .w_off = (st.query_width + 2 * st.kv_width) * st.hidden, .s_off = (st.query_width + 2 * st.kv_width) * (st.hidden / 64) * 4 },
                .{ .t = src_l.attn.sink, .w_off = (st.query_width + 2 * st.kv_width + st.rel_width) * st.hidden, .s_off = (st.query_width + 2 * st.kv_width + st.rel_width) * (st.hidden / 64) * 4 },
                .{ .t = src_l.attn.gate, .w_off = (st.query_width + 2 * st.kv_width + st.rel_width + st.heads) * st.hidden, .s_off = (st.query_width + 2 * st.kv_width + st.rel_width + st.heads) * (st.hidden / 64) * 4 },
                .{ .t = src_l.attn.wo, .w_off = wo_w_off, .s_off = wo_s_off },
            };
            for (mats) |m| encodeQuant(p[0], e, m.t, dst_l.w, m.w_off, dst_l.s, m.s_off, m.t.bytes / 2);
        }
        encodeQuant(p[0], e, w.unembed, unembed_w, 0, unembed_s, 0, uw_bytes);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_small q8_dense quant: {s}", .{msg});
            return error.GpuFailed;
        }
        return .{
            .gpa = gpa,
            .layers = layers,
            .unembed_w = unembed_w,
            .unembed_s = unembed_s,
            .quant = p[0],
            .dense_r1 = p[1],
            .dense_r8 = p[2],
            .dense_r16 = p[3],
            .dense6_r1 = p[4],
            .dense6_r8 = p[5],
            .dense6_r16 = p[6],
            .logits_r1 = p[7],
            .logits_r8 = p[8],
            .logits_r16 = p[9],
            .q8_deq_bf16 = p[10],
            .bf16_dyn = p[11],
            .bf16_dyn3 = p[12],
            .dspark_logits_q8 = p[13],
        };
    }

    pub fn deinit(pk: *Pack) void {
        pk.dspark_logits_q8.deinit();
        pk.bf16_dyn3.deinit();
        pk.bf16_dyn.deinit();
        pk.q8_deq_bf16.deinit();
        pk.logits_r16.deinit();
        pk.logits_r8.deinit();
        pk.logits_r1.deinit();
        pk.dense6_r16.deinit();
        pk.dense6_r8.deinit();
        pk.dense6_r1.deinit();
        pk.dense_r16.deinit();
        pk.dense_r8.deinit();
        pk.dense_r1.deinit();
        pk.quant.deinit();
        pk.unembed_s.deinit();
        pk.unembed_w.deinit();
        for (pk.layers) |*l| l.deinit();
        pk.gpa.free(pk.layers);
    }

    pub fn residentBytes(pk: *const Pack) u64 {
        var total: u64 = pk.unembed_w.length() + pk.unembed_s.length();
        for (pk.layers) |l| total += l.w.length() + l.s.length();
        return total;
    }

    fn encodeQuant(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, src: ck.Tensor, dw: mtl.Buffer, wo: usize, ds: mtl.Buffer, so: usize, elems: usize) void {
        const groups: u32 = @intCast(elems / 64);
        e.setPipeline(pipe);
        e.setBuffer(src.buffer, src.offset, 0);
        e.setBuffer(dw, wo, 1);
        e.setBuffer(ds, so, 2);
        e.setValue(QuantArgs{ .groups = groups }, 3);
        e.dispatchGroups(mtl.Size.of((groups + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn encodeDeq(pk: *const Pack, e: mtl.ComputeEncoder, w: Ref, s: Ref, dst: Ref, n: u32, k: u32) void {
        e.setPipeline(pk.q8_deq_bf16);
        for ([_]Ref{ w, s, dst }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(DenseArgs{ .rows = 0, .n = n, .k = k, .ldy = n }, 3);
        e.dispatchGroups(mtl.Size.of(((k / 64) + 63) / 64, n, 1), mtl.Size.of(256, 1, 1));
    }

    fn encodeBfDyn3(pk: *const Pack, e: mtl.ComputeEncoder, x0: Ref, x1: Ref, x2: Ref, w: Ref, y0: Ref, y1: Ref, y2: Ref, rows: u32, k: u32, n0: u32, n1: u32, n2: u32) void {
        e.setPipeline(pk.bf16_dyn3);
        for ([_]Ref{ x0, x1, x2, w, y0, y1, y2 }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(BfDyn3Args{ .rows = rows, .k = k, .n0 = n0, .n1 = n1, .n2 = n2 }, 7);
        const tx: u32 = (n0 + 127) / 128 + (n1 + 127) / 128 + (n2 + 127) / 128;
        e.dispatchGroups(mtl.Size.of(tx, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn encodeDense6(pk: *const Pack, e: mtl.ComputeEncoder, li: usize, xq: Ref, xk: Ref, xv: Ref, yq: Ref, yk: Ref, yv: Ref, yr: Ref, ys: Ref, yg: Ref, tmp: Ref, rows: u32) void {
        const l = &pk.layers[li];
        const g1_rows: u32 = st.query_width + st.kv_width + st.kv_width;
        const g2_rows: u32 = st.rel_width + st.heads + st.query_width;
        if (rows >= 128 and tmp.buf.length() >= @as(usize, g1_rows) * st.hidden * 2) {
            pk.encodeDeq(e, .{ .buf = l.w, .off = 0 }, .{ .buf = l.s, .off = 0 }, tmp, g1_rows, st.hidden);
            e.barrier();
            pk.encodeBfDyn3(e, xq, xk, xv, tmp, yq, yk, yv, rows, st.hidden, st.query_width, st.kv_width, st.kv_width);
            e.barrier();
            const w2_off = @as(usize, g1_rows) * st.hidden;
            const s2_off = @as(usize, g1_rows) * (st.hidden / 64) * 4;
            pk.encodeDeq(e, .{ .buf = l.w, .off = w2_off }, .{ .buf = l.s, .off = s2_off }, tmp, g2_rows, st.hidden);
            e.barrier();
            pk.encodeBfDyn3(e, xq, xq, xq, tmp, yr, ys, yg, rows, st.hidden, st.rel_width, st.heads, st.query_width);
            return;
        }
        const pipe = if (rows == 1) pk.dense6_r1 else if (rows <= 8) pk.dense6_r8 else pk.dense6_r16;
        const br: u32 = if (rows == 1) 1 else if (rows <= 8) 8 else 16;
        e.setPipeline(pipe);
        for ([_]Ref{ xq, xk, xv, .{ .buf = l.w }, .{ .buf = l.s }, yq, yk, yv, yr, ys, yg }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(Dense6Args{ .rows = rows, .k = st.hidden, .nq = st.query_width, .nk = st.kv_width, .nv = st.kv_width, .nr = st.rel_width, .ns = st.heads, .ng = st.query_width }, 11);
        const tx: u32 = (st.query_width + 31) / 32 + (st.kv_width + 31) / 32 + (st.kv_width + 31) / 32 + (st.rel_width + 31) / 32 + (st.heads + 31) / 32 + (st.query_width + 31) / 32;
        e.dispatchGroups(mtl.Size.of(tx, (rows + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeWo(pk: *const Pack, e: mtl.ComputeEncoder, li: usize, x: Ref, y: Ref, tmp: Ref, rows: u32) void {
        const l = &pk.layers[li];
        const wref: Ref = .{ .buf = l.w, .off = wo_w_off };
        const sref: Ref = .{ .buf = l.s, .off = wo_s_off };
        if (rows >= 128 and tmp.buf.length() >= st.hidden * st.query_width * 2) {
            pk.encodeDeq(e, wref, sref, tmp, st.hidden, st.query_width);
            e.barrier();
            e.setPipeline(pk.bf16_dyn);
            for ([_]Ref{ x, tmp, y }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
            e.setValue(DenseArgs{ .rows = rows, .n = st.hidden, .k = st.query_width, .ldy = st.hidden }, 3);
            e.dispatchGroups(mtl.Size.of((st.hidden + 127) / 128, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        const pipe = if (rows == 1) pk.dense_r1 else if (rows <= 8) pk.dense_r8 else pk.dense_r16;
        const br: u32 = if (rows == 1) 1 else if (rows <= 8) 8 else 16;
        e.setPipeline(pipe);
        for ([_]Ref{ x, wref, sref, y }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(DenseArgs{ .rows = rows, .n = st.hidden, .k = st.query_width, .ldy = st.hidden }, 4);
        e.dispatchGroups(mtl.Size.of((st.hidden + 31) / 32, (rows + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeLogits(pk: *const Pack, e: mtl.ComputeEncoder, h: Ref, out: Ref, rows: u32, vocab: u32) void {
        const pipe = if (rows == 1) pk.logits_r1 else if (rows <= 8) pk.logits_r8 else pk.logits_r16;
        const br: u32 = if (rows == 1) 1 else if (rows <= 8) 8 else 16;
        e.setPipeline(pipe);
        for ([_]Ref{ h, .{ .buf = pk.unembed_w }, .{ .buf = pk.unembed_s }, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(DenseArgs{ .rows = rows, .n = vocab, .k = st.hidden, .ldy = vocab }, 4);
        e.dispatchGroups(mtl.Size.of((vocab + 31) / 32, (rows + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeDsparkLogitsQ8(pk: *const Pack, e: mtl.ComputeEncoder, base_values: Ref, phi_q8: Ref, phi_scales: Ref, beta: Ref, lambda: Ref, out: Ref, stats: Ref, count: u32, phi_stride: u32, base_stride: u32, streams: u32) void {
        e.setPipeline(pk.dspark_logits_q8);
        for ([_]Ref{ base_values, phi_q8, phi_scales, beta, lambda, out, stats }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(DsparkLogitsQ8Args{ .count = count, .phi_stride = phi_stride, .base_stride = base_stride, .streams = streams }, 7);
        e.dispatchGroups(mtl.Size.of((count + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
    }
};

pub const q8_metal_source =
    \\
    \\struct Ink2Q8QuantArgs { uint groups; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_quant_q8(
    \\    const device bfloat* src [[buffer(0)]], device char* dst_q [[buffer(1)]],
    \\    device float* dst_s [[buffer(2)]], constant Ink2Q8QuantArgs& a [[buffer(3)]],
    \\    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint g = tg * 8u + sg;
    \\  if (g >= a.groups) return;
    \\  const ulong base = ulong(g) * 64u;
    \\  const float x0 = float(src[base + lane]);
    \\  const float x1 = float(src[base + 32u + lane]);
    \\  const float amax = simd_max(max(fabs(x0), fabs(x1)));
    \\  const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    \\  const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    \\  const uint sub0 = lane >> 4u, hx0 = (lane >> 2u) & 3u, e0 = lane & 3u;
    \\  dst_q[base + (hx0 << 4u) + (sub0 << 2u) + e0] = char(clamp(rint(x0 * inv), -127.0f, 127.0f));
    \\  dst_q[base + (hx0 << 4u) + ((sub0 + 2u) << 2u) + e0] = char(clamp(rint(x1 * inv), -127.0f, 127.0f));
    \\  if (lane == 0u) dst_s[g] = sc;
    \\}
    \\
    \\struct Ink2Q8DenseArgs { uint rows, n, k, ldy; };
    \\struct Ink2Q8Dense6Args { uint rows, k, nq, nk, nv, nr, ns, ng; };
    \\
    \\inline float ink2s_q8_cap30(float dot) {
    \\  const float x = float(bfloat(dot));
    \\  return 30.0f * precise::tanh(precise::divide(x, 30.0f));
    \\}
    \\
    \\template <uint MAX_R, bool CAP30, typename OutT>
    \\inline void ink2_small_q8_core(const device bfloat* X, const device char* W, const device float* S,
    \\                               device OutT* Y, uint rows, uint n, uint k, uint ldy,
    \\                               uint r_base, uint col0, uint sg, uint lane, threadgroup float* part) {
    \\  if (r_base >= rows || col0 >= n || k < 512u || (k & 511u) != 0u) return;
    \\  const uint gpr = k >> 6u;
    \\  const uint g_steps = k >> 9u;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y);
    \\  const bool lr0 = (MAX_R == 1u) ? (hy == 0u) : (r_base + hy < rows);
    \\  const bool lr1 = (MAX_R > 8u) && (r_base + hy + 8u < rows);
    \\  const uint id0 = col0 + hy, id1 = id0 + 8u, id2 = id0 + 16u, id3 = id0 + 24u;
    \\  const bool ln0 = id0 < n, ln1 = id1 < n, ln2 = id2 < n, ln3 = id3 < n;
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                            metal::remove_addrspace_t<decltype(right)>, float>();
    \\  TF_UNROLL for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    \\  if (MAX_R <= 8u) { left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f); }
    \\  const device char* w0 = W + ulong(id0) * k;
    \\  const device char* w1 = W + ulong(id1) * k;
    \\  const device char* w2 = W + ulong(id2) * k;
    \\  const device char* w3 = W + ulong(id3) * k;
    \\  const device bfloat* xr0 = X + ulong(r_base + hy) * k;
    \\  const device bfloat* xr1 = X + ulong(r_base + hy + 8u) * k;
    \\  const uint hx_off = (hx >> 2u) << 4u;
    \\  for (uint g = sg * g_steps; g < (sg + 1u) * g_steps; ++g) {
    \\    const uint go = (g << 6u) + hx_off;
    \\    const float sc0 = ln0 ? S[ulong(id0) * gpr + g] : 0.0f;
    \\    const float sc1 = ln1 ? S[ulong(id1) * gpr + g] : 0.0f;
    \\    const float sc2 = ln2 ? S[ulong(id2) * gpr + g] : 0.0f;
    \\    const float sc3 = ln3 ? S[ulong(id3) * gpr + g] : 0.0f;
    \\    const uint4 pk0 = ln0 ? *(const device uint4*)(w0 + go) : uint4(0u);
    \\    const uint4 pk1 = ln1 ? *(const device uint4*)(w1 + go) : uint4(0u);
    \\    const uint4 pk2 = ln2 ? *(const device uint4*)(w2 + go) : uint4(0u);
    \\    const uint4 pk3 = ln3 ? *(const device uint4*)(w3 + go) : uint4(0u);
    \\    TF_UNROLL for (uint sub = 0u; sub < 4u; ++sub) {
    \\      const uint ko = (g << 6u) + (sub << 4u) + hx;
    \\      const bfloat4 b0 = bfloat4(float4(as_type<char4>(pk0[sub])) * sc0);
    \\      const bfloat4 b1 = bfloat4(float4(as_type<char4>(pk1[sub])) * sc1);
    \\      const bfloat4 b2 = bfloat4(float4(as_type<char4>(pk2[sub])) * sc2);
    \\      const bfloat4 b3 = bfloat4(float4(as_type<char4>(pk3[sub])) * sc3);
    \\      right[0] = b0[0]; right[1] = b0[1]; right[2] = b0[2]; right[3] = b0[3];
    \\      right[4] = b1[0]; right[5] = b1[1]; right[6] = b1[2]; right[7] = b1[3];
    \\      right[8] = b2[0]; right[9] = b2[1]; right[10] = b2[2]; right[11] = b2[3];
    \\      right[12] = b3[0]; right[13] = b3[1]; right[14] = b3[2]; right[15] = b3[3];
    \\      const bfloat4 x0 = lr0 ? *(const device bfloat4*)(xr0 + ko) : bfloat4(bfloat(0.0f));
    \\      left[0] = x0[0]; left[1] = x0[1]; left[2] = x0[2]; left[3] = x0[3];
    \\      if (MAX_R > 8u) {
    \\        const bfloat4 x1 = lr1 ? *(const device bfloat4*)(xr1 + ko) : bfloat4(bfloat(0.0f));
    \\        left[4] = x1[0]; left[5] = x1[1]; left[6] = x1[2]; left[7] = x1[3];
    \\      }
    \\      op.run(left, right, acc);
    \\    }
    \\  }
    \\  if (MAX_R == 1u) {
    \\    if (hy == 0u) {
    \\      TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
    \\        part[sg * 32u + hx + e] = acc[e];
    \\        part[sg * 32u + 16u + hx + e] = acc[8 + e];
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0u && col0 + lane < n) {
    \\      float v = part[lane];
    \\      TF_UNROLL for (uint o = 1u; o < 8u; ++o) v += part[o * 32u + lane];
    \\      Y[ulong(r_base) * ldy + col0 + lane] = CAP30 ? OutT(ink2s_q8_cap30(v)) : OutT(v);
    \\    }
    \\    return;
    \\  }
    \\  const uint b0 = (sg * MAX_R + hy) * 32u + hx;
    \\  TF_UNROLL for (short e = 0; e < 4; ++e) { part[b0 + uint(e)] = acc[e]; part[b0 + 16u + uint(e)] = acc[8 + e]; }
    \\  if (MAX_R > 8u) {
    \\    const uint b1 = b0 + 256u;
    \\    TF_UNROLL for (short e = 0; e < 4; ++e) { part[b1 + uint(e)] = acc[4 + e]; part[b1 + 16u + uint(e)] = acc[12 + e]; }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (col0 + lane < n) {
    \\    for (uint rr = sg; rr < MAX_R; rr += 8u) if (r_base + rr < rows) {
    \\      float v = part[rr * 32u + lane];
    \\      TF_UNROLL for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_R + rr) * 32u + lane];
    \\      Y[ulong(r_base + rr) * ldy + col0 + lane] = CAP30 ? OutT(ink2s_q8_cap30(v)) : OutT(v);
    \\    }
    \\  }
    \\}
    \\
    \\#define SMALL_Q8_DENSE(NAME, MR, CAP, OUTT, NP) \
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    \\    const device bfloat* X [[buffer(0)]], const device char* W [[buffer(1)]], \
    \\    const device float* S [[buffer(2)]], device OUTT* Y [[buffer(3)]], \
    \\    constant Ink2Q8DenseArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    \\  threadgroup float part[NP]; \
    \\  ink2_small_q8_core<MR, CAP, OUTT>(X, W, S, Y, a.rows, a.n, a.k, a.ldy, MR * tg.y, 32u * tg.x, sg, lane, part); \
    \\}
    \\SMALL_Q8_DENSE(tf_ink2_small_q8_dense_1, 1u, false, bfloat, 256)
    \\SMALL_Q8_DENSE(tf_ink2_small_q8_dense_8, 8u, false, bfloat, 2048)
    \\SMALL_Q8_DENSE(tf_ink2_small_q8_dense_16, 16u, false, bfloat, 4096)
    \\SMALL_Q8_DENSE(tf_ink2_small_q8_logits_1, 1u, true, float, 256)
    \\SMALL_Q8_DENSE(tf_ink2_small_q8_logits_8, 8u, true, float, 2048)
    \\SMALL_Q8_DENSE(tf_ink2_small_q8_logits_16, 16u, true, float, 4096)
    \\#undef SMALL_Q8_DENSE
    \\
    \\#define SMALL_Q8_DENSE6(NAME, MR, NP) \
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    \\    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]], \
    \\    const device char* W [[buffer(3)]], const device float* S [[buffer(4)]], \
    \\    device bfloat* yq [[buffer(5)]], device bfloat* yk [[buffer(6)]], device bfloat* yv [[buffer(7)]], \
    \\    device bfloat* yr [[buffer(8)]], device bfloat* ys [[buffer(9)]], device bfloat* yg [[buffer(10)]], \
    \\    constant Ink2Q8Dense6Args& a [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]], \
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    \\  const uint t0 = (a.nq + 31u) / 32u, t1 = t0 + (a.nk + 31u) / 32u, t2 = t1 + (a.nv + 31u) / 32u; \
    \\  const uint t3 = t2 + (a.nr + 31u) / 32u, t4 = t3 + (a.ns + 31u) / 32u; \
    \\  const device bfloat* X = xq; device bfloat* Y = yq; \
    \\  uint n = a.nq, wrow = 0u, tile = tg.x; \
    \\  if (tg.x < t0) { } \
    \\  else if (tg.x < t1) { X = xk; Y = yk; n = a.nk; wrow = a.nq; tile = tg.x - t0; } \
    \\  else if (tg.x < t2) { X = xv; Y = yv; n = a.nv; wrow = a.nq + a.nk; tile = tg.x - t1; } \
    \\  else if (tg.x < t3) { Y = yr; n = a.nr; wrow = a.nq + a.nk + a.nv; tile = tg.x - t2; } \
    \\  else if (tg.x < t4) { Y = ys; n = a.ns; wrow = a.nq + a.nk + a.nv + a.nr; tile = tg.x - t3; } \
    \\  else { Y = yg; n = a.ng; wrow = a.nq + a.nk + a.nv + a.nr + a.ns; tile = tg.x - t4; } \
    \\  threadgroup float part[NP]; \
    \\  ink2_small_q8_core<MR, false, bfloat>(X, W + ulong(wrow) * a.k, S + ulong(wrow) * (a.k >> 6u), Y, a.rows, n, a.k, n, MR * tg.y, 32u * tile, sg, lane, part); \
    \\}
    \\SMALL_Q8_DENSE6(tf_ink2_small_q8_dense6_1, 1u, 256)
    \\SMALL_Q8_DENSE6(tf_ink2_small_q8_dense6_8, 8u, 2048)
    \\SMALL_Q8_DENSE6(tf_ink2_small_q8_dense6_16, 16u, 4096)
    \\#undef SMALL_Q8_DENSE6
    \\
    \\// Coalesced uint4 Q8/64 -> BF16 SLC-resident dequant + native Metal 4 dynamic-K matmul2d(64, 128) prefill.
    \\struct Ink2BfDyn3Args { uint rows, k, n0, n1, n2, pad; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_q8_deq_bf16(
    \\    const device char* W [[buffer(0)]], const device float* S [[buffer(1)]],
    \\    device bfloat* Dst [[buffer(2)]], constant Ink2Q8DenseArgs& a [[buffer(3)]],
    \\    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    \\  const uint n = tg.y, g = tg.x * 64u + (t >> 2), gpr = a.k >> 6u;
    \\  if (n >= a.n || g >= gpr) return;
    \\  const uint hx0 = t & 3u, hc = hx0 << 2;
    \\  const float sc = S[ulong(n) * gpr + g];
    \\  const uint4 pk = *(const device uint4*)(W + ulong(n) * a.k + (g << 6u) + (hx0 << 4u));
    \\  device bfloat* out = Dst + ulong(n) * a.k + (g << 6u) + hc;
    \\  *(device bfloat4*)(out)       = bfloat4(float4(as_type<char4>(pk.x)) * sc);
    \\  *(device bfloat4*)(out + 16u) = bfloat4(float4(as_type<char4>(pk.y)) * sc);
    \\  *(device bfloat4*)(out + 32u) = bfloat4(float4(as_type<char4>(pk.z)) * sc);
    \\  *(device bfloat4*)(out + 48u) = bfloat4(float4(as_type<char4>(pk.w)) * sc);
    \\}
    \\inline void ink2_small_bf16_dyn_core(
    \\    const device bfloat* X, const device bfloat* W, device bfloat* Y,
    \\    uint rows, uint n, uint k, uint ldy, uint tg_y, uint tile_x) {
    \\  const uint m0 = 64u * tg_y, n0 = 128u * tile_x;
    \\  if (m0 >= rows || n0 >= n) return;
    \\  using namespace mpp::tensor_ops;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
    \\      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(k), int(rows)));
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
    \\      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(k), int(n)));
    \\  constexpr auto desc = matmul2d_descriptor(
    \\      64, 128, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroups<4>> op;
    \\  auto sA = tA.slice(0, int(m0));
    \\  auto sB = tB.slice(0, int(n0));
    \\  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    \\  op.run(sA, sB, acc);
    \\  if (m0 + 64u <= rows && n0 + 128u <= n) {
    \\    auto out_bf = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
    \\    TF_UNROLL for (ushort e = 0; e < acc.get_capacity(); ++e) out_bf[e] = bfloat(acc[e]);
    \\    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
    \\        Y + ulong(m0) * ldy + n0, dextents<int32_t, 2>(int(ldy), 64));
    \\    out_bf.store(tC.slice<128, 64>(0, 0));
    \\    return;
    \\  }
    \\  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    \\    if (acc.is_valid_element(e)) {
    \\      const auto idx = acc.get_multidimensional_index(e);
    \\      const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
    \\      if (r < rows && c < n) Y[ulong(r) * ldy + c] = bfloat(acc[e]);
    \\    }
    \\  }
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_small_bf16_dyn(
    \\    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    \\    device bfloat* Y [[buffer(2)]], constant Ink2Q8DenseArgs& a [[buffer(3)]],
    \\    uint2 tg [[threadgroup_position_in_grid]]) {
    \\  ink2_small_bf16_dyn_core(X, W, Y, a.rows, a.n, a.k, a.ldy, tg.y, tg.x);
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_small_bf16_dyn3(
    \\    const device bfloat* x0 [[buffer(0)]], const device bfloat* x1 [[buffer(1)]], const device bfloat* x2 [[buffer(2)]],
    \\    const device bfloat* W [[buffer(3)]], device bfloat* y0 [[buffer(4)]], device bfloat* y1 [[buffer(5)]],
    \\    device bfloat* y2 [[buffer(6)]], constant Ink2BfDyn3Args& a [[buffer(7)]],
    \\    uint2 tg [[threadgroup_position_in_grid]]) {
    \\  const uint t0 = (a.n0 + 127u) / 128u, t1 = t0 + (a.n1 + 127u) / 128u;
    \\  if (tg.x < t0) ink2_small_bf16_dyn_core(x0, W, y0, a.rows, a.n0, a.k, a.n0, tg.y, tg.x);
    \\  else if (tg.x < t1) ink2_small_bf16_dyn_core(x1, W + ulong(a.n0) * a.k, y1, a.rows, a.n1, a.k, a.n1, tg.y, tg.x - t0);
    \\  else ink2_small_bf16_dyn_core(x2, W + ulong(a.n0 + a.n1) * a.k, y2, a.rows, a.n2, a.k, a.n2, tg.y, tg.x - t1);
    \\}
    \\
    \\// Coalesced 8-lane/vocab transposed Q8/64-phi Small DSpark mode-0 logits (256 threads = 32x8 lanes, 0 stride, 256 vocab/TG).
    \\struct Ink2DsparkLogitsQ8Args { uint count, phi_stride, base_stride, streams; };
    \\struct Ink2DsparkGroupStat { float m, l, best_v; uint best_id; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_dspark_logits_q8(
    \\    const device bfloat* base [[buffer(0)]], const device char* phi_q8 [[buffer(1)]],
    \\    const device float* phi_s [[buffer(2)]], const device bfloat* beta [[buffer(3)]],
    \\    const device bfloat* lambda [[buffer(4)]], device bfloat* out [[buffer(5)]],
    \\    device Ink2DsparkGroupStat* stats [[buffer(6)]], constant Ink2DsparkLogitsQ8Args& a [[buffer(7)]],
    \\    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup float sh_lam[8][256], sh_m[8], sh_l[8], sh_bv[8];
    \\  threadgroup uint sh_bi[8];
    \\  const uint S = a.streams, groups = (a.count + 255u) / 256u;
    \\  if (S == 0u || S > 8u) return;
    \\  for (uint i = tid; i < S * 256u; i += 256u) sh_lam[i >> 8u][i & 255u] = float(lambda[i]);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint sub_id = tid >> 3u, sub_lane = tid & 7u;
    \\  const uint g_idx = sub_lane >> 1u, d0 = sub_lane * 32u;
    \\  float lv_arr[8][8];
    \\  float tm[8], tbv[8]; uint tbi[8];
    \\  for (uint s = 0u; s < S; ++s) { tm[s] = -INFINITY; tbv[s] = -INFINITY; tbi[s] = 0xffffffffu; }
    \\  for (uint it = 0u; it < 8u; ++it) {
    \\    const uint v = tg * 256u + it * 32u + sub_id;
    \\    if (v < a.count) {
    \\      const device char* pv = phi_q8 + ulong(v) * 256u + d0;
    \\      const uint4 w0 = *(const device uint4*)(pv);
    \\      const uint4 w1 = *(const device uint4*)(pv + 16u);
    \\      const float sc = phi_s[ulong(v) * 4u + g_idx];
    \\      const float bval = (sub_lane == 0u) ? float(beta[v]) : 0.0f;
    \\      for (uint s = 0u; s < S; ++s) {
    \\        const threadgroup float* ls = &sh_lam[s][d0];
    \\        float acc = 0.0f;
    \\        TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\          acc += dot(float4(as_type<char4>(w0[j])), *(const threadgroup float4*)(ls + j * 4u)) +
    \\                 dot(float4(as_type<char4>(w1[j])), *(const threadgroup float4*)(ls + 16u + j * 4u));
    \\        }
    \\        float sum = acc * sc;
    \\        sum += simd_shuffle_xor(sum, ushort(4));
    \\        sum += simd_shuffle_xor(sum, ushort(2));
    \\        sum += simd_shuffle_xor(sum, ushort(1));
    \\        if (sub_lane == 0u) {
    \\          const bfloat bias = bfloat(bval + sum);
    \\          const bfloat logit = bfloat(float(base[ulong(s) * a.base_stride + v]) + float(bias));
    \\          const bfloat capped = bfloat(30.0f * tanh(float(logit) / 30.0f));
    \\          out[ulong(s) * a.count + v] = capped;
    \\          const float fv = float(capped);
    \\          lv_arr[s][it] = fv;
    \\          tm[s] = max(tm[s], fv);
    \\          if (fv > tbv[s] || (fv == tbv[s] && v < tbi[s])) { tbv[s] = fv; tbi[s] = v; }
    \\        }
    \\      }
    \\    } else if (sub_lane == 0u) {
    \\      for (uint s = 0u; s < S; ++s) lv_arr[s][it] = -INFINITY;
    \\    }
    \\  }
    \\  for (uint s = 0u; s < S; ++s) {
    \\    const float sm = simd_max(tm[s]);
    \\    float tsum = 0.0f;
    \\    if (sub_lane == 0u) for (uint it = 0u; it < 8u; ++it) {
    \\      if (tg * 256u + it * 32u + sub_id < a.count) tsum += exp(lv_arr[s][it] - sm);
    \\    }
    \\    const float sl = simd_sum(tsum);
    \\    const float sbv = simd_max(tbv[s]);
    \\    const uint sbi = simd_min((tbv[s] == sbv) ? tbi[s] : 0xffffffffu);
    \\    if (lane == 0u) { sh_m[sg] = sm; sh_l[sg] = sl; sh_bv[sg] = sbv; sh_bi[sg] = sbi; }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0u) {
    \\      float gm = -INFINITY, gl = 0.0f, gbv = -INFINITY; uint gbi = 0xffffffffu;
    \\      for (uint k = 0u; k < 8u; ++k) {
    \\        if (sh_m[k] > gm) { gl = (gm == -INFINITY ? 0.0f : gl * exp(gm - sh_m[k])) + sh_l[k]; gm = sh_m[k]; }
    \\        else if (sh_m[k] != -INFINITY) gl += sh_l[k] * exp(sh_m[k] - gm);
    \\        if (sh_bv[k] > gbv || (sh_bv[k] == gbv && sh_bi[k] < gbi)) { gbv = sh_bv[k]; gbi = sh_bi[k]; }
    \\      }
    \\      stats[ulong(s) * groups + tg] = { gm, gl, gbv, gbi };
    \\    }
    \\    if (s + 1u < S) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
;
