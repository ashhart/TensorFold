//! Strictly 0-ULP byte-for-byte parity test for direct-KV Metal 4 NAX prefill vs main's mg_attn_prefill_nax.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const Kernels = mg.kernels.Kernels;
const AttnArgs = mg.kernels.AttnArgs;
const RowMeta = mg.kernels.RowMeta;

const ref_metal_src =
    \\#include <metal_stdlib>
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\inline float mg_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
    \\struct RowMeta { uint slot; uint pos; };
    \\struct AttnArgs {
    \\  uint rows; uint n_heads; uint n_kv; uint head_dim;
    \\  uint kv_stride_slot; uint ring_mask; uint window; uint splits; float sm_scale;
    \\};
    \\inline void mg_nax_load_kv32_ref(
    \\    device const bfloat* cache, ulong slot_base, ulong kvh_off, ulong step_stride,
    \\    uint kb, uint bk, bool is_sliding, uint ring_mask, threadgroup bfloat* sm_kv, uint tid) {
    \\  const uint row_base = tid >> 5;
    \\  const uint col = tid & 31u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint step = 0u; step < 8u; ++step) {
    \\    const uint j = step * 4u + row_base;
    \\    threadgroup uint2* dst = reinterpret_cast<threadgroup uint2*>(sm_kv + j * 128u);
    \\    if (j < bk) {
    \\      const uint k_pos = kb + j;
    \\      const uint cpos = is_sliding ? (k_pos & ring_mask) : k_pos;
    \\      device const uint2* src = reinterpret_cast<device const uint2*>(cache + slot_base + ulong(cpos) * step_stride + kvh_off);
    \\      dst[col] = src[col];
    \\    } else {
    \\      dst[col] = uint2(0u);
    \\    }
    \\  }
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_prefill_nax_ref(
    \\    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    \\    device const bfloat* v_cache [[buffer(2)]], device const RowMeta* mrows [[buffer(3)]],
    \\    device const bfloat* gate [[buffer(4)]], device bfloat* out [[buffer(5)]],
    \\    constant AttnArgs& a [[buffer(6)]],
    \\    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  using namespace mpp::tensor_ops;
    \\  const uint kvh = tg.x;
    \\  const uint r0 = tg.y * 2u;
    \\  if (kvh >= a.n_kv || r0 >= a.rows) return;
    \\  const uint r1 = min(r0 + 1u, a.rows - 1u);
    \\  const bool has_r1 = (r0 + 1u) < a.rows;
    \\  const RowMeta mr0 = mrows[r0], mr1 = mrows[r1];
    \\  const uint slot = mr0.slot, q0_pos = mr0.pos, q1_pos = mr1.pos;
    \\  const bool is_sliding = (a.ring_mask != 0u);
    \\  const uint k_min = (is_sliding && (q0_pos + 1u) > a.window) ? (q0_pos + 1u - a.window) : 0u;
    \\  const uint k_max = max(q0_pos, q1_pos) + 1u;
    \\  threadgroup bfloat sm_kv[32u * 128u];
    \\  threadgroup float sm_s0[16u * 32u], sm_s1[16u * 32u];
    \\  threadgroup bfloat sm_p0[16u * 32u], sm_p1[16u * 32u];
    \\  threadgroup float sm_a0[16u], sm_a1[16u];
    \\  constexpr auto desc_qk = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    \\  constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;
    \\  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tkv(sm_kv, extents<int32_t, 128, 32>());
    \\  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts0(sm_s0, extents<int32_t, 32, 16>());
    \\  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts1(sm_s1, extents<int32_t, 32, 16>());
    \\  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp0(sm_p0, extents<int32_t, 32, 16>());
    \\  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp1(sm_p1, extents<int32_t, 32, 16>());
    \\  const ulong q0_off = (ulong(r0) * a.n_heads + ulong(kvh) * 16u) * 128u;
    \\  const ulong q1_off = (ulong(r1) * a.n_heads + ulong(kvh) * 16u) * 128u;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq0(const_cast<device bfloat*>(q + q0_off), dextents<int32_t, 2>(128, 16));
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq1(const_cast<device bfloat*>(q + q1_off), dextents<int32_t, 2>(128, 16));
    \\  auto p0s = tp0.slice(0, 0), p1s = tp1.slice(0, 0);
    \\  auto v0s = tkv.slice(0, 0);
    \\  auto a0_lo = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    \\  auto a0_hi = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    \\  auto a1_lo = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p1s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    \\  auto a1_hi = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p1s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    \\  for (ushort i = 0; i < a0_lo.get_capacity(); ++i) { a0_lo[i] = 0.0f; a0_hi[i] = 0.0f; a1_lo[i] = 0.0f; a1_hi[i] = 0.0f; }
    \\  float m0[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY }, l0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\  float m1[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY }, l1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
    \\  const ulong kvh_off = ulong(kvh) * 128u, step_stride = ulong(a.n_kv) * 128u;
    \\  for (uint kb = k_min; kb < k_max; kb += 32u) {
    \\    const uint bk = min(32u, k_max - kb);
    \\    mg_nax_load_kv32_ref(k_cache, slot_base, kvh_off, step_stride, kb, bk, is_sliding, a.ring_mask, sm_kv, tid);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\      auto q0a = tq0.slice(0, 0), q0b = tq0.slice(64, 0);
    \\      auto ka = tkv.slice(0, 0), kb_s = tkv.slice(64, 0);
    \\      auto s0 = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q0a)>, metal::remove_addrspace_t<decltype(ka)>, float>();
    \\      for (ushort i = 0; i < s0.get_capacity(); ++i) s0[i] = 0.0f;
    \\      op_qk.run(q0a, ka, s0); op_qk.run(q0b, kb_s, s0); s0.store(ts0);
    \\      if (has_r1) {
    \\        auto q1a = tq1.slice(0, 0), q1b = tq1.slice(64, 0);
    \\        auto s1 = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q1a)>, metal::remove_addrspace_t<decltype(ka)>, float>();
    \\        for (ushort i = 0; i < s1.get_capacity(); ++i) s1[i] = 0.0f;
    \\        op_qk.run(q1a, ka, s1); op_qk.run(q1b, kb_s, s1); s1.store(ts1);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint k_pos = kb + lane;
    \\    const bool ok0_k = (lane < bk) && (k_pos <= q0_pos) && (!is_sliding || (q0_pos - k_pos) < a.window);
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      const uint h = sg * 4u + i;
    \\      const float sc = ok0_k ? (sm_s0[h * 32u + lane] * a.sm_scale) : -INFINITY;
    \\      const float tm = simd_max(sc), nm = max(m0[i], tm);
    \\      const float alpha = (m0[i] == -INFINITY) ? 0.0f : precise::exp(m0[i] - nm);
    \\      const float p = (ok0_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
    \\      l0[i] = l0[i] * alpha + simd_sum(p); m0[i] = nm; sm_p0[h * 32u + lane] = bfloat(p);
    \\      if (lane == 0u) sm_a0[h] = alpha;
    \\    }
    \\    if (has_r1) {
    \\      const bool ok1_k = (lane < bk) && (k_pos <= q1_pos) && (!is_sliding || (q1_pos - k_pos) < a.window);
    \\      for (uint i = 0u; i < 4u; ++i) {
    \\        const uint h = sg * 4u + i;
    \\        const float sc = ok1_k ? (sm_s1[h * 32u + lane] * a.sm_scale) : -INFINITY;
    \\        const float tm = simd_max(sc), nm = max(m1[i], tm);
    \\        const float alpha = (m1[i] == -INFINITY) ? 0.0f : precise::exp(m1[i] - nm);
    \\        const float p = (ok1_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
    \\        l1[i] = l1[i] * alpha + simd_sum(p); m1[i] = nm; sm_p1[h * 32u + lane] = bfloat(p);
    \\        if (lane == 0u) sm_a1[h] = alpha;
    \\      }
    \\    }
    \\    mg_nax_load_kv32_ref(v_cache, slot_base, kvh_off, step_stride, kb, bk, is_sliding, a.ring_mask, sm_kv, tid);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
    \\      if (a0_lo.is_valid_element(i)) { const uint h = uint(a0_lo.get_multidimensional_index(i)[1]); a0_lo[i] *= sm_a0[h]; a0_hi[i] *= sm_a0[h]; }
    \\      if (has_r1 && a1_lo.is_valid_element(i)) { const uint h = uint(a1_lo.get_multidimensional_index(i)[1]); a1_lo[i] *= sm_a1[h]; a1_hi[i] *= sm_a1[h]; }
    \\    }
    \\    {
    \\      auto p0 = tp0.slice(0, 0), va = tkv.slice(0, 0), vb = tkv.slice(64, 0);
    \\      op_pv.run(p0, va, a0_lo); op_pv.run(p0, vb, a0_hi);
    \\      if (has_r1) { auto p1 = tp1.slice(0, 0); op_pv.run(p1, va, a1_lo); op_pv.run(p1, vb, a1_hi); }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (lane == 0u) {
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\      const uint h = sg * 4u + i;
    \\      sm_a0[h] = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
    \\      if (has_r1) sm_a1[h] = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  device bfloat* o0 = out + q0_off; device const bfloat* g0 = gate + q0_off;
    \\  for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
    \\    if (a0_lo.is_valid_element(i)) {
    \\      const auto idx = a0_lo.get_multidimensional_index(i);
    \\      const float inv = sm_a0[uint(idx[1])];
    \\      const ulong off_lo = ulong(idx[1]) * 128u + uint(idx[0]);
    \\      o0[off_lo] = bfloat(mg_sigmoid(float(g0[off_lo])) * float(bfloat(a0_lo[i] * inv)));
    \\      o0[off_lo + 64u] = bfloat(mg_sigmoid(float(g0[off_lo + 64u])) * float(bfloat(a0_hi[i] * inv)));
    \\    }
    \\  }
    \\  if (has_r1) {
    \\    device bfloat* o1 = out + q1_off; device const bfloat* g1 = gate + q1_off;
    \\    for (ushort i = 0; i < a1_lo.get_capacity(); ++i) {
    \\      if (a1_lo.is_valid_element(i)) {
    \\        const auto idx = a1_lo.get_multidimensional_index(i);
    \\        const float inv = sm_a1[uint(idx[1])];
    \\        const ulong off_lo = ulong(idx[1]) * 128u + uint(idx[0]);
    \\        o1[off_lo] = bfloat(mg_sigmoid(float(g1[off_lo])) * float(bfloat(a1_lo[i] * inv)));
    \\        o1[off_lo + 64u] = bfloat(mg_sigmoid(float(g1[off_lo + 64u])) * float(bfloat(a1_hi[i] * inv)));
    \\      }
    \\    }
    \\  }
    \\}
;

const Case = struct {
    label: []const u8,
    rows: u32,
    pos0: u32,
    slot: u32 = 0,
    slots_total: u32 = 1,
    window: u32 = 0,
    ring_size: u32 = 0,
    seed: u64,
};

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn fillBf(rng: std.Random, dst: []u16, scale: f32) void {
    for (dst) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn runCase(dev: mtl.Device, queue: mtl.Queue, k: *const Kernels, ref_pipe: mtl.Pipeline, tc: Case) !void {
    const n_heads: u32 = 32;
    const n_kv: u32 = 2;
    const hd: u32 = 128;
    const is_sliding = tc.ring_size != 0;
    const kv_stride: u32 = if (is_sliding) tc.ring_size else (tc.pos0 + tc.rows + 19);
    const q_elems: usize = @as(usize, tc.rows) * n_heads * hd;
    const kv_elems: usize = @as(usize, tc.slots_total) * kv_stride * n_kv * hd;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const b_q = try dev.buffer(q_elems * 2, opts);
    defer b_q.deinit();
    const b_k = try dev.buffer(kv_elems * 2, opts);
    defer b_k.deinit();
    const b_v = try dev.buffer(kv_elems * 2, opts);
    defer b_v.deinit();
    const b_g = try dev.buffer(q_elems * 2, opts);
    defer b_g.deinit();
    const b_mr = try dev.buffer(@as(usize, tc.rows) * @sizeOf(RowMeta), opts);
    defer b_mr.deinit();
    const b_ref = try dev.buffer(q_elems * 2, opts);
    defer b_ref.deinit();
    const b_got = try dev.buffer(q_elems * 2, opts);
    defer b_got.deinit();

    var prng = std.Random.DefaultPrng.init(tc.seed);
    const rng = prng.random();
    fillBf(rng, b_q.slice(u16, q_elems), 1.8);
    fillBf(rng, b_k.slice(u16, kv_elems), 1.8);
    fillBf(rng, b_v.slice(u16, kv_elems), 1.2);
    fillBf(rng, b_g.slice(u16, q_elems), 1.5);
    // Poison keys past k_max with NaN on full layers to prove direct-KV dextents never over-reads past bk.
    if (!is_sliding) {
        const end_off: usize = (@as(usize, tc.slot) * kv_stride + tc.pos0 + tc.rows) * n_kv * hd;
        const slot_end: usize = (@as(usize, tc.slot) + 1) * kv_stride * n_kv * hd;
        @memset(b_k.slice(u16, kv_elems)[end_off..slot_end], 0x7fc0);
        @memset(b_v.slice(u16, kv_elems)[end_off..slot_end], 0x7fc0);
    }
    for (b_mr.slice(RowMeta, tc.rows), 0..) |*mr, r| {
        mr.* = .{ .slot = tc.slot, .pos = tc.pos0 + @as(u32, @intCast(r)) };
    }
    @memset(b_ref.slice(u16, q_elems), 0xdead);
    @memset(b_got.slice(u16, q_elems), 0xbeef);

    const args = AttnArgs{
        .rows = tc.rows,
        .n_heads = n_heads,
        .n_kv = n_kv,
        .head_dim = hd,
        .kv_stride_slot = kv_stride,
        .ring_mask = if (is_sliding) tc.ring_size - 1 else 0,
        .window = tc.window,
        .splits = 1,
        .sm_scale = 1.0 / @sqrt(@as(f32, hd)),
    };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);

    enc.setPipeline(ref_pipe);
    enc.setBuffer(b_q, 0, 0);
    enc.setBuffer(b_k, 0, 1);
    enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_mr, 0, 3);
    enc.setBuffer(b_g, 0, 4);
    enc.setBuffer(b_ref, 0, 5);
    enc.setValue(args, 6);
    enc.dispatchGroups(mtl.Size.of(n_kv, (tc.rows + 1) / 2, 1), mtl.Size.of(128, 1, 1));

    k.attnPrefill(enc, .{ .buf = b_q }, .{ .buf = b_k }, .{ .buf = b_v }, .{ .buf = b_mr }, .{ .buf = b_g }, .{ .buf = b_got }, args);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("GPU failure on {s}: {s}\n", .{ tc.label, why });
        return error.GpuFailed;
    }

    const want = b_ref.slice(u16, q_elems);
    const got = b_got.slice(u16, q_elems);
    if (!std.mem.eql(u16, want, got)) {
        const diff = std.mem.indexOfDiff(u16, want, got).?;
        std.debug.print("FAIL 0-ULP {s}: mismatch at elem {d} (want 0x{x:0>4}, got 0x{x:0>4})\n", .{ tc.label, diff, want[diff], got[diff] });
        return error.ParityMismatch;
    }

    // For full layers, also confirm mg_attn_prefill_nax (ring_mask == 0) is byte-for-byte identical.
    if (!is_sliding) {
        @memset(b_got.slice(u16, q_elems), 0xcafe);
        const cb2 = queue.commandBuffer();
        const enc2 = cb2.compute(.serial);
        enc2.setPipeline(k.attn_prefill_nax.?);
        enc2.setBuffer(b_q, 0, 0);
        enc2.setBuffer(b_k, 0, 1);
        enc2.setBuffer(b_v, 0, 2);
        enc2.setBuffer(b_mr, 0, 3);
        enc2.setBuffer(b_g, 0, 4);
        enc2.setBuffer(b_got, 0, 5);
        enc2.setValue(args, 6);
        enc2.dispatchGroups(mtl.Size.of(n_kv, (tc.rows + 1) / 2, 1), mtl.Size.of(128, 1, 1));
        enc2.end();
        cb2.commit();
        cb2.wait();
        if (cb2.failure() != null) return error.GpuFailed;
        try std.testing.expectEqualSlices(u16, want, b_got.slice(u16, q_elems));
    }
}

test "Muse Glimmer NAX prefill direct-KV is strictly 0-ULP byte-identical to main mg_attn_prefill_nax" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const queue = try dev.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try Kernels.init(dev, lib);
    defer k.deinit();
    try std.testing.expect(k.attn_prefill_nax != null);
    try std.testing.expect(k.attn_prefill_nax_full != null);

    // Confirm mg_attn_prefill_nax_full drops the 8192-byte sm_kv staging buffer.
    const tg_full = mtl.objc.msg(usize, k.attn_prefill_nax_full.?.id, "staticThreadgroupMemoryLength", .{});
    const tg_slide = mtl.objc.msg(usize, k.attn_prefill_nax.?.id, "staticThreadgroupMemoryLength", .{});
    try std.testing.expect(tg_full <= 6304);
    try std.testing.expect(tg_slide <= 14496);
    try std.testing.expectEqual(@as(usize, 8192), tg_slide - tg_full);

    const ref_lib = try mtl.Library.fromSource(dev, ref_metal_src, mtl.CompileOptions.mlx());
    defer ref_lib.deinit();
    const ref_pipe = try mtl.Pipeline.init(dev, ref_lib, "mg_attn_prefill_nax_ref", false);
    defer ref_pipe.deinit();

    const cases = [_]Case{
        .{ .label = "full_odd_tail_17", .rows = 17, .pos0 = 0, .seed = 0x10962_001 },
        .{ .label = "full_cross_tile_33", .rows = 33, .pos0 = 0, .seed = 0x10962_002 },
        .{ .label = "full_exact_64", .rows = 64, .pos0 = 0, .seed = 0x10962_003 },
        .{ .label = "full_deep_multislot_67", .rows = 67, .pos0 = 97, .slot = 1, .slots_total = 2, .seed = 0x10962_004 },
        .{ .label = "sliding_nowrap_35", .rows = 35, .pos0 = 0, .window = 64, .ring_size = 128, .seed = 0x10962_005 },
        .{ .label = "sliding_midtile_wrap_35", .rows = 35, .pos0 = 115, .window = 64, .ring_size = 128, .seed = 0x10962_006 },
        .{ .label = "sliding_deep_wrap_multislot_37", .rows = 37, .pos0 = 240, .slot = 1, .slots_total = 2, .window = 64, .ring_size = 128, .seed = 0x10962_007 },
        .{ .label = "sliding_consec_wraps_19", .rows = 19, .pos0 = 25, .window = 12, .ring_size = 16, .seed = 0x10962_008 },
    };
    for (cases) |tc| try runCase(dev, queue, &k, ref_pipe, tc);
}
