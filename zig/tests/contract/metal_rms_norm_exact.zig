//! Byte-identity and planted-control checks for shared Metal RMS norm helpers and df_norm macros (#2251).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ink_exl3 = @import("inkling2_exl3_sources");

const mm_baseline =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct mm_args { uint rows, width, heads, dim, pos, stride, bits, group; float eps, alpha, limit, scale; };
    \\struct mm_norm16_args { uint rows, width; float eps; };
    \\inline void mm_norm_row_ref(const device float* x, const device bfloat* w, uint width, float eps,
    \\                            device bfloat* out, uint t, uint n, threadgroup float* part) {
    \\  float sum = 0.0f;
    \\  for (uint i = t; i < width; i += n) sum = fma(x[i], x[i], sum);
    \\  sum = simd_sum(sum);
    \\  if (t % 32 == 0) part[t / 32] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < n / 32; ++s) total += part[s];
    \\  const float inv = precise::rsqrt(total / float(width) + eps);
    \\  for (uint i = t; i < width; i += n) out[i] = bfloat(x[i] * inv * (1.0f + float(w[i])));
    \\}
    \\[[kernel]] void mm_norm_ref(const device float* R [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    \\    constant mm_args& a [[buffer(2)]], device bfloat* out [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    \\    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  mm_norm_row_ref(R + (size_t)row * a.width, w, a.width, a.eps, out + (size_t)row * a.width, t, n, part);
    \\}
    \\[[kernel]] void mm_add_norm_ref(device float* R [[buffer(0)]], const device bfloat* X [[buffer(1)]],
    \\    const device bfloat* w [[buffer(2)]], constant mm_args& a [[buffer(3)]], device bfloat* out [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    \\    uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  device float* x = R + (size_t)row * a.width;
    \\  for (uint i = t; i < a.width; i += n) x[i] = float(bfloat(x[i] + float(X[(size_t)row * a.width + i])));
    \\  threadgroup_barrier(mem_flags::mem_device);
    \\  mm_norm_row_ref(x, w, a.width, a.eps, out + (size_t)row * a.width, t, n, part);
    \\}
    \\[[kernel]] void mm_norm16_ref(const device bfloat* X [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    \\    constant mm_norm16_args& a [[buffer(2)]], device bfloat* out [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    \\    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  const device bfloat* x = X + (size_t)row * a.width;
    \\  float sum = 0.0f;
    \\  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
    \\  sum = simd_sum(sum);
    \\  if (t % 32 == 0) part[t / 32] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < n / 32; ++s) total += part[s];
    \\  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
    \\  for (uint i = t; i < a.width; i += n) out[(size_t)row * a.width + i] = bfloat(float(x[i]) * inv * (1.0f + float(w[i])));
    \\}
;

const sp_baseline =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct sp_args { uint rows, width, heads, bits, group; float eps; };
    \\inline void sp_norm_row_ref(const device float* x, const device bfloat* w, constant sp_args& a, device bfloat* out,
    \\    float sum, uint t, uint n, threadgroup float* part) {
    \\  sum = simd_sum(sum);
    \\  if (t % 32 == 0) part[t / 32] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < n / 32; ++s) total += part[s];
    \\  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
    \\  for (uint i = t; i < a.width; i += n) out[i] = bfloat(float(w[i]) * (x[i] * inv));
    \\}
    \\[[kernel]] void sp_norm_ref(const device float* R [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    \\    constant sp_args& a [[buffer(2)]], device bfloat* out [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    \\    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  const device float* x = R + (size_t)row * a.width;
    \\  float sum = 0.0f;
    \\  for (uint i = t; i < a.width; i += n) sum = fma(x[i], x[i], sum);
    \\  sp_norm_row_ref(x, w, a, out + (size_t)row * a.width, sum, t, n, part);
    \\}
    \\[[kernel]] void sp_add_norm_ref(device float* R [[buffer(0)]], const device bfloat* X [[buffer(1)]],
    \\    const device bfloat* w [[buffer(2)]], constant sp_args& a [[buffer(3)]], device bfloat* out [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    \\    uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  device float* x = R + (size_t)row * a.width;
    \\  float sum = 0.0f;
    \\  for (uint i = t; i < a.width; i += n) {
    \\    const float v = x[i] + float(X[(size_t)row * a.width + i]);
    \\    x[i] = v;
    \\    sum = fma(v, v, sum);
    \\  }
    \\  sp_norm_row_ref(x, w, a, out + (size_t)row * a.width, sum, t, n, part);
    \\}
;

const rc_baseline =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\#define TF_UNROLL_4 _Pragma("clang loop unroll(full)")
    \\constant constexpr uint RC_NP = 32;
    \\struct rc_args { uint rows, width, flags; float eps, scale, blend; };
    \\constant constexpr uint RC_ADD = 1;
    \\constant constexpr uint RC_LERP = 2;
    \\inline float rc_inv_ref(float sum, constant rc_args& a, uint t, uint n, threadgroup float* part) {
    \\  sum = simd_sum(sum);
    \\  if (t % 32 == 0) part[t / 32] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < n / 32; ++s) total += part[s];
    \\  return precise::rsqrt(total / float(a.width) + a.eps);
    \\}
    \\inline bfloat rc_lerp_ref(float s, float e, float w) {
    \\  return bfloat(fabs(w) < 0.5f ? fma(w, e - s, s) : fma(w - 1.0f, e - s, e));
    \\}
    \\[[max_total_threads_per_threadgroup(256)]] [[kernel]] void rc_add_norm_ref(
    \\    device bfloat* R [[buffer(0)]], const device bfloat* Y [[buffer(1)]],
    \\    const device bfloat* w_post [[buffer(2)]], const device bfloat* w_next [[buffer(3)]],
    \\    const device bfloat* V0 [[buffer(4)]], constant rc_args& a [[buffer(5)]], device bfloat* X [[buffer(6)]],
    \\    device bfloat* VX [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
    \\    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part_y[32], part_r[32];
    \\  const size_t base = (size_t)row * a.width;
    \\  float r[RC_NP];
    \\  TF_UNROLL_4
    \\  for (uint p = 0; p < RC_NP; ++p) r[p] = t + p * n < a.width ? float(R[base + t + p * n]) : 0.0f;
    \\  if (a.flags & RC_ADD) {
    \\    float y[RC_NP], sum = 0.0f;
    \\    TF_UNROLL_4
    \\    for (uint p = 0; p < RC_NP; ++p) {
    \\      y[p] = t + p * n < a.width ? float(Y[base + t + p * n]) : 0.0f;
    \\      sum = fma(y[p], y[p], sum);
    \\    }
    \\    const float inv = rc_inv_ref(sum, a, t, n, part_y);
    \\    TF_UNROLL_4
    \\    for (uint p = 0; p < RC_NP; ++p) {
    \\      if (t + p * n >= a.width) continue;
    \\      const float normed = float(bfloat(float(w_post[t + p * n]) * float(bfloat(y[p] * inv))));
    \\      r[p] = float(bfloat(r[p] + normed));
    \\      R[base + t + p * n] = bfloat(r[p]);
    \\    }
    \\  }
    \\  float sum = 0.0f;
    \\  TF_UNROLL_4
    \\  for (uint p = 0; p < RC_NP; ++p) sum = fma(r[p], r[p], sum);
    \\  const float inv = rc_inv_ref(sum, a, t, n, part_r);
    \\  TF_UNROLL_4
    \\  for (uint p = 0; p < RC_NP; ++p) {
    \\    const uint i = t + p * n;
    \\    if (i >= a.width) continue;
    \\    const bfloat x = bfloat(float(w_next[i]) * float(bfloat(r[p] * inv)));
    \\    X[base + i] = x;
    \\    if (a.flags & RC_LERP) VX[base + i] = rc_lerp_ref(float(V0[base + i]), float(x), a.blend);
    \\  }
    \\}
;

const df_baseline =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct df_norm_args { uint rows, width; float eps; uint add; };
    \\inline void df_norm_row_ref(device float* x, const device bfloat* w, uint width, float eps, device bfloat* out,
    \\    uint t, uint n, threadgroup float* part) {
    \\  float sum = 0.0f;
    \\  for (uint i = t; i < width; i += n) sum = fma(x[i], x[i], sum);
    \\  sum = simd_sum(sum);
    \\  if (t % 32 == 0) part[t / 32] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < n / 32; ++s) total += part[s];
    \\  const float inv = precise::rsqrt(total / float(width) + eps);
    \\  for (uint i = t; i < width; i += n) out[i] = bfloat(float(w[i]) * float(bfloat(x[i] * inv)));
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void df_norm_ref(
    \\    device float* R [[buffer(0)]], const device bfloat* X [[buffer(1)]],
    \\    const device bfloat* w [[buffer(2)]], constant df_norm_args& a [[buffer(3)]], device bfloat* out [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    \\    uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  device float* x = R + (size_t)row * a.width;
    \\  if (a.add)
    \\    for (uint i = t; i < a.width; i += n) x[i] = float(bfloat(x[i] + float(X[(size_t)row * a.width + i])));
    \\  threadgroup_barrier(mem_flags::mem_device);
    \\  df_norm_row_ref(x, w, a.width, a.eps, out + (size_t)row * a.width, t, n, part);
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void df_norm16_ref(
    \\    const device bfloat* X [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    \\    constant df_norm_args& a [[buffer(2)]], device bfloat* out [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    \\    uint t [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
    \\  threadgroup float part[32];
    \\  const device bfloat* x = X + (size_t)row * a.width;
    \\  float sum = 0.0f;
    \\  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
    \\  sum = simd_sum(sum);
    \\  if (t % 32 == 0) part[t / 32] = sum;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < n / 32; ++s) total += part[s];
    \\  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
    \\  for (uint i = t; i < a.width; i += n) out[(size_t)row * a.width + i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * inv)));
    \\}
;

const MmArgs = extern struct { rows: u32, width: u32, heads: u32 = 1, dim: u32 = 1, pos: u32 = 0, stride: u32 = 0, bits: u32 = 4, group: u32 = 64, eps: f32 = 1e-6, alpha: f32 = 1, limit: f32 = 1, scale: f32 = 1 };
const MmNorm16Args = extern struct { rows: u32, width: u32, eps: f32 = 1e-6 };
const SpArgs = extern struct { rows: u32, width: u32, heads: u32 = 1, bits: u32 = 4, group: u32 = 64, eps: f32 = 1e-6 };
const RcArgs = extern struct { rows: u32, width: u32, flags: u32 = 3, eps: f32 = 1e-6, scale: f32 = 1, blend: f32 = 0.37 };
const DfArgs = extern struct { rows: u32, width: u32, eps: f32 = 1e-6, add: u32 = 0 };

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| v.* = (rng.float(f32) - 0.5) * scale;
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| v.* = f32ToBf16Bits((rng.float(f32) - 0.5) * scale);
}

fn dupBytes(a: std.mem.Allocator, buf: mtl.Buffer, len: usize) ![]u8 {
    return a.dupe(u8, buf.contents()[0..len]);
}

fn runNorm4(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, in_bytes: []const u8, w_bytes: []const u8, args: anytype, out_len: usize, rows: usize) ![]u8 {
    const b_in = try device.buffer(in_bytes.len, mtl.ResourceOptions.shared);
    defer b_in.deinit();
    const b_w = try device.buffer(w_bytes.len, mtl.ResourceOptions.shared);
    defer b_w.deinit();
    const b_out = try device.buffer(out_len, mtl.ResourceOptions.shared);
    defer b_out.deinit();
    @memcpy(b_in.contents()[0..in_bytes.len], in_bytes);
    @memcpy(b_w.contents()[0..w_bytes.len], w_bytes);
    @memset(b_out.contents()[0..out_len], 0xaa);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(b_in, 0, 0);
    e.setBuffer(b_w, 0, 1);
    e.setValue(args, 2);
    e.setBuffer(b_out, 0, 3);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return dupBytes(a, b_out, out_len);
}

fn runAddNorm(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, r_bytes: []const u8, x_bytes: []const u8, w_bytes: []const u8, args: anytype, out_len: usize, rows: usize) !struct { r: []u8, out: []u8 } {
    const b_r = try device.buffer(r_bytes.len, mtl.ResourceOptions.shared);
    defer b_r.deinit();
    const b_x = try device.buffer(x_bytes.len, mtl.ResourceOptions.shared);
    defer b_x.deinit();
    const b_w = try device.buffer(w_bytes.len, mtl.ResourceOptions.shared);
    defer b_w.deinit();
    const b_out = try device.buffer(out_len, mtl.ResourceOptions.shared);
    defer b_out.deinit();
    @memcpy(b_r.contents()[0..r_bytes.len], r_bytes);
    @memcpy(b_x.contents()[0..x_bytes.len], x_bytes);
    @memcpy(b_w.contents()[0..w_bytes.len], w_bytes);
    @memset(b_out.contents()[0..out_len], 0xaa);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(b_r, 0, 0);
    e.setBuffer(b_x, 0, 1);
    e.setBuffer(b_w, 0, 2);
    e.setValue(args, 3);
    e.setBuffer(b_out, 0, 4);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return .{ .r = try dupBytes(a, b_r, r_bytes.len), .out = try dupBytes(a, b_out, out_len) };
}

fn runRcAddNorm(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, r_b: []const u8, y_b: []const u8, wp_b: []const u8, wn_b: []const u8, v0_b: []const u8, args: RcArgs) !struct { r: []u8, x: []u8, vx: []u8 } {
    const nbytes = r_b.len;
    const b_r = try device.buffer(nbytes, mtl.ResourceOptions.shared);
    defer b_r.deinit();
    const b_y = try device.buffer(nbytes, mtl.ResourceOptions.shared);
    defer b_y.deinit();
    const b_wp = try device.buffer(wp_b.len, mtl.ResourceOptions.shared);
    defer b_wp.deinit();
    const b_wn = try device.buffer(wn_b.len, mtl.ResourceOptions.shared);
    defer b_wn.deinit();
    const b_v0 = try device.buffer(nbytes, mtl.ResourceOptions.shared);
    defer b_v0.deinit();
    const b_x = try device.buffer(nbytes, mtl.ResourceOptions.shared);
    defer b_x.deinit();
    const b_vx = try device.buffer(nbytes, mtl.ResourceOptions.shared);
    defer b_vx.deinit();
    @memcpy(b_r.contents()[0..nbytes], r_b);
    @memcpy(b_y.contents()[0..nbytes], y_b);
    @memcpy(b_wp.contents()[0..wp_b.len], wp_b);
    @memcpy(b_wn.contents()[0..wn_b.len], wn_b);
    @memcpy(b_v0.contents()[0..nbytes], v0_b);
    @memset(b_x.contents()[0..nbytes], 0xaa);
    @memset(b_vx.contents()[0..nbytes], 0x55);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(b_r, 0, 0);
    e.setBuffer(b_y, 0, 1);
    e.setBuffer(b_wp, 0, 2);
    e.setBuffer(b_wn, 0, 3);
    e.setBuffer(b_v0, 0, 4);
    e.setValue(args, 5);
    e.setBuffer(b_x, 0, 6);
    e.setBuffer(b_vx, 0, 7);
    e.dispatchGroups(.{ .width = args.rows }, .{ .width = 256 });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return .{ .r = try dupBytes(a, b_r, nbytes), .x = try dupBytes(a, b_x, nbytes), .vx = try dupBytes(a, b_vx, nbytes) };
}

test "rms norm exact: minimax, spark25, ricursive, and inkling2 df_norm match byte-for-byte with failing controls" {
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
    const opts = mtl.CompileOptions.mlxPrecise();

    const mm_ref = try mtl.Library.fromSource(device, mm_baseline, opts);
    defer mm_ref.deinit();
    const mm_new = try mtl.Library.fromSource(device, sources.minimax_m3_glue, opts);
    defer mm_new.deinit();
    const mm_dsp = try mtl.Library.fromSource(device, sources.minimax_m3_dspark, opts);
    defer mm_dsp.deinit();
    const sp_ref = try mtl.Library.fromSource(device, sp_baseline, opts);
    defer sp_ref.deinit();
    const sp_new = try mtl.Library.fromSource(device, sources.spark25_glue, opts);
    defer sp_new.deinit();
    const rc_ref = try mtl.Library.fromSource(device, rc_baseline, opts);
    defer rc_ref.deinit();
    const rc_src = try std.mem.concat(a, u8, &.{ "#define RC_DH 128\n", sources.ricursive_glue });
    defer a.free(rc_src);
    const rc_new = try mtl.Library.fromSource(device, rc_src, opts);
    defer rc_new.deinit();
    const df_ref = try mtl.Library.fromSource(device, df_baseline, opts);
    defer df_ref.deinit();
    const df_new = try mtl.Library.fromSource(device, ink_exl3.inkling2_dflash2, opts);
    defer df_new.deinit();

    const p_mm_nr = try mtl.Pipeline.init(device, mm_ref, "mm_norm_ref", false);
    defer p_mm_nr.deinit();
    const p_mm_nn = try mtl.Pipeline.init(device, mm_new, "mm_norm", false);
    defer p_mm_nn.deinit();
    const p_mm_ar = try mtl.Pipeline.init(device, mm_ref, "mm_add_norm_ref", false);
    defer p_mm_ar.deinit();
    const p_mm_an = try mtl.Pipeline.init(device, mm_new, "mm_add_norm", false);
    defer p_mm_an.deinit();
    const p_mm_16r = try mtl.Pipeline.init(device, mm_ref, "mm_norm16_ref", false);
    defer p_mm_16r.deinit();
    const p_mm_16n = try mtl.Pipeline.init(device, mm_dsp, "mm_norm16", false);
    defer p_mm_16n.deinit();
    const p_sp_nr = try mtl.Pipeline.init(device, sp_ref, "sp_norm_ref", false);
    defer p_sp_nr.deinit();
    const p_sp_nn = try mtl.Pipeline.init(device, sp_new, "sp_norm", false);
    defer p_sp_nn.deinit();
    const p_sp_ar = try mtl.Pipeline.init(device, sp_ref, "sp_add_norm_ref", false);
    defer p_sp_ar.deinit();
    const p_sp_an = try mtl.Pipeline.init(device, sp_new, "sp_add_norm", false);
    defer p_sp_an.deinit();
    const p_rc_r = try mtl.Pipeline.init(device, rc_ref, "rc_add_norm_ref", false);
    defer p_rc_r.deinit();
    const p_rc_n = try mtl.Pipeline.init(device, rc_new, "rc_add_norm", false);
    defer p_rc_n.deinit();
    const p_df_r = try mtl.Pipeline.init(device, df_ref, "df_norm_ref", false);
    defer p_df_r.deinit();
    const p_df_n = try mtl.Pipeline.init(device, df_new, "df_norm", false);
    defer p_df_n.deinit();
    const p_df_16r = try mtl.Pipeline.init(device, df_ref, "df_norm16_ref", false);
    defer p_df_16r.deinit();
    const p_df_16n = try mtl.Pipeline.init(device, df_new, "df_norm16", false);
    defer p_df_16n.deinit();

    for ([_]usize{ 1, 3 }) |rows| {
        for ([_]usize{ 256, 1024 }) |width| {
            const rf = try a.alloc(f32, rows * width);
            defer a.free(rf);
            const rb = try a.alloc(u16, rows * width);
            defer a.free(rb);
            const xb = try a.alloc(u16, rows * width);
            defer a.free(xb);
            const v0 = try a.alloc(u16, rows * width);
            defer a.free(v0);
            const w = try a.alloc(u16, width);
            defer a.free(w);
            const wp = try a.alloc(u16, width);
            defer a.free(wp);
            fillF32(rf, 0x225101 + rows * 31 + width, 7.5);
            fillBf16(rb, 0x225102 + rows * 31 + width, 7.5);
            fillBf16(xb, 0x225103 + rows * 31 + width, 5.5);
            fillBf16(v0, 0x225104 + rows * 31 + width, 4.5);
            fillBf16(w, 0x225105 + rows * 31 + width, 3.5);
            fillBf16(wp, 0x225106 + rows * 31 + width, 3.5);
            const rfb = std.mem.sliceAsBytes(rf);
            const rbb = std.mem.sliceAsBytes(rb);
            const xbb = std.mem.sliceAsBytes(xb);
            const v0b = std.mem.sliceAsBytes(v0);
            const wb = std.mem.sliceAsBytes(w);
            const wpb = std.mem.sliceAsBytes(wp);
            const out_bytes = rows * width * 2;
            const mma = MmArgs{ .rows = @intCast(rows), .width = @intCast(width) };
            const mm16a = MmNorm16Args{ .rows = @intCast(rows), .width = @intCast(width) };
            const spa = SpArgs{ .rows = @intCast(rows), .width = @intCast(width) };

            const w1 = try runNorm4(a, device, queue, p_mm_nr, rfb, wb, mma, out_bytes, rows);
            defer a.free(w1);
            const g1 = try runNorm4(a, device, queue, p_mm_nn, rfb, wb, mma, out_bytes, rows);
            defer a.free(g1);
            try std.testing.expectEqualSlices(u8, w1, g1);

            const w2 = try runAddNorm(a, device, queue, p_mm_ar, rfb, xbb, wb, mma, out_bytes, rows);
            defer a.free(w2.r);
            defer a.free(w2.out);
            const g2 = try runAddNorm(a, device, queue, p_mm_an, rfb, xbb, wb, mma, out_bytes, rows);
            defer a.free(g2.r);
            defer a.free(g2.out);
            try std.testing.expectEqualSlices(u8, w2.r, g2.r);
            try std.testing.expectEqualSlices(u8, w2.out, g2.out);

            const w3 = try runNorm4(a, device, queue, p_mm_16r, xbb, wb, mm16a, out_bytes, rows);
            defer a.free(w3);
            const g3 = try runNorm4(a, device, queue, p_mm_16n, xbb, wb, mm16a, out_bytes, rows);
            defer a.free(g3);
            try std.testing.expectEqualSlices(u8, w3, g3);

            const w4 = try runNorm4(a, device, queue, p_sp_nr, rfb, wb, spa, out_bytes, rows);
            defer a.free(w4);
            const g4 = try runNorm4(a, device, queue, p_sp_nn, rfb, wb, spa, out_bytes, rows);
            defer a.free(g4);
            try std.testing.expectEqualSlices(u8, w4, g4);

            const w5 = try runAddNorm(a, device, queue, p_sp_ar, rfb, xbb, wb, spa, out_bytes, rows);
            defer a.free(w5.r);
            defer a.free(w5.out);
            const g5 = try runAddNorm(a, device, queue, p_sp_an, rfb, xbb, wb, spa, out_bytes, rows);
            defer a.free(g5.r);
            defer a.free(g5.out);
            try std.testing.expectEqualSlices(u8, w5.r, g5.r);
            try std.testing.expectEqualSlices(u8, w5.out, g5.out);

            if (width <= 512) {
                const rca = RcArgs{ .rows = @intCast(rows), .width = @intCast(width) };
                const w6 = try runRcAddNorm(a, device, queue, p_rc_r, rbb, xbb, wpb, wb, v0b, rca);
                defer a.free(w6.r);
                defer a.free(w6.x);
                defer a.free(w6.vx);
                const g6 = try runRcAddNorm(a, device, queue, p_rc_n, rbb, xbb, wpb, wb, v0b, rca);
                defer a.free(g6.r);
                defer a.free(g6.x);
                defer a.free(g6.vx);
                try std.testing.expectEqualSlices(u8, w6.r, g6.r);
                try std.testing.expectEqualSlices(u8, w6.x, g6.x);
                try std.testing.expectEqualSlices(u8, w6.vx, g6.vx);
            }

            for ([_]u32{ 0, 1 }) |add_flag| {
                const dfa = DfArgs{ .rows = @intCast(rows), .width = @intCast(width), .add = add_flag };
                const w7 = try runAddNorm(a, device, queue, p_df_r, rfb, xbb, wb, dfa, out_bytes, rows);
                defer a.free(w7.r);
                defer a.free(w7.out);
                const g7 = try runAddNorm(a, device, queue, p_df_n, rfb, xbb, wb, dfa, out_bytes, rows);
                defer a.free(g7.r);
                defer a.free(g7.out);
                try std.testing.expectEqualSlices(u8, w7.r, g7.r);
                try std.testing.expectEqualSlices(u8, w7.out, g7.out);
            }
            const dfa16 = DfArgs{ .rows = @intCast(rows), .width = @intCast(width) };
            const w8 = try runNorm4(a, device, queue, p_df_16r, xbb, wb, dfa16, out_bytes, rows);
            defer a.free(w8);
            const g8 = try runNorm4(a, device, queue, p_df_16n, xbb, wb, dfa16, out_bytes, rows);
            defer a.free(g8);
            try std.testing.expectEqualSlices(u8, w8, g8);
        }
    }

    // Planted controls verifying each explicit rounding mode catches silent drift.
    const cr = try a.alloc(f32, 2 * 512);
    defer a.free(cr);
    const cx = try a.alloc(u16, 2 * 512);
    defer a.free(cx);
    const cw = try a.alloc(u16, 512);
    defer a.free(cw);
    fillF32(cr, 0xc0ffee01, 9.0);
    fillBf16(cx, 0xc0ffee02, 5.0);
    fillBf16(cw, 0xc0ffee03, 7.0);
    const crb = std.mem.sliceAsBytes(cr);
    const cxb = std.mem.sliceAsBytes(cx);
    const cwb = std.mem.sliceAsBytes(cw);
    const c_mma = MmArgs{ .rows = 2, .width = 512 };
    const c_spa = SpArgs{ .rows = 2, .width = 512 };
    const c_dfa = DfArgs{ .rows = 2, .width = 512, .add = 0 };

    // Control A: TF_RMS_GEMMA_ONE_PLUS -> TF_RMS_FP32_MUL breaks mm_norm.
    const mm_bad_src = try std.mem.replaceOwned(u8, a, sources.minimax_m3_glue, "tf_rms_norm_row<TF_RMS_GEMMA_ONE_PLUS>(", "tf_rms_norm_row<TF_RMS_FP32_MUL>(");
    defer a.free(mm_bad_src);
    try std.testing.expect(!std.mem.eql(u8, mm_bad_src, sources.minimax_m3_glue));
    const mm_bad_lib = try mtl.Library.fromSource(device, mm_bad_src, opts);
    defer mm_bad_lib.deinit();
    const p_mm_bad = try mtl.Pipeline.init(device, mm_bad_lib, "mm_norm", false);
    defer p_mm_bad.deinit();
    const cw1 = try runNorm4(a, device, queue, p_mm_nr, crb, cwb, c_mma, 2 * 512 * 2, 2);
    defer a.free(cw1);
    const cb1 = try runNorm4(a, device, queue, p_mm_bad, crb, cwb, c_mma, 2 * 512 * 2, 2);
    defer a.free(cb1);
    try std.testing.expect(!std.mem.eql(u8, cw1, cb1));

    // Control B: TF_RMS_FP32_MUL -> TF_RMS_BF16_MID breaks sp_norm.
    const sp_bad_src = try std.mem.replaceOwned(u8, a, sources.spark25_glue, "tf_rms_norm_row_sum<TF_RMS_FP32_MUL>(", "tf_rms_norm_row_sum<TF_RMS_BF16_MID>(");
    defer a.free(sp_bad_src);
    try std.testing.expect(!std.mem.eql(u8, sp_bad_src, sources.spark25_glue));
    const sp_bad_lib = try mtl.Library.fromSource(device, sp_bad_src, opts);
    defer sp_bad_lib.deinit();
    const p_sp_bad = try mtl.Pipeline.init(device, sp_bad_lib, "sp_norm", false);
    defer p_sp_bad.deinit();
    const cw2 = try runNorm4(a, device, queue, p_sp_nr, crb, cwb, c_spa, 2 * 512 * 2, 2);
    defer a.free(cw2);
    const cb2 = try runNorm4(a, device, queue, p_sp_bad, crb, cwb, c_spa, 2 * 512 * 2, 2);
    defer a.free(cb2);
    try std.testing.expect(!std.mem.eql(u8, cw2, cb2));

    // Control C: dropping intermediate bf16 rounding in df_norm breaks parity.
    const df_bad_src = try std.mem.replaceOwned(u8, a, ink_exl3.inkling2_dflash2, "float(bfloat(x[i] * inv))", "(x[i] * inv)");
    defer a.free(df_bad_src);
    try std.testing.expect(!std.mem.eql(u8, df_bad_src, ink_exl3.inkling2_dflash2));
    const df_bad_lib = try mtl.Library.fromSource(device, df_bad_src, opts);
    defer df_bad_lib.deinit();
    const p_df_bad = try mtl.Pipeline.init(device, df_bad_lib, "df_norm", false);
    defer p_df_bad.deinit();
    const cw3 = try runAddNorm(a, device, queue, p_df_r, crb, cxb, cwb, c_dfa, 2 * 512 * 2, 2);
    defer a.free(cw3.r);
    defer a.free(cw3.out);
    const cb3 = try runAddNorm(a, device, queue, p_df_bad, crb, cxb, cwb, c_dfa, 2 * 512 * 2, 2);
    defer a.free(cb3.r);
    defer a.free(cb3.out);
    try std.testing.expect(!std.mem.eql(u8, cw3.out, cb3.out));
}
