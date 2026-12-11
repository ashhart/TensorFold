//! TF_QWEN4_GPU_BW_PROBE=1 (or a list of sizes in MB, default "256,1024").
const std = @import("std");
const sys = @import("sys");

pub const source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct P { uint k, cols, mode, tail; float gs; uint pad0, pad1, pad2; };
    \\inline float bf(ushort b) { return as_type<float>(uint(b) << 16); }
    \\inline uint rnd(float v) { const uint u = as_type<uint>(v); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }
    \\#if FP4
    \\constant float LUT[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    \\                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
    \\inline float fp8(uchar code) {
    \\  const uint c = uint(code), e = (c >> 3) & 15u, m = c & 7u;
    \\  if (e == 15u && m == 7u) return as_type<float>(0x7fc00000u);
    \\  const uint sign = (c & 128u) << 24;
    \\  if (e == 0u) return as_type<float>(as_type<uint>(float(m) * (1.0f / 512.0f)) | sign);
    \\  return as_type<float>(sign | ((e + 120u) << 23) | (m << 20));
    \\}
    \\#define NIB(k) ((wc[(k) >> 1] >> (((k) & 1u) * 4u)) & 15u)
    \\#define COL(c) const device uchar* wc = w + ulong(c) * ulong(K / 2); \
    \\  const device uchar* es = w + ulong(p.tail) + ulong(c) * ulong(K / 16);
    \\#define GRP(c, g)
    \\#define W(k) ((LUT[NIB(k)] * fp8(es[(k) >> 4])) * gs)
    \\#else
    \\#define COL(c) const device uchar* wc = w + ulong(c) * ulong(K);
    \\#define GRP(c, g) const ulong gi = ulong(c) * ulong(G) + ulong(g); const float scale = bf(sc[gi]), bias = bf(bi[gi]);
    \\#define W(k) fma(float(wc[k]), scale, bias)
    \\#endif
    \\#define TREE(a, v, q) \
    \\  for (uint i = 0; i < 16; ++i) a[i] = v[q + i] + v[q + (i ^ 16u)]; \
    \\  for (uint i = 0; i < 8; ++i) a[i] = a[i] + a[i ^ 8u]; \
    \\  for (uint i = 0; i < 4; ++i) a[i] = a[i] + a[i ^ 4u]; \
    \\  for (uint i = 0; i < 2; ++i) a[i] = a[i] + a[i ^ 2u];
    \\[[max_total_threads_per_threadgroup(32)]] kernel void tf_qwen4_bw(
    \\    device const uchar* w [[buffer(0)]], device const ushort* x [[buffer(1)]], device const ushort* sc [[buffer(2)]],
    \\    device const ushort* bi [[buffer(3)]], device uint* out [[buffer(4)]], constant P& p [[buffer(5)]],
    \\    uint lane [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    \\  const uint K = p.k, G = K / 64;
    \\  const float gs = p.gs;
    \\  threadgroup float v[1024];
    \\  threadgroup float r[32];
    \\  if (p.mode == 5) {
    \\    const uint col = group.x * 32 + lane;
    \\    if (col >= p.cols) return;
    \\    COL(col)
    \\    float total = 0.0f;
    \\    for (uint g = 0; g < G; ++g) {
    \\      GRP(col, g)
    \\      float m[32];
    \\#if FP4
    \\      for (uint h = 0; h < 2; ++h) {
    \\        const float s0 = fp8(es[g * 4 + h]), s1 = fp8(es[g * 4 + 2 + h]);
    \\        for (uint i = 0; i < 16; ++i) {
    \\          const uint l = h * 16 + i, k0 = g * 64 + l, k1 = k0 + 32;
    \\          m[l] = fma(bf(x[k1]), (LUT[NIB(k1)] * s1) * gs, fma(bf(x[k0]), (LUT[NIB(k0)] * s0) * gs, 0.0f));
    \\        }
    \\      }
    \\#else
    \\      for (uint l = 0; l < 32; ++l) {
    \\        const uint k0 = g * 64 + l, k1 = k0 + 32;
    \\        const float w0 = W(k0), w1 = W(k1);
    \\        m[l] = fma(bf(x[k1]), w1, fma(bf(x[k0]), w0, 0.0f));
    \\      }
    \\#endif
    \\      float a[16];
    \\      TREE(a, m, 0u)
    \\      total += a[0] + a[1];
    \\    }
    \\    out[col] = rnd(total);
    \\    return;
    \\  }
    \\  const uint col0 = group.x * 4;
    \\  if (col0 >= p.cols) return;
    \\  if (p.mode == 0) {
    \\    uint acc = 0;
    \\    for (uint g = 0; g < G; ++g) {
    \\      const uint k0 = g * 64 + lane;
    \\      for (uint j = 0; j < 4; ++j) {
    \\        const device uchar* wb = w + ulong(col0 + j) * ulong(K);
    \\        acc += uint(wb[k0]) + uint(wb[k0 + 32]);
    \\      }
    \\    }
    \\    for (ushort off = 16; off > 0; off >>= 1) acc += simd_shuffle_xor(acc, off);
    \\    if (lane == 0) out[col0] = acc;
    \\    return;
    \\  }
    \\  if (p.mode == 1) {
    \\    const device uint* ww = (const device uint*)(w + ulong(col0) * ulong(K));
    \\    uint acc = 0;
    \\    for (uint i = lane; i < K; i += 32) acc += ww[i];
    \\    for (ushort off = 16; off > 0; off >>= 1) acc += simd_shuffle_xor(acc, off);
    \\    if (lane == 0) out[col0] = acc;
    \\    return;
    \\  }
    \\  float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\  if (p.mode == 4) {
    \\    float total = 0.0f;
    \\    for (uint g0 = 0; g0 < G; g0 += 8) {
    \\      for (uint gg = 0; gg < 8; ++gg) {
    \\        const uint g = g0 + gg;
    \\        const uint k0 = g * 64 + lane, k1 = k0 + 32;
    \\        const float a0 = bf(x[k0]), a1 = bf(x[k1]);
    \\        for (uint j = 0; j < 4; ++j) {
    \\          COL(col0 + j)
    \\          GRP(col0 + j, g)
    \\          const float w0 = W(k0), w1 = W(k1);
    \\          v[(gg * 4 + j) * 32 + lane] = fma(a1, w1, fma(a0, w0, 0.0f));
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const uint q = lane * 32;
    \\      float a[16];
    \\      TREE(a, v, q)
    \\      r[lane] = a[0] + a[1];
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (lane < 4u) for (uint gg = 0; gg < 8; ++gg) total += r[gg * 4 + lane];
    \\    }
    \\    if (lane < 4u) out[col0 + lane] = rnd(total);
    \\    return;
    \\  }
    \\  for (uint g = 0; g < G; ++g) {
    \\    const uint k0 = g * 64 + lane, k1 = k0 + 32;
    \\    const float a0 = bf(x[k0]), a1 = bf(x[k1]);
    \\    float part[4];
    \\    for (uint j = 0; j < 4; ++j) {
    \\      COL(col0 + j)
    \\      GRP(col0 + j, g)
    \\      const float w0 = W(k0), w1 = W(k1);
    \\      part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
    \\    }
    \\    if (p.mode == 2)
    \\      for (ushort off = 16; off > 0; off >>= 1)
    \\        for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
    \\    for (uint j = 0; j < 4; ++j) t[j] += part[j];
    \\  }
    \\  if (p.mode == 3)
    \\    for (ushort off = 16; off > 0; off >>= 1)
    \\      for (uint j = 0; j < 4; ++j) t[j] += simd_shuffle_xor(t[j], off);
    \\  if (lane == 0) for (uint j = 0; j < 4; ++j) out[col0 + j] = rnd(t[j]);
    \\}
;

/// A row of the table: its name, whether it is the 4-bit build of the kernel, and the kernel's mode.
const Row = struct { name: []const u8, fp4: bool = false, mode: u32 };
const rows = [_]Row{
    .{ .name = "bytes", .mode = 0 },                .{ .name = "words", .mode = 1 },
    .{ .name = "mlx8", .mode = 2 },                 .{ .name = "nosum", .mode = 3 },
    .{ .name = "tree", .mode = 4 },                 .{ .name = "serial", .mode = 5 },
    .{ .name = "fp4", .fp4 = true, .mode = 2 },     .{ .name = "fp4nosum", .fp4 = true, .mode = 3 },
    .{ .name = "fp4tree", .fp4 = true, .mode = 4 }, .{ .name = "fp4serial", .fp4 = true, .mode = 5 },
};
pub const Args = extern struct { k: u32, cols: u32, mode: u32, tail: u32, gs: f32 = 1.0 / 64.0, pad: [3]u32 = .{ 0, 0, 0 } };
const runs = 5;

pub fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

/// Codes: any bytes. Scales about 1/256, biases about -0.5, x in [-1, 1): BF16, so the sums stay finite.
pub fn fill(codes: []u8, scales: []u16, biases: []u16, x: []u16) void {
    var s: u64 = 0x9e3779b97f4a7c15;
    const words: [*]u64 = @ptrCast(@alignCast(codes.ptr));
    for (0..codes.len / 8) |i| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        words[i] = s;
    }
    for (scales, biases, 0..) |*sc, *bi, i| {
        sc.* = 0x3b80 + @as(u16, @intCast(i % 61));
        bi.* = 0xbf00 - @as(u16, @intCast(i % 53));
    }
    for (x, 0..) |*v, i| v.* = (if (i % 3 == 0) @as(u16, 0xbf00) else 0x3f00) - @as(u16, @intCast(i * 7 % 512));
}

/// Runs the probe when the switch asks for it.
pub fn run(comptime M: type, device: M.Device) void {
    const text: []const u8 = (sys.environment.list("TF_QWEN4_GPU_BW_PROBE") catch null) orelse return;
    if (std.mem.eql(u8, text, "0")) return;
    var sizes = std.mem.tokenizeScalar(u8, if (std.mem.eql(u8, text, "1")) "256,1024" else text, ',');
    const P = Probe(M);
    var p = P.init(device) catch |err| return std.debug.print("QWEN4_GPU_BW_PROBE off: {s}\n", .{@errorName(err)});
    defer p.deinit();
    std.debug.print("QWEN4_GPU_BW_PROBE on: {d} rounds of every row after one unmeasured; gpu_ms, gb_s and gw_s by the median, gpu_ms_range the least and most\n", .{runs});
    p.size(4, true) catch |err| std.debug.print("QWEN4_GPU_BW_PROBE one: {s}\n", .{@errorName(err)});
    while (sizes.next()) |s| {
        const mb = std.fmt.parseInt(usize, s, 10) catch continue;
        if (mb == 0 or mb > 4096) continue;
        p.size(mb, false) catch |err| std.debug.print("QWEN4_GPU_BW_PROBE mb={d}: {s}\n", .{ mb, @errorName(err) });
    }
}

fn Probe(comptime M: type) type {
    return struct {
        const Self = @This();
        device: M.Device,
        queue: M.Queue,
        pipes: [2]M.Pipeline,

        fn init(device: M.Device) !Self {
            var pipes: [2]M.Pipeline = undefined;
            for ([_][]const u8{ "#define FP4 0\n" ++ source, "#define FP4 1\n" ++ source }, 0..) |text, i| {
                errdefer if (i == 1) pipes[0].deinit();
                const lib = try M.Library.fromSource(device, text, M.CompileOptions.mlx());
                defer lib.deinit();
                pipes[i] = try M.Pipeline.init(device, lib, "tf_qwen4_bw", false);
                errdefer pipes[i].deinit();
                if (pipes[i].simdWidth() != 32) return error.Qwen4ProbeSimdWidth;
            }
            errdefer for (pipes) |pl| pl.deinit();
            return .{ .device = device, .queue = try device.queue(), .pipes = pipes };
        }

        fn deinit(p: *Self) void {
            p.queue.deinit();
            for (p.pipes) |pl| pl.deinit();
        }

        /// One buffer of `mb` MB at every K and mode; `one`: a single simdgroup over all of it.
        fn size(p: *Self, mb: usize, one: bool) !void {
            const bytes = mb << 20;
            const w = try p.device.buffer(bytes, M.ResourceOptions.shared);
            defer w.deinit();
            const sc = try p.device.buffer(bytes / 32, M.ResourceOptions.shared);
            defer sc.deinit();
            const bi = try p.device.buffer(bytes / 32, M.ResourceOptions.shared);
            defer bi.deinit();
            const widest: usize = if (one) bytes / 4 else 8192;
            const x = try p.device.buffer(widest * 2, M.ResourceOptions.shared);
            defer x.deinit();
            const out = try p.device.buffer(bytes / 64, M.ResourceOptions.shared);
            defer out.deinit();
            const keep = try std.heap.page_allocator.alloc(u32, bytes / 256);
            defer std.heap.page_allocator.free(keep);
            const scp: [*]u16 = @ptrCast(@alignCast(sc.contents()));
            const bip: [*]u16 = @ptrCast(@alignCast(bi.contents()));
            const xp: [*]u16 = @ptrCast(@alignCast(x.contents()));
            fill(w.contents()[0..bytes], scp[0 .. bytes / 64], bip[0 .. bytes / 64], xp[0..widest]);
            // The 4-bit rows take the buffer's first eight ninths as codes and FP8 scales from 0.5 to 3.75 after them.
            const tail = (bytes / 9 * 8) & ~@as(usize, 4095);
            const wb: [*]u8 = @ptrCast(w.contents());
            if (!one) for (wb[tail..bytes], 0..) |*v, i| {
                v.* = 0x30 + @as(u8, @intCast(i % 24));
            };
            // Every row once a round: a GPU that drifts over the probe shows in each row's range, not between rows.
            const Entry = struct { row: Row, base: bool, k: usize, cols: usize, gpu: [runs]f64 = undefined, wall: [runs]f64 = undefined, same: i32 = -1 };
            var list: [48]Entry = undefined;
            var n: usize = 0;
            for (rows[2..], 2..) |base, at| {
                if (base.mode != 2 or (one and base.fp4)) continue;
                const ks: []const usize = if (one) &.{bytes / 4} else if (base.fp4) &.{ 2048, 512 } else &.{ 2048, 4096, 8192, 256 };
                for (ks) |k| {
                    const first = if (base.fp4) at else 0;
                    for (rows[first..], first..) |row, ri| {
                        if (row.fp4 != base.fp4 or (row.mode == 4 and k % 512 != 0) or (one and row.mode > 2)) continue;
                        list[n] = .{ .row = row, .base = ri == at, .k = k, .cols = if (base.fp4) tail / (k / 2) else bytes / k, .same = if (row.mode >= 4) 1 else -1 };
                        n += 1;
                    }
                }
            }
            const got: [*]const u32 = @ptrCast(@alignCast(out.contents()));
            for (0..runs + 1) |round| for (list[0..n]) |*e| {
                const t = p.once(p.pipes[@intFromBool(e.row.fp4)], w, x, sc, bi, out, .{ .k = @intCast(e.k), .cols = @intCast(e.cols), .mode = e.row.mode, .tail = @intCast(tail) }, if (e.row.mode == 5) 32 else 4);
                if (round > 0) {
                    e.gpu[round - 1] = t[0];
                    e.wall[round - 1] = t[1];
                }
                // A tree or serial row follows the reference row of its K in the same round.
                if (e.base) @memcpy(keep[0..e.cols], got[0..e.cols]) else if (e.same == 1) e.same = @intFromBool(std.mem.eql(u32, keep[0..e.cols], got[0..e.cols]));
            };
            for (list[0..n]) |*e| {
                std.mem.sort(f64, &e.gpu, {}, std.sort.asc(f64));
                std.mem.sort(f64, &e.wall, {}, std.sort.asc(f64));
                const med = e.gpu[runs / 2];
                const weights: f64 = @floatFromInt(e.cols * e.k);
                const rate = if (med > 0) 1e-9 / med else 0;
                std.debug.print("QWEN4_GPU_BW_PROBE {s} mb={d} k={d} cols={d} threads={d} mode={s} gpu_ms={d:.3} gpu_ms_range={d:.3}-{d:.3} wall_ms={d:.3} gb_s={d:.1} gw_s={d:.1}", .{ if (one) "one" else "all", mb, e.k, e.cols, if (e.row.mode == 5) e.cols else e.cols * 8, e.row.name, med * 1e3, e.gpu[0] * 1e3, e.gpu[runs - 1] * 1e3, e.wall[runs / 2] * 1e3, weights * rate / @as(f64, if (e.row.fp4) 2 else 1), weights * rate });
                if (e.same >= 0) std.debug.print(" same={d}", .{e.same});
                std.debug.print("\n", .{});
            }
        }

        /// One dispatch in a command buffer of its own: its GPU seconds and the wall seconds from commit to completion.
        fn once(p: *Self, pipe: M.Pipeline, w: M.Buffer, x: M.Buffer, sc: M.Buffer, bi: M.Buffer, out: M.Buffer, args: Args, per: u32) [2]f64 {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const cb = p.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(pipe);
            for ([_]M.Buffer{ w, x, sc, bi, out }, 0..) |b, i| e.setBuffer(b, 0, i);
            e.setBytes(std.mem.asBytes(&args), 5);
            e.dispatchGroups(M.Size.of((args.cols + per - 1) / per, 1, 1), M.Size.of(32, 1, 1));
            e.end();
            const t0 = nowNs();
            M.objc.msg(void, cb.id, "commit", .{});
            M.objc.msg(void, cb.id, "waitUntilCompleted", .{});
            const t1 = nowNs();
            return .{ M.objc.msg(f64, cb.id, "GPUEndTime", .{}) - M.objc.msg(f64, cb.id, "GPUStartTime", .{}), @as(f64, @floatFromInt(t1 - t0)) * 1e-9 };
        }
    };
}
