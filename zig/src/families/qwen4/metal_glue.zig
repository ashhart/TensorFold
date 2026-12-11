//! The routed block's glue on Metal beside the expert kernels (metal_moe.zig): - qwen4_router_f32.
const std = @import("std");

pub const text =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\struct Qwen4CombineArgs { uint hidden, slots; };
    \\// O[r] = bf16(fma chain over s = 0..slots of Y[r, s] * W[r, s]); the last slot is the shared expert.
    \\[[kernel]] void qwen4_moe_combine(const device bfloat* Y [[buffer(0)]], const device float* W [[buffer(1)]],
    \\                                  device bfloat* O [[buffer(2)]], constant Qwen4CombineArgs& a [[buffer(3)]],
    \\                                  uint2 g [[thread_position_in_grid]]) {
    \\  if (g.x >= a.hidden) return;
    \\  const size_t r = g.y;
    \\  float acc = 0.0f;
    \\  for (uint s = 0; s < a.slots; s++)
    \\    acc = fma(float(Y[(r * a.slots + s) * a.hidden + g.x]), W[r * a.slots + s], acc);
    \\  O[r * a.hidden + g.x] = bfloat(acc);
    \\}
    \\struct Qwen4RouterArgs { uint k, experts, rows; };
    \\// L[r, e] = fp32 dot(X[r], W[e]) for e < experts and dot(X[r], G) for e == experts; one simdgroup per output.
    \\[[kernel]] void qwen4_router_f32(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    \\                                 const device bfloat* G [[buffer(2)]], device float* L [[buffer(3)]],
    \\                                 constant Qwen4RouterArgs& a [[buffer(4)]],
    \\                                 uint2 grp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint e = grp.x, r = grp.y;
    \\  if (e > a.experts || r >= a.rows) return;
    \\  const device bfloat* w = e < a.experts ? W + size_t(e) * a.k : G;
    \\  const device bfloat* x = X + size_t(r) * a.k;
    \\  float acc = 0.0f;
    \\  for (uint i = lane; i < a.k; i += 32) acc = fma(float(x[i]), float(w[i]), acc);
    \\  acc = simd_sum(acc);
    \\  if (lane == 0) L[size_t(r) * (a.experts + 1) + e] = acc;
    \\}
    \\// Metal 3 simdgroup_matrix BM=64, BN=64, BK=64 coalesced router GEMM (writes fp32 logits [rows, experts + 1]).
;

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        const Args = extern struct { hidden: u32, slots: u32 };
        const RouterArgs = extern struct { k: u32, experts: u32, rows: u32 };
        device: metal.Device,
        combine: metal.Pipeline,
        router: metal.Pipeline,
        pub fn load(device: metal.Device) !Self {
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const combine = try metal.Pipeline.init(device, lib, "qwen4_moe_combine", false);
            errdefer combine.deinit();
            const router = try metal.Pipeline.init(device, lib, "qwen4_router_f32", false);
            errdefer router.deinit();
            if (router.simdWidth() != 32) return error.Qwen4MoeThreads;
            return .{
                .device = device,
                .combine = combine,
                .router = router,
            };
        }
        pub fn deinit(k: *Self) void {
            k.router.deinit();
            k.combine.deinit();
            k.* = undefined;
        }
        fn fits(v: View, bytes: usize) !void {
            if (v.offset > v.buffer.length() or bytes > v.buffer.length() - v.offset or bytes > v.len) return error.Qwen4MoeBuffer;
        }
        /// ys [rows * slots, hidden] bf16, weights [rows * slots] f32, out [rows, hidden] bf16.
        pub fn encode(k: *const Self, e: metal.ComputeEncoder, rows: usize, hidden: usize, slots: usize, ys: View, weights: View, out: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4MoeContext;
            if (rows == 0 or hidden == 0 or slots == 0) return error.Qwen4MoeShape;
            try fits(ys, rows * slots * hidden * 2);
            try fits(weights, rows * slots * 4);
            try fits(out, rows * hidden * 2);
            e.setPipeline(k.combine);
            e.setBuffer(ys.buffer, ys.offset, 0);
            e.setBuffer(weights.buffer, weights.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            const a: Args = .{ .hidden = @intCast(hidden), .slots = @intCast(slots) };
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchThreads(metal.Size.of(hidden, rows, 1), metal.Size.of(256, 1, 1));
        }
        /// x [rows, k] bf16, router [experts, k] bf16, gate [1, k] bf16, logits [rows, experts + 1] f32.
        pub fn encodeRouter(k: *const Self, e: metal.ComputeEncoder, rows: usize, width: usize, experts: usize, x: View, router: View, gate: View, logits: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4MoeContext;
            if (rows == 0 or width == 0 or experts == 0) return error.Qwen4MoeShape;
            try fits(x, rows * width * 2);
            try fits(router, experts * width * 2);
            try fits(gate, width * 2);
            try fits(logits, rows * (experts + 1) * 4);
            const a: RouterArgs = .{ .k = @intCast(width), .experts = @intCast(experts), .rows = @intCast(rows) };
            e.setPipeline(k.router);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(router.buffer, router.offset, 1);
            e.setBuffer(gate.buffer, gate.offset, 2);
            e.setBuffer(logits.buffer, logits.offset, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(metal.Size.of(experts + 1, rows, 1), metal.Size.of(32, 1, 1));
        }
    };
}
