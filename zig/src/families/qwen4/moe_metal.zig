//! Qwen4 MoE Metal kernel wrapper: router, top-k softmax, shared gate, BF16 stacked experts, and combine.
const std = @import("std");

pub const Args = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    has_shared: u32,
};

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe.metal");

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: M.Buffer, offset: usize = 0, len: usize };
        router: M.Pipeline,
        topk: M.Pipeline,
        shared_gate: M.Pipeline,
        bf16_gu: M.Pipeline,
        bf16_down: M.Pipeline,
        combine: M.Pipeline,

        pub fn load(device: M.Device) !Self {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const router = try M.Pipeline.init(device, lib, "qwen4_moe_router_logits", false);
            errdefer router.deinit();
            const topk = try M.Pipeline.init(device, lib, "qwen4_moe_topk_softmax", false);
            errdefer topk.deinit();
            const shared_gate = try M.Pipeline.init(device, lib, "qwen4_moe_shared_gate", false);
            errdefer shared_gate.deinit();
            const bf16_gu = try M.Pipeline.init(device, lib, "qwen4_moe_bf16_gate_up_swiglu", false);
            errdefer bf16_gu.deinit();
            const bf16_down = try M.Pipeline.init(device, lib, "qwen4_moe_bf16_down", false);
            errdefer bf16_down.deinit();
            const combine = try M.Pipeline.init(device, lib, "qwen4_moe_combine", false);
            errdefer combine.deinit();
            for ([_]M.Pipeline{ router, topk, shared_gate, bf16_gu, bf16_down }) |p| {
                if (p.simdWidth() != 32 or p.maxThreads() < 128) return error.Qwen4MoeThreads;
            }
            if (combine.simdWidth() != 32 or combine.maxThreads() < 256) return error.Qwen4MoeThreads;
            return .{
                .router = router,
                .topk = topk,
                .shared_gate = shared_gate,
                .bf16_gu = bf16_gu,
                .bf16_down = bf16_down,
                .combine = combine,
            };
        }

        pub fn deinit(k: *Self) void {
            k.combine.deinit();
            k.bf16_down.deinit();
            k.bf16_gu.deinit();
            k.shared_gate.deinit();
            k.topk.deinit();
            k.router.deinit();
            k.* = undefined;
        }

        fn bind(e: M.ComputeEncoder, v: View, slot: usize) void {
            e.setBuffer(v.buffer, v.offset, slot);
        }

        pub fn routerLogits(k: *const Self, e: M.ComputeEncoder, a: Args, x: View, w: View, out: View) void {
            e.setPipeline(k.router);
            bind(e, x, 0);
            bind(e, w, 1);
            bind(e, out, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = (a.num_experts + 3) / 4, .height = a.rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn topkSoftmax(k: *const Self, e: M.ComputeEncoder, a: Args, logits: View, picks: View, weights: View) void {
            e.setPipeline(k.topk);
            bind(e, logits, 0);
            bind(e, picks, 1);
            bind(e, weights, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = a.rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeSharedGate(k: *const Self, e: M.ComputeEncoder, a: Args, x: View, w: View, scales: View) void {
            e.setPipeline(k.shared_gate);
            bind(e, x, 0);
            bind(e, w, 1);
            bind(e, scales, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = a.rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeBf16GateUpSwiglu(k: *const Self, e: M.ComputeEncoder, a: Args, x: View, w_gu: View, picks: View, act: View) void {
            e.setPipeline(k.bf16_gu);
            bind(e, x, 0);
            bind(e, w_gu, 1);
            bind(e, picks, 2);
            bind(e, act, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(.{ .width = (a.moe_inter + 3) / 4, .height = a.rows * a.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeBf16Down(k: *const Self, e: M.ComputeEncoder, a: Args, act: View, w_down: View, picks: View, out: View) void {
            e.setPipeline(k.bf16_down);
            bind(e, act, 0);
            bind(e, w_down, 1);
            bind(e, picks, 2);
            bind(e, out, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(.{ .width = (a.hidden + 3) / 4, .height = a.rows * a.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeCombine(k: *const Self, e: M.ComputeEncoder, a: Args, down_out: View, weights: View, shared_out: View, shared_scales: View, out: View) void {
            e.setPipeline(k.combine);
            bind(e, down_out, 0);
            bind(e, weights, 1);
            bind(e, shared_out, 2);
            bind(e, shared_scales, 3);
            bind(e, out, 4);
            e.setBytes(std.mem.asBytes(&a), 5);
            e.dispatchGroups(.{ .width = (a.hidden + 255) / 256, .height = a.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            e.barrier();
        }
    };
}
