//! Explicit GPU gate for TF_QWEN4_WIDE_PROMPT on a synthetic routed TFP6 pack; no released checkpoint is read.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};
fn read(_: *B, buffer: B.Buffer, out: []u8) !void {
    @memcpy(out, buffer.contents()[0..out.len]);
}
const core = @import("core");
const Projection = core.weight_only_metal_adapter(core.weight_only, M);
/// Swaps in the kernel contract's tile control; the engine still frees every pipeline.
fn dropGroup(g: *G) !void {
    const a = std.heap.page_allocator;
    const policy: Projection.Policy = .{ .split = true };
    const text = try Projection.source(a, F.wide_prompt_gate.projection_body, F.wide_prompt_gate.projectionText(policy), true);
    defer a.free(text);
    const k = &g.projection.?.scalar;
    const planted = try Projection.Kernels.loadWithOptions(k.device, text, true, .{ .fast = k.fast_enabled, .wo = policy });
    k.deinit();
    k.* = planted;
    std.mem.swap(M.Pipeline, &k.wo_pipes[@backingInt(Projection.Kind.tile)].?, &k.split_bad_groups.?.tile);
}
pub fn main(init: std.process.Init) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(init.gpa, queue);
    defer commands.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &commands };
    try F.wide_prompt_gate.Gate(G, read, dropGroup).run(init.gpa, init.io, &b, Loader{});
}
