//! Compile complete production loading, prompt execution and numeric adapters without a GPU or shader compiler.
const std = @import("std");
const tf = @import("tensorfold");
const g = @import("contract").gates;
export fn compileGlmDsaContracts() void {
    var kernels: std.ArrayList(g.Kernel) = .empty;
    var dense: @import("tests/contract/metal_glm_dsa_dense.zig").Suite = .{};
    dense.collect(std.heap.page_allocator, undefined, undefined, null, &kernels) catch {};
    dense.deinit(std.heap.page_allocator);
    var moe: @import("tests/contract/metal_glm_dsa_moe.zig").Suite = .{};
    moe.collect(std.heap.page_allocator, undefined, undefined, null, &kernels) catch {};
    moe.deinit(std.heap.page_allocator);
    var draft: @import("tests/contract/metal_glm_dsa_draft.zig").Suite = .{};
    draft.collect(std.heap.page_allocator, undefined, undefined, null, &kernels) catch {};
    draft.deinit(std.heap.page_allocator);
    var mla: @import("tests/contract/metal_glm_dsa_mla.zig").Suite = .{};
    mla.collect(std.heap.page_allocator, undefined, undefined, null, &kernels) catch {};
    mla.deinit(std.heap.page_allocator);
    var route: @import("tests/contract/metal_glm_bits.zig").Suite = .{ .a = std.heap.page_allocator, .device = undefined, .queue = undefined, .kernels = &kernels };
    @import("tests/contract/metal_glm_dsa_route.zig").collect(&route, null) catch {};
    route.deinit();
    const e = tf.glm_dsa.engine.Engine.load(std.heap.page_allocator, undefined, "", null, null, false, 128, 1, 0) catch return;
    e.attachDrafter("", false) catch {}; // the drafter's loading and its failure cleanup compile here too
    _ = e.chunk(0, 0, 128, false) catch {};
    e.window(&.{}, &.{}) catch {};
    e.deinit();
}
