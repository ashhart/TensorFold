//! The SM120 82-SM 16x128 small-row FP8 prompt tile and its planted control, registered where the device runs it.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const wide_k = @import("contract_projection_f32.zig");

/// The tile's products, heap-held so registered kernels keep stable pointers; none off SM120 with 82 SMs.
pub const Smallm = struct {
    a: std.mem.Allocator,
    products: []wide_k.Product = &.{},
    pub fn init(a: std.mem.Allocator, kernels: anytype, cap: anytype, sms: usize, gpu: check.Gpu, s: anytype, lane: anytype, prompt: anytype, controls: cuda.Module) !Smallm {
        if (!(cap == 120 and sms == 82 and prompt.smallm_enabled)) return .{ .a = a };
        const products = try a.alloc(wide_k.Product, 2);
        errdefer a.free(products);
        products[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .lane = lane, .mode = .fp8, .clusters = true, .out_kind = .bf16, .prompt = prompt, .smallm = true };
        products[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .lane = lane, .mode = .fp8, .clusters = true, .out_kind = .bf16, .prompt = prompt, .smallm = true, .control_fn = try controls.function("tf_ctl_prompt16_smallm") };
        var out: Smallm = .{ .a = a, .products = products };
        errdefer out.deinit();
        for (products) |*m| try kernels.append(a, m.kernel());
        return out;
    }
    pub fn deinit(x: *Smallm) void {
        for (x.products) |*m| m.deinit();
        if (x.products.len > 0) x.a.free(x.products);
        x.products = &.{};
    }
};
