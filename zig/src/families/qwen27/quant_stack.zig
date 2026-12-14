//! Mixed-stack prompt-row staging and placement at the fused output stride.
const mtl = @import("metal");
const quant = @import("quant_gpu.zig");
const Kernels = quant.Kernels;
const Ref = quant.Ref;
const profile = @import("core").gpu_profile;

pub const Stack = extern struct { rows: u32, width: u32, stride: u32, offset: u32 };

/// The stage buffer, grown to at least `bytes`.
pub fn staging(k: *Kernels, bytes: usize) !Ref {
    return .{ .buffer = try ensure(k, &k.stage, &k.stage_bytes, bytes), .offset = 0 };
}

/// Grow an owned prompt scratch buffer without losing its current residency declaration.
pub fn ensure(k: *Kernels, slot: *?mtl.Buffer, capacity: *usize, bytes: usize) !mtl.Buffer {
    if (bytes > capacity.*) {
        const b = try k.device.buffer(bytes, mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        if (slot.*) |old| {
            if (k.residency) |f| f.leave(f.ctx, old);
            old.deinit();
        }
        slot.* = b;
        capacity.* = bytes;
        if (k.residency) |f| f.join(f.ctx, b);
    }
    return slot.*.?;
}

/// Apply attachment, replacement and teardown to both lazily allocated prompt buffers.
pub fn follow(k: *const Kernels, hook: ?mtl.ResidencySet.Follow) void {
    for ([_]?mtl.Buffer{ k.stage, k.sums_stage }) |slot| if (slot) |b| {
        if (k.residency) |f| f.leave(f.ctx, b);
        if (hook) |f| f.join(f.ctx, b);
    };
}

/// Rows of `p.width` values at `x` into `y` at a stride of `p.stride` (bf16 bits kept), between barriers.
pub fn place(k: *Kernels, input_encoder: mtl.ComputeEncoder, x: Ref, y: Ref, p: Stack) !void {
    if (k.stack_pipeline == null) {
        const library = try mtl.Library.fromSource(k.device, stack_source, mtl.CompileOptions.mlx());
        defer library.deinit();
        k.stack_pipeline = try mtl.Pipeline.init(k.device, library, "q27_stack", false);
    }
    var span = profile.begin(k.profiler, input_encoder, .copy);
    errdefer span.cancel();
    const e = span.encoder;
    e.barrier(); // the lane product's rows are written
    e.setPipeline(k.stack_pipeline.?);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setValue(p, 1);
    e.setBuffer(y.buffer, y.offset, 2);
    e.dispatchThreads(mtl.Size.of(p.width, p.rows, 1), mtl.Size.of(256, 1, 1));
    e.barrier(); // the stage is free for the next member
    try span.end();
}

pub const stack_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct Stack { uint rows, width, stride, offset; };
    \\[[max_total_threads_per_threadgroup(256)]]
    \\kernel void q27_stack(device const ushort* X [[buffer(0)]], constant Stack& p [[buffer(1)]],
    \\                      device ushort* Y [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    \\  if (t.x < p.width && t.y < p.rows) Y[t.y * p.stride + p.offset + t.x] = X[t.y * p.width + t.x];
    \\}
;
