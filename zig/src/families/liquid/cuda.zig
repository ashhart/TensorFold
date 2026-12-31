//! What the Liquid families (LFM2.5-24B-A2B, LFM3) share on CUDA: the lane backend, the kept states, the native glue.
pub const lanes = @import("cuda_lanes.zig");
pub const snap = @import("cuda_snap.zig");
pub const native = @import("cuda_native.zig");
pub const kernels = @import("cuda_kernels.zig");

const Stream = @import("lanes").Stream;

pub fn cancelledPrefix(s: *Stream, at: usize) !void {
    if (!s.isCancelled()) return;
    s.keepInterruptedPrefill(@intCast(at));
    return error.Cancelled;
}

test {
    _ = lanes;
    _ = snap;
    _ = native;
    _ = kernels;
}
