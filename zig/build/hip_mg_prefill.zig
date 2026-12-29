//! Muse Glimmer's lossless NVFP4 prompt GEMM group appended after zig/build/hip.zig's groups.
const Source = @import("hip_groups.zig").Source;

pub const groups = [_]Source{
    .{ .path = "muse_glimmer/nvfp4_prefill.hip" },
};
