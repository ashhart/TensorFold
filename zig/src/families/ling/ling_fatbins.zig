//! Embedded CUDA fatbin blobs for Ling's own kernels (ling_glue, ling_act), outside pinned cuda/kernels.zig.
const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

pub const ling_glue: []const u8 = if (available) &Blob("fatbin_ling_glue").bytes else &.{};
pub const ling_act: []const u8 = if (available) &Blob("fatbin_ling_act").bytes else &.{};
