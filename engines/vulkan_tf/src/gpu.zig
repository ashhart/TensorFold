//! gpu public interface.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const vk = @import("vk.zig");
pub const Error = @import("gpu_error.zig").Error;
pub const Buffer = @import("gpu_error.zig").Buffer;
pub const BufferRef = @import("gpu_error.zig").BufferRef;
pub const SparseBuffer = @import("gpu_error.zig").SparseBuffer;
pub const Pipeline = @import("gpu_error.zig").Pipeline;
pub const PushSlots = @import("gpu_error.zig").PushSlots;
pub const Stats = @import("gpu_error.zig").Stats;
pub const DeviceCaps = @import("gpu_error.zig").DeviceCaps;
pub const amd_vendor_id = @import("gpu_error.zig").amd_vendor_id;
pub const cStrEql = @import("gpu_error.zig").cStrEql;
pub const hasExtension = @import("gpu_error.zig").hasExtension;
pub const chainPNext = @import("gpu_error.zig").chainPNext;
pub const deviceLocalHeapBytes = @import("gpu_error.zig").deviceLocalHeapBytes;
pub const Context = @import("gpu_error.zig").Context;
pub const CommandBuffer = @import("gpu_error.zig").CommandBuffer;
pub const Encoder = @import("gpu_error.zig").Encoder;
test {
    _ = @import("gpu_tests.zig");
}
