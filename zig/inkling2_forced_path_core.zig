//! Host-only portable core plus the real EXL3 projection, each source owned by this module.
const portable = @import("src/core/root.zig");
pub const safetensors = portable.safetensors;
pub const checkpoint_file_cache = portable.checkpoint_file_cache;
pub const entropy_weight_load = portable.entropy_weight_load;
pub const checkpoint_host = portable.checkpoint_host;
pub const Checkpoint = portable.Checkpoint;
pub const exl3_load = portable.exl3_load;
pub const exl3_format = portable.exl3_format;
pub const bf16_round = portable.bf16_round;
pub const picture = portable.picture;
pub const exl3_projection = @import("src/core/exl3_projection.zig");

const host_traps = if (@import("builtin").os.tag.isDarwin()) struct {} else struct {
    pub export fn sel_registerName(_: [*:0]const u8) callconv(.c) ?*anyopaque {
        @panic("forced-path host fixture called the Apple selector runtime");
    }
    pub export fn objc_autoreleasePoolPush() callconv(.c) ?*anyopaque {
        @panic("forced-path host fixture opened an Apple pool");
    }
    pub export fn objc_autoreleasePoolPop(_: ?*anyopaque) callconv(.c) void {
        @panic("forced-path host fixture closed an Apple pool");
    }
};
comptime {
    _ = host_traps;
}
