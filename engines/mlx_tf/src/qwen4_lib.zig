//! libmlxtf with Qwen4 on the native Metal engine: tensorfold_open serves Qwen4 folders there, the rest as before.
pub const qwen4_ultra = @import("qwen4_ultra");

comptime {
    _ = @import("c_api.zig");
}
