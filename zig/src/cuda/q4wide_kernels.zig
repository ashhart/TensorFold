//! Qwen4 prompt images shared by the serving and contract modules.
fn Image(comptime name: []const u8) type {
    return struct {
        const bytes align(16) = @embedFile("fatbin_" ++ name).*;
    };
}

pub const q4wide_fp8: []const u8 = &Image("q4wide_fp8").bytes;
pub const q4wide_dense: []const u8 = &Image("q4wide_dense").bytes;
pub const qwen4_prompt_state: []const u8 = &Image("qwen4_prompt_state").bytes;
