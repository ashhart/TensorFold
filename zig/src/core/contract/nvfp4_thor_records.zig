//! Thor's NVFP4 prompt weight expansion; broader compiler-resource qualification is pending.
const reg = @import("registry.zig");

pub const records = [_]reg.CudaRecord{.{
    .launch = .{
        .name = "prompt16 Thor NVFP4 unpack",
        .symbol = "tf_prompt_thor_nvfp4_bf16",
        .image = "prompt16",
        .threads = 256,
        .min_sm = 110,
        .max_sm = 110,
    },
    .usage = reg.none,
}};
