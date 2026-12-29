//! Pipeline entry points and threadgroup caps for the Dory Metal 4.1 FP8 head.
pub const pipelines = .{
    .names = [4][:0]const u8{
        "tf_dory_fp8_head_nax41_r8",
        "tf_dory_fp8_head_nax41_r16",
        "tf_dory_fp8_head_nax41_r32",
        "tf_dory_fp8_head_nax41_r64",
    },
    .threads = [4]usize{ 32, 32, 32, 64 },
};
