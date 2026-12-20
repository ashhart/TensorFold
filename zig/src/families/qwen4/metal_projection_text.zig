//! The scalar projection library's text: main's four sources, then the opt-in sources the TF_WO_* policy asks for.
const dir = "../../../kernels/metal/core/";

/// The default library, byte for byte main's.
pub const default = @embedFile(dir ++ "weight_only.metal") ++ @embedFile(dir ++ "weight_only_fast_math.metal") ++
    @embedFile(dir ++ "weight_only_fast.metal") ++ @embedFile(dir ++ "weight_only_argmax.metal");
/// TF_WO_BF16_FAST and TF_WO_MLX8_FAST.
pub const fast = @embedFile(dir ++ "weight_only_gemv.metal") ++ @embedFile(dir ++ "weight_only_sg.metal") ++
    @embedFile(dir ++ "weight_only_gemv4.metal") ++ @embedFile(dir ++ "weight_only_sg4.metal");
/// TF_WO_SPLIT.
pub const split = @embedFile(dir ++ "weight_only_split.metal");

/// Metal 4 appends MLX4 before the optional TF_WO_* sources.
pub const mlx4 = @embedFile(dir ++ "weight_only_mlx4.metal");

/// `policy` is read once before the library is compiled.
pub fn wrapperMetal(policy: anytype, metal4: bool) []const u8 {
    if (metal4) {
        if (policy.any()) return if (policy.split) default ++ mlx4 ++ fast ++ split else default ++ mlx4 ++ fast;
        return if (policy.split) default ++ mlx4 ++ split else default ++ mlx4;
    }
    return wrapper(policy);
}

pub fn wrapper(policy: anytype) []const u8 {
    if (policy.any()) return if (policy.split) default ++ fast ++ split else default ++ fast;
    return if (policy.split) default ++ split else default;
}
