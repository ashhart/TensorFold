//! SiOQ v0.9.8 Metal kernel launch declarations for gate 5.
const M = @import("limits.zig").MetalLaunch;

pub const metal = [_]M{
    .{ .name = "Metal SiOQ k_sioq_hi6_lut64_decode", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "Metal SiOQ k_sioq_hi6_lut64_prefill", .threads = 128, .reserved = 128, .tg_memory = 16896 },
    .{ .name = "Metal SiOQ k_sioq_rmsnorm_fwht128_quant_i8_blk128", .threads = 128, .reserved = 128, .tg_memory = 16 },
};
