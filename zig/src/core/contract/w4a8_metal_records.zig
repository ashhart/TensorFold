// Source reservations and conservative static TG bounds; no physical compiler receipt is implied.
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "w4a8 prefill tf_w4a8_quant_x_g64", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "w4a8 prefill tf_w4a8_nax_i4_128x32", .threads = 128, .tg_memory = 8240, .reserved = 128 },
    .{ .name = "w4a8 prefill tf_w4a8_nax_u4_tgxor_128x32", .threads = 128, .tg_memory = 10368, .reserved = 128 },
    .{ .name = "w4a8 prefill tf_w8a8_nax_i8_128x32", .threads = 128, .tg_memory = 8240, .reserved = 128 },
};
