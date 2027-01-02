//! Inkling 2 Mini loop launches (zig/tests/contract/metal_inkling2_loop.zig).
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal inkling2 loop messages tf_inkling2_loop_messages", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "metal inkling2 loop gates tf_inkling2_loop_gates", .threads = 256, .tg_memory = 9552, .reserved = 256 },
    .{ .name = "metal inkling2 loop norm tf_inkling2_loop_norm", .threads = 256, .tg_memory = 80, .reserved = 256 },
    .{ .name = "metal inkling2 loop down tf_inkling2_loop_down", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 loop apply tf_inkling2_loop_apply", .threads = 256, .tg_memory = 256, .reserved = 256 },
    .{ .name = "metal inkling2 loop roles_norm tf_inkling2_loop_roles_norm", .threads = 256, .tg_memory = 80, .reserved = 256 },
    .{ .name = "metal inkling2 loop roles_zeta tf_inkling2_loop_roles_zeta", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal inkling2 loop roles_blend tf_inkling2_loop_roles_blend", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 loop gates verify tf_inkling2_loop_gates_verify", .threads = 256, .tg_memory = 9552, .reserved = 256 },
    .{ .name = "metal inkling2 loop gates roles tf_inkling2_loop_gates_roles", .threads = 256, .tg_memory = 9552, .reserved = 256 },
    .{ .name = "metal inkling2 loop gates chains2 tf_inkling2_loop_gates_chains2", .threads = 256, .tg_memory = 9552, .reserved = 256 },
};
