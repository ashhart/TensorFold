//! DeepSeek V4.1's MoE route select launches (`tf_dsv41_route_select`), the backbone's and the drafter's.
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "dsv41 route backbone tf_dsv41_route_select", .threads = 32, .tg_memory = 0, .m1 = 832, .m2 = 832 },
    .{ .name = "dsv41 route drafter tf_dsv41_route_select", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "dsv41 route backbone gate plan tf_dsv41_route_gate_plan", .threads = 1024, .tg_memory = 15456, .reserved = 1024 },
    .{ .name = "dsv41 route drafter gate plan tf_dsv41_route_gate_plan", .threads = 1024, .tg_memory = 15456, .reserved = 1024 },
    .{ .name = "dsv41 route backbone gate plan 256 tf_dsv41_route_gate_plan_256", .threads = 256, .tg_memory = 6224, .reserved = 256 },
    .{ .name = "dsv41 route backbone gate plan turbo tf_dsv41_route_gate_plan_turbo", .threads = 256, .tg_memory = 6224, .reserved = 256 },
    .{ .name = "dsv41 route drafter gate plan turbo tf_dsv41_route_gate_plan_turbo", .threads = 256, .tg_memory = 2384, .reserved = 256 },
};
