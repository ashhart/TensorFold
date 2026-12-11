//! Looped Qwen3.8 adapter-glue launches; nvcc 13.0 resources are in measurements/main_130.zig, later releases pending.
const registry = @import("registry.zig");
const R = registry.CudaRecord;
pub const cuda = [_]R{
    .{ .launch = .{ .name = "qwen35_loop down", .symbol = "qwen35_loop_down", .image = "qwen35_loop", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "qwen35_loop entry", .symbol = "qwen35_loop_entry", .image = "qwen35_loop", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "qwen35_loop mix", .symbol = "qwen35_loop_mix", .image = "qwen35_loop", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "qwen35_loop lora down", .symbol = "qwen35_loop_lora_down", .image = "qwen35_loop", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "qwen35_loop sum", .symbol = "qwen35_loop_sum", .image = "qwen35_loop", .threads = 256 }, .usage = registry.none },
    .{ .launch = .{ .name = "qwen35_loop lora up", .symbol = "qwen35_loop_lora_up", .image = "qwen35_loop", .threads = 256 }, .usage = registry.none },
};
