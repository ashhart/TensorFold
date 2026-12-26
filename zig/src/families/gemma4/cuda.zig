//! Gemma 4 on CUDA (#1048 step 8); cuda_ widths/plan/layer_input copy their twins, config.zig and image.zig shared.

const std = @import("std");

pub const config = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));
pub const widths = @import("cuda_widths.zig");
pub const plan = @import("cuda_plan.zig");
pub const layer_input = @import("cuda_layer_input.zig");
pub const ple = @import("cuda_ple.zig");
pub const moe = @import("cuda_moe.zig");
pub const weights = @import("cuda_weights.zig");
pub const kernels = @import("cuda_kernels.zig");
pub const forward = @import("cuda_forward.zig");
pub const snap = @import("cuda_snap.zig");
pub const disk = @import("cuda_disk.zig");
pub const backend = @import("cuda_backend.zig");
pub const shared = @import("cuda_shared.zig");
pub const assistant = @import("cuda_assistant.zig");
pub const vision = @import("cuda_vision.zig");
pub const dflash = @import("cuda_dflash.zig");
pub const tower = @import("cuda_tower.zig");
pub const image = @import("image.zig");
pub const native = @import("cuda_native.zig").Family("gemma4_unified");
pub const native31 = @import("cuda_native.zig").Family("gemma4");

test "each cuda_ twin is its file but for its first lines (doc, imports)" {
    // the copies' width tests log the refusals they plant, as Metal's do: warnings, meant
    std.testing.log_level = .err;
    const pairs = [_][2][]const u8{ .{ @embedFile("widths.zig"), @embedFile("cuda_widths.zig") }, .{ @embedFile("plan.zig"), @embedFile("cuda_plan.zig") }, .{ @embedFile("layer_input.zig"), @embedFile("cuda_layer_input.zig") } };
    for (pairs) |p| {
        var a = std.mem.splitScalar(u8, p[0], '\n');
        var b = std.mem.splitScalar(u8, p[1], '\n');
        var line: usize = 0;
        while (a.next()) |x| : (line += 1) {
            const y = b.next() orelse return error.CopyShorter;
            if (line >= 4 and !std.mem.eql(u8, x, y)) return error.CopyDiffers;
        }
        try std.testing.expect(b.next() == null);
    }
}

test {
    _ = config;
    _ = @import("config_test.zig").Tests(config);
    _ = @import("cuda_widths.zig");
    _ = @import("cuda_plan.zig");
    _ = @import("cuda_layer_input.zig");
    _ = @import("cuda_ple.zig");
    _ = @import("cuda_moe.zig");
    _ = @import("cuda_moe_test.zig");
    _ = @import("cuda_weights.zig");
    _ = @import("cuda_kernels.zig");
    _ = @import("cuda_forward.zig");
    _ = @import("cuda_snap.zig");
    _ = @import("cuda_disk.zig");
    _ = @import("cuda_backend.zig");
    _ = @import("cuda_argmax_graph.zig");
    _ = @import("cuda_cap_test.zig");
    _ = @import("cuda_solo.zig");
    _ = @import("cuda_vonly.zig");
    _ = @import("cuda_vonly_test.zig");
    _ = @import("cuda_shared.zig");
    _ = @import("cuda_assistant.zig");
    _ = @import("cuda_assistant_weights.zig");
    _ = @import("cuda_vision.zig");
    _ = @import("cuda_image_rows.zig");
    _ = @import("cuda_dflash.zig");
    _ = @import("cuda_dflash_test.zig");
    _ = @import("cuda_tower.zig");
    _ = @import("image.zig");
    _ = @import("cuda_native.zig");
}

pub const exlr8_cases = @import("exlr8_contract_cases.zig");
pub const exlr8 = @import("cuda_exlr8.zig");
