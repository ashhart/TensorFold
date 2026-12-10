const std = @import("std");
const check = @import("check.zig");

pub fn run(gpu: check.Gpu, cmd: []const u8) !void {
    if (std.mem.eql(u8, cmd, "flashnext-qsa-fp8-pool-lanes")) return @import("contract_qsa_fp8_pool_lanes.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-qsa-fp8-lifecycle")) return @import("contract_qsa_fp8_lifecycle.zig").run(gpu);
    return error.UnknownCommand;
}
