//! Shared entry lifecycle for the CUDA kernel registrations and final gate report.
const check = @import("check.zig");

pub fn run(gpu: check.Gpu, args: []const [:0]const u8, comptime register: anytype) !void {
    const opt = try @import("contract_shard.zig").parse(gpu.gpa, args);
    defer opt.deinit(gpu.gpa);
    if (try gpu.ctx.capability() == 70) return @import("contract_volta.zig").run(gpu, opt);
    var t0: i96 = undefined;
    var listed: usize = undefined;
    const tally = try register(gpu, opt, &t0, &listed);
    try @import("contract_finish.zig").run(gpu, opt, tally, listed, t0);
}
