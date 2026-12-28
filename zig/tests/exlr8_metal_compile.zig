//! Compile the actual Metal contract bindings; execute neither Metal nor its source compiler.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const suite = @import("contract/metal_exlr8_v4.zig");
const Args = struct { a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue };
export fn tf_exlr8_metal_contract_compile(raw: *anyopaque) void {
    const args: *Args = @ptrCast(@alignCast(raw));
    var kernels: std.ArrayList(contract.gates.Kernel) = .empty;
    defer kernels.deinit(args.a);
    const probes = suite.Suite.create(args.a, args.device, args.queue, &kernels, null) catch return;
    defer probes.destroy();
    var tally: contract.gates.Tally = .{};
    contract.gates.runAll(args.a, kernels.items, 1, &tally) catch return;
    probes.checkSplit(args.device, args.queue) catch return;
}

export fn tf_exlr8_metal_check_compile(raw: *anyopaque) void {
    const init: *std.process.Init = @ptrCast(@alignCast(raw));
    @import("exlr8_check.zig").main(init.*) catch return;
}
