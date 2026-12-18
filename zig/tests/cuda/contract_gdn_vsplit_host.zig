//! Exercise the production CUDA launch boundary and precision witness without loading a device.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const adapter = @import("contract_gdn_vsplit.zig");
const check_ = @import("check.zig");
const api = flash.gdn_vsplit_contract;

export fn tf_compile_gdn_vsplit_contract(gpu: *const check_.Gpu, stream: *const cuda.Stream, controls: *const cuda.Module) c_int {
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const suite = adapter.Set.init(gpu.*, stream.*, gpu.gpa, &list, controls.*) catch return 1;
    suite.deinit();
    return 0;
}

export fn tf_compile_gdn_vsplit_registration(gpu: *const check_.Gpu, stream: *const cuda.Stream, controls: *const cuda.Module) c_int {
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const suite = @import("contract_flashnext_more.zig").Set.init(gpu.*, stream.*, gpu.gpa, &list, controls.*) catch return 1;
    suite.deinit();
    return 0;
}

const Mock = struct {
    var grid: [3]u32 = undefined;
    var block: [3]u32 = undefined;
    var shared: u32 = 0;
    var values: [12]u64 = undefined;
    var calls: usize = 0;
    fn launch(_: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, smem: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        grid = .{ gx, gy, gz };
        block = .{ bx, by, bz };
        shared = smem;
        for (&values, 0..) |*v, i| {
            if (i == 6 or i == 8 or i == 10) v.* = @intCast(@as(*const c_int, @ptrCast(@alignCast(args.?[i].?))).*) else v.* = @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*;
        }
        calls += 1;
        return 0;
    }
};

test "GDN vsplit actual wrapper records32 threads,35328 bytes, both cuts and in-place/separate destinations" {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Mock.launch;
    var ks = struct { pdl: bool = false, gdn_vsplit: ?struct { chain_v8: cuda.Function } }{ .gdn_vsplit = .{ .chain_v8 = .{ .d = &d, .handle = @ptrFromInt(64) } } };
    var owner = .{ .k = &ks, .stream = cuda.Stream{ .d = &d, .handle = null } };
    Mock.calls = 0;
    for ([_]u64{ 0, 6 }) |dst| {
        try api.ops.vsplit(&owner, 1, 2, 3, 4, 5, dst, 65, 9, .{ .{ .row = 15, .state = 7 }, .{ .row = 31, .state = 8 } });
        try std.testing.expectEqualSlices(u32, &.{ 32, 8, 1 }, &Mock.grid);
        try std.testing.expectEqualSlices(u32, &.{ 32, 1, 1 }, &Mock.block);
        try std.testing.expectEqual(@as(u32, 35328), Mock.shared);
        try std.testing.expectEqualSlices(u64, &.{ 1, 2, 3, 4, 5, if (dst == 0) 5 else dst, 65, 9, 15, 7, 31, 8 }, &Mock.values);
    }
    try std.testing.expectEqual(@as(usize, 2), Mock.calls);
}

test {
    _ = @import("gdn_vsplit_stress.zig");
    _ = core.contract.registry;
}

test "GDN vsplit fixtures always request two distinct nonzero cuts, including short staging edges" {
    for ([_]usize{ 2, 15, 16, 17, 64, 65, 129, 257, 1024 }) |rows| {
        for ([_]usize{ 15, 16, 17 }) |seam| {
            const cut = adapter.cutRows(rows, seam);
            try std.testing.expect(cut[0] > 0 and cut[0] < cut[1] and cut[1] <= rows);
        }
    }
}

test "GDN vsplit candidate and frozen reference are pending on every compiler, with real launch dimensions" {
    var count: usize = 0;
    for (core.contract.registry.cuda_pending) |record| {
        if (!std.mem.eql(u8, record.launch.symbol, "fn_gdn_chain_v8") and
            !std.mem.eql(u8, record.launch.symbol, "tf_ref_gdn_vsplit_chain")) continue;
        count += 1;
        for ([_]?core.contract.limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (core.contract.registry.usageFor(record, release)) |usage| try std.testing.expectEqual(@as(u32, 0), usage.regs);
        }
    }
    try std.testing.expectEqual(@as(usize, 2), count);
    var live: usize = 0;
    for (core.contract.registry.all_cuda) |record| {
        if (std.mem.eql(u8, record.launch.symbol, "fn_gdn_chain_v8") or
            std.mem.eql(u8, record.launch.symbol, "tf_ref_gdn_vsplit_chain")) live += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), live);
}
