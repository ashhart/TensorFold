//! Exercise the production GDN WY launch boundary, real startup/reader env, and pending records without a GPU.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const adapter = @import("contract_gdn_wy.zig");
const check_ = @import("check.zig");
const api = flash.gdn_wy_contract;
const wy = api.layout;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

export fn tf_compile_gdn_wy_contract(gpu: *const check_.Gpu, stream: *const cuda.Stream, baseline: *const cuda.Function) c_int {
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const suite = adapter.Set.init(gpu.*, stream.*, gpu.gpa, &list, baseline.*) catch return 1;
    suite.deinit();
    return 0;
}

export fn tf_compile_gdn_wy_registration(gpu: *const check_.Gpu, stream: *const cuda.Stream, controls: *const cuda.Module) c_int {
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const suite = @import("contract_flashnext_more.zig").Set.init(gpu.*, stream.*, gpu.gpa, &list, controls.*) catch return 1;
    suite.deinit();
    return 0;
}

const Call = struct {
    fn_handle: usize,
    grid: [3]u32,
    block: [3]u32,
    shared: u32,
    vals: [12]u64,
};

const Mock = struct {
    var log: [8]Call = undefined;
    var count: usize = 0;

    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, smem: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        var entry: Call = .{ .fn_handle = @intFromPtr(f), .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = smem, .vals = @splat(0) };
        const is_prep = entry.fn_handle == 0x100;
        const n_args: usize = if (is_prep) 11 else 12;
        for (0..n_args) |i| {
            const is_int = (is_prep and i >= 9) or (!is_prep and i >= 10);
            entry.vals[i] = if (is_int) @intCast(@as(*const c_int, @ptrCast(@alignCast(args.?[i].?))).*) else @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*;
        }
        log[count] = entry;
        count += 1;
        return 0;
    }
};

test "GDN WY actual wrapper packs prep and recur across single-slab, in-place, and multi-slab 1025 rows" {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Mock.launch;
    const WyStub = struct { prep: cuda.Function, recur: cuda.Function, scratch: struct { ptr: u64 }, max_chunks: u32 };
    var ks = struct { pdl: bool = false, gdn_wy: ?WyStub }{ .gdn_wy = .{
        .prep = .{ .d = &d, .handle = @ptrFromInt(0x100) },
        .recur = .{ .d = &d, .handle = @ptrFromInt(0x200) },
        .scratch = .{ .ptr = 0x100000 },
        .max_chunks = wy.nChunks(api.kernels.GdnWy.slab_rows),
    } };
    var owner = .{ .k = &ks, .stream = cuda.Stream{ .d = &d, .handle = null } };

    // Separate-state and in-place single-slab launches (65 rows -> 3 chunks).
    for ([_]u64{ 0, 600 }) |dst| {
        Mock.count = 0;
        try api.ops.wy(&owner, 100, 200, 300, 400, 500, dst, 65, 900);
        try std.testing.expectEqual(@as(usize, 2), Mock.count);
        const p = Mock.log[0];
        const r = Mock.log[1];
        try std.testing.expectEqual(@as(usize, 0x100), p.fn_handle);
        try std.testing.expectEqualSlices(u32, &.{ 3, 32, 1 }, &p.grid);
        try std.testing.expectEqualSlices(u32, &.{ 256, 1, 1 }, &p.block);
        try std.testing.expectEqual(@as(u32, 0), p.shared);
        try std.testing.expectEqual(@as(u64, 3), p.vals[9]);
        try std.testing.expectEqual(@as(u64, 65), p.vals[10]);

        try std.testing.expectEqual(@as(usize, 0x200), r.fn_handle);
        try std.testing.expectEqualSlices(u32, &.{ 32, 8, 1 }, &r.grid);
        try std.testing.expectEqualSlices(u32, &.{ 64, 1, 1 }, &r.block);
        try std.testing.expectEqual(@as(u32, 0), r.shared);
        try std.testing.expectEqual(@as(u64, 500), r.vals[7]);
        try std.testing.expectEqual(@as(u64, 900), r.vals[8]);
        try std.testing.expectEqual(@as(u64, if (dst == 0) 500 else dst), r.vals[9]);
        try std.testing.expectEqual(@as(u64, 3), r.vals[10]);
        try std.testing.expectEqual(@as(u64, 65), r.vals[11]);
    }

    // Multi-slab 1025 rows: slab 0 (1024 rows, 32 chunks) then slab 1 (1 row, 1 chunk, cur_in = dst_state).
    Mock.count = 0;
    try api.ops.wy(&owner, 100, 200, 300, 400, 500, 600, 1025, 900);
    try std.testing.expectEqual(@as(usize, 4), Mock.count);
    try std.testing.expectEqualSlices(u32, &.{ 32, 32, 1 }, &Mock.log[0].grid);
    try std.testing.expectEqual(@as(u64, 1024), Mock.log[0].vals[10]);
    try std.testing.expectEqual(@as(u64, 500), Mock.log[1].vals[7]);
    try std.testing.expectEqual(@as(u64, 600), Mock.log[1].vals[9]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 32, 1 }, &Mock.log[2].grid);
    try std.testing.expectEqual(@as(u64, 100 + 1024 * wy.nk * wy.dk * 4), Mock.log[2].vals[0]);
    try std.testing.expectEqual(@as(u64, 1), Mock.log[2].vals[10]);
    try std.testing.expectEqual(@as(u64, 600), Mock.log[3].vals[7]);
    try std.testing.expectEqual(@as(u64, 900 + 1024 * wy.nv * wy.dv * 4), Mock.log[3].vals[8]);
    try std.testing.expectEqual(@as(u64, 600), Mock.log[3].vals[9]);
    try std.testing.expectEqual(@as(u64, 1), Mock.log[3].vals[11]);
}

test "GDN WY real startup validator and Forms.resolve enforce strict 0/1 and refuse blanks" {
    const t = std.testing;
    const saved_z = getenv(wy.env_flag);
    const saved: ?[:0]u8 = if (saved_z) |p| blk: {
        const s = std.mem.span(p);
        const buf = try t.allocator.allocSentinel(u8, s.len, 0);
        @memcpy(buf, s);
        break :blk buf;
    } else null;
    defer {
        if (saved) |s| {
            _ = setenv(wy.env_flag, s.ptr, 1);
            t.allocator.free(s);
        } else {
            _ = unsetenv(wy.env_flag);
        }
    }

    _ = unsetenv(wy.env_flag);
    try flash.env_validate.startup();
    try t.expect(!api.kernels.Forms.resolve().gdn_wy);

    _ = setenv(wy.env_flag, "0", 1);
    try flash.env_validate.startup();
    try t.expect(!api.kernels.Forms.resolve().gdn_wy);

    _ = setenv(wy.env_flag, "1", 1);
    try flash.env_validate.startup();
    try t.expect(api.kernels.Forms.resolve().gdn_wy);

    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n", " 1", "1 ", "2", "true" }) |bad| {
        _ = setenv(wy.env_flag, bad.ptr, 1);
        try t.expectError(error.InvalidEnvironment, flash.env_validate.startup());
        try t.expect(!api.kernels.Forms.resolve().gdn_wy);
    }
}

test "GDN WY cost-cache form key stays separate from default and vsplit" {
    const def_key = api.cost_cache.formsBits(.{});
    const wy_key = api.cost_cache.formsBits(.{ .gdn_wy = true });
    const vs_key = api.cost_cache.formsBits(.{ .gdn_vsplit = true });
    try std.testing.expect(def_key != wy_key);
    try std.testing.expect(wy_key != vs_key);
    try std.testing.expectEqual(@as(u64, 1) << 38, wy_key ^ def_key);
}

test {
    _ = @import("gdn_wy_stress.zig");
    _ = core.contract.registry;
}

test "GDN WY prep and recur records are pending on every compiler with real launch dimensions" {
    var pending_count: usize = 0;
    for (core.contract.registry.cuda_pending) |record| {
        if (!std.mem.eql(u8, record.launch.symbol, wy.prep_symbol) and
            !std.mem.eql(u8, record.launch.symbol, wy.recur_symbol)) continue;
        pending_count += 1;
        for ([_]?core.contract.limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (core.contract.registry.usageFor(record, release)) |usage| try std.testing.expectEqual(@as(u32, 0), usage.regs);
        }
    }
    try std.testing.expectEqual(@as(usize, 2), pending_count);
    var live_count: usize = 0;
    for (core.contract.registry.all_cuda) |record| {
        if (std.mem.eql(u8, record.launch.symbol, wy.prep_symbol) or
            std.mem.eql(u8, record.launch.symbol, wy.recur_symbol)) live_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), live_count);
}
