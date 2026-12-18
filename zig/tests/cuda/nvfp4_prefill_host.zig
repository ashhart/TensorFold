//! Recording-driver coverage of the actual optional loader, geometry and prompt ABI.
const std = @import("std");
const cuda = @import("cuda");
const v2 = cuda.nvfp4_prefill;
const abi = cuda.abi;
const t = std.testing;
const Seen = struct {
    var lookups: usize = 0;
    var attributes: usize = 0;
    var calls: usize = 0;
    var shared: u32 = 0;
    var grid: u32 = 0;
    var block: u32 = 0;
    var id: usize = 0;
    var args: [15]u64 = undefined;
    fn get(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        for (v2.symbols, 0..) |symbol, i| if (std.mem.eql(u8, std.mem.span(name), symbol)) {
            lookups += 1;
            out.* = @ptrFromInt(100 + i);
            return abi.success;
        };
        return abi.error_not_found;
    }
    fn set(_: abi.Function, _: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
        attributes += 1;
        return abi.success;
    }
    fn arg(comptime T: type, ptr: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(ptr.?[i].?))).*;
    }
    fn run(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, ptr: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        calls += 1;
        id = @intFromPtr(f);
        grid = gx;
        block = bx;
        shared = sm;
        inline for (.{ 0, 1, 2, 4, 11, 12, 14 }) |i| args[i] = arg(u64, ptr, i);
        inline for (.{ 3, 13 }) |i| args[i] = @as(u32, @bitCast(arg(f32, ptr, i)));
        inline for (.{ 5, 6, 7, 8, 9, 10 }) |i| args[i] = @intCast(arg(i32, ptr, i));
        return abi.success;
    }
};

test "NVFP4 prefill: disabled and other architectures perform no optional lookups" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleGetFunction = Seen.get;
    d.api.cuFuncSetAttribute = Seen.set;
    var p: cuda.nvfp4.Prompt = undefined;
    p.mod = .{ .d = &d, .handle = null };
    p.sms = 48;
    Seen.lookups = 0;
    Seen.attributes = 0;
    for ([_]u32{ 80, 86, 89, 120, 121, 130 }) |cap| {
        p.capability = cap;
        try t.expectEqual(@as(?v2.Set, null), try v2.loadOn(&p, false, false));
        try t.expectEqual(@as(?v2.Set, null), try v2.loadOn(&p, true, true));
        if (cap != 121) try t.expectEqual(@as(?v2.Set, null), try v2.loadOn(&p, true, false));
    }
    try t.expectEqual(@as(usize, 0), Seen.lookups);
    try t.expectEqual(@as(usize, 0), Seen.attributes);
    p.capability = 121;
    const selected = (try v2.loadOn(&p, true, false)).?;
    try t.expectEqual(@as(usize, 3), Seen.lookups);
    try t.expectEqual(@as(usize, 3), Seen.attributes);
    try t.expectEqual(@as(usize, 48), selected.sms);
}

test "NVFP4 prefill: exact packed-weight ABI and capped persistent grids at 2K and odd tails" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Seen.run;
    var selected: v2.Set = .{ .functions = undefined, .sms = 48 };
    for (&selected.functions, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(100 + i) };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const w: cuda.qmmf.Weight = .{ .mode = .fp4, .codes = 0x2000, .scales = 0x3000, .scale = 0.0123, .n = 1024, .k = 5120, .npad = 1024 };
    Seen.calls = 0;
    for ([_]usize{ 1, 16, 17, 64, 127, 128, 129, 257, 2048, 2049 }) |m| {
        const before = Seen.calls;
        try t.expect(!try v2.matmul(null, stream, 0x1000, 5136, m, w, 0x4000, .bf16));
        try t.expectEqual(before, Seen.calls);
        if (m < 128) {
            try t.expect(!try v2.matmul(selected, stream, 0x1000, 5136, m, w, 0x4000, .bf16));
            try t.expectEqual(before, Seen.calls);
            continue;
        }
        for ([_]cuda.qmmf.Out{ .bf16, .f32 }) |out| {
            try t.expect(try v2.matmul(selected, stream, 0x1000, 5136, m, w, 0x4000, out));
            try t.expectEqual(@as(usize, if (out == .bf16) 100 else 101), Seen.id);
            try t.expectEqual(@as(u32, 128), Seen.block);
            try t.expectEqual(@as(u32, 25632), Seen.shared);
            try t.expectEqual(@as(u32, @intCast(@min(144, (m + 63) / 64 * 8))), Seen.grid);
            try t.expectEqualSlices(u64, &.{ 0x1000, 0x2000, 0x3000, @as(u32, @bitCast(w.scale)), 0x4000, m, 1024, 5120, 1024, 5136 }, Seen.args[0..10]);
            try t.expectEqualSlices(u64, &.{ 0, 0, 0, 0 }, Seen.args[11..15]);
        }
        var up = w;
        up.codes = 0x5000;
        up.scales = 0x6000;
        up.scale = 0.0071;
        try t.expect(try v2.swiglu(selected, stream, 0x1000, 5136, m, w, up, 0x4000, 0x7000));
        try t.expectEqual(@as(usize, 102), Seen.id);
        try t.expectEqual(@as(u32, 256), Seen.block);
        try t.expectEqual(@as(u32, 34848), Seen.shared);
        try t.expectEqual(@as(u32, @intCast(@min(96, (m + 63) / 64 * 8))), Seen.grid);
        try t.expectEqualSlices(u64, &.{ up.codes, up.scales, @as(u32, @bitCast(up.scale)), 0x7000 }, Seen.args[11..15]);
    }
    for ([_]cuda.qmmf.Mode{ .fp8, .mxfp8, .fp8g, .bf16 }) |mode| {
        var bad = w;
        bad.mode = mode;
        try t.expect(!v2.eligible(2048, bad, 5120));
    }
    var bad = w;
    bad.k = 5119;
    try t.expect(!v2.eligible(2048, bad, 5120));
    try t.expect(!v2.eligible(2048, w, 5121));
    try t.expect(!v2.eligible(2048, w, 5112));
}

test "NVFP4 prefill: resource declarations stay pending and cannot qualify a device" {
    const reg = @import("core").contract.registry;
    var found: usize = 0;
    for (reg.all_cuda) |record| if (std.mem.startsWith(u8, record.launch.name, "prompt16 Qwen NVFP4 prefill V2")) {
        try t.expectEqual(reg.none, record.usage);
        try t.expect(!record.geometry_pending);
        try t.expectEqual(@as(u32, 121), record.launch.min_sm);
        try t.expectEqual(@as(u32, 121), record.launch.max_sm);
        try t.expect(try reg.checkCuda(t.allocator, &.{record}, true) > 0);
        found += 1;
    };
    try t.expectEqual(@as(usize, 3), found);
}
