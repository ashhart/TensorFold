//! Pruned GLM admission and the actual router launch boundary on the host.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const dsa = @import("config_dsa.zig");
const cfg = @import("config.zig");
const glue = @import("cuda_glue.zig");
const headers = @import("cuda_moe_headers.zig");
const t = std.testing;

test "GLM pruned: every expert count through 256 keeps its ownership and valid top-k" {
    const a = t.allocator;
    for (1..257) |count| {
        const raw = try dsa.dsaConfig(a, 4, 1, @intCast(count), 8192);
        defer a.free(raw);
        const k = @min(count, 8);
        const replacement = try std.fmt.allocPrint(a, "\"num_experts_per_tok\": {d}", .{k});
        defer a.free(replacement);
        const text = try std.mem.replaceOwned(u8, a, raw, "\"num_experts_per_tok\": 8", replacement);
        defer a.free(text);
        const c = try dsa.of(a, text);
        try t.expectEqual(count, c.experts);
        try t.expectEqual(k, c.topk);
        try t.expectEqual([2]u32{ 0, @intCast(count) }, c.own);
        try t.expect(c.exl3 and c.dsa);
    }
    const raw = try dsa.dsaConfig(a, 78, 3, 256, 154880);
    defer a.free(raw);
    const full = try dsa.parse(a, raw);
    const pruned = try std.mem.replaceOwned(u8, a, raw, "\"n_routed_experts\": 256", "\"n_routed_experts\": 168");
    defer a.free(pruned);
    var restored = try dsa.parse(a, pruned);
    restored.experts = 256;
    restored.own[1] = 256;
    try t.expect(std.meta.eql(full, restored));
    const flash = try cfg.textConfig(a, 2, 1, &.{1}, 288, 8192, 4096);
    defer a.free(flash);
    try t.expectEqual(@as(u32, 288), (try dsa.of(a, flash)).experts);
}

test "GLM pruned: invalid expert and top-k counts refuse before dispatch" {
    const a = t.allocator;
    const raw = try dsa.dsaConfig(a, 4, 1, 168, 8192);
    defer a.free(raw);
    for ([_][2][]const u8{
        .{ "\"n_routed_experts\": 168", "\"n_routed_experts\": 0" },
        .{ "\"n_routed_experts\": 168", "\"n_routed_experts\": 257" },
        .{ "\"n_routed_experts\": 168", "\"n_routed_experts\": 7" },
        .{ "\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 0" },
        .{ "\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 9" },
        .{ "\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 169" },
    }) |pair| {
        const bad = try std.mem.replaceOwned(u8, a, raw, pair[0], pair[1]);
        defer a.free(bad);
        try t.expectError(error.UnsupportedGlmShape, dsa.of(a, bad));
    }
}

test "GLM pruned: router rows and correction bias must exactly match the configured table" {
    for ([_]usize{ 1, 167, 168, 255, 256 }) |count| {
        var router: core.checkpoint.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ count, 6144, 0, 0, 0 }, .bytes = &.{} };
        var bias: core.checkpoint.Tensor = .{ .dtype = .f32, .rank = 1, .shape = .{ count, 0, 0, 0, 0 }, .bytes = &.{} };
        try headers.check(router, bias, count, 6144);
        router.shape[0] += 1;
        try t.expectError(error.UnexpectedTensor, headers.check(router, bias, count, 6144));
        router.shape[0] = count;
        router.shape[1] -= 1;
        try t.expectError(error.UnexpectedTensor, headers.check(router, bias, count, 6144));
        router.shape[1] = 6144;
        bias.shape[0] += 1;
        try t.expectError(error.UnexpectedTensor, headers.check(router, bias, count, 6144));
        bias.shape[0] = count;
        bias.rank = 2;
        bias.shape[1] = 1;
        try t.expectError(error.UnexpectedTensor, headers.check(router, bias, count, 6144));
    }
}

const Record = struct {
    var calls: usize = 0;
    var tile_experts: i64 = 0;
    var tile_y: u32 = 0;
    var selection: [2]c_int = .{ 0, 0 };
    var live: usize = 0;
    fn alloc(out: *u64, _: usize) callconv(.c) c_int {
        live += 1;
        out.* = 0x100000;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        live -= 1;
        return 0;
    }
    fn fill(_: u64, _: u8, _: usize) callconv(.c) c_int {
        return 0;
    }
    fn copy(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn arg(comptime T: type, args: ?[*]?*anyopaque, index: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[index].?))).*;
    }
    fn launch(f: cuda.abi.Function, _: c_uint, gy: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        calls += 1;
        switch (@intFromPtr(f)) {
            1 => {
                tile_experts = arg(i64, args, 6);
                tile_y = gy;
            },
            3 => selection = .{ arg(c_int, args, 5), arg(c_int, args, 6) },
            else => {},
        }
        return 0;
    }
};

test "GLM pruned: actual router and selection launches carry the expert tail and shared id" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Record.launch;
    d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Record.launch);
    var kernels: glue.Kernels = undefined;
    kernels.router_tile = .{ .d = &d, .handle = @ptrFromInt(1) };
    kernels.slice_sum = .{ .d = &d, .handle = @ptrFromInt(2) };
    kernels.topk = .{ .d = &d, .handle = @ptrFromInt(3) };
    const set: glue.Set = .{ .glue = &kernels };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    for ([_]usize{ 1, 7, 8, 167, 168, 255, 256 }) |count| {
        Record.calls = 0;
        const k = @min(count, 8);
        try glue.router(set, stream, 0x1000, 6144, 0x2000, 0x3000, 0x4000, 17, 6144, count);
        try glue.select(set, stream, 0x3000, 0x5000, 0x6000, 0x7000, 17, k, count, 2.5, true, null);
        try t.expectEqual(@as(usize, 3), Record.calls);
        try t.expectEqual(@as(i64, @intCast(count)), Record.tile_experts);
        try t.expectEqual(@as(u32, @intCast((count + 31) / 32)), Record.tile_y);
        try t.expectEqual([2]c_int{ @intCast(count), @intCast(k) }, Record.selection);
    }
    Record.calls = 0;
    for ([_][2]usize{ .{ 0, 0 }, .{ 168, 0 }, .{ 7, 8 }, .{ 256, 32 }, .{ 513, 8 } }) |pair|
        try t.expectError(error.TopkTooWide, glue.select(set, stream, 0, 0, 0, 0, 1, pair[1], pair[0], 2.5, true, null));
    try t.expectEqual(@as(usize, 0), Record.calls);
}

test "GLM pruned: real scratch allocation sizes router rows and picked slots from the config" {
    const a = t.allocator;
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Record.alloc;
    d.api.cuMemFree_v2 = Record.free;
    d.api.cuMemsetD8_v2 = Record.fill;
    for ([_]usize{ 1, 7, 168, 256 }) |count| for ([_]bool{ false, true }) |prompt| {
        const raw = try dsa.dsaConfig(a, 4, 1, @intCast(count), 8192);
        defer a.free(raw);
        const replacement = try std.fmt.allocPrint(a, "\"num_experts_per_tok\": {d}", .{@min(count, 8)});
        defer a.free(replacement);
        const text = try std.mem.replaceOwned(u8, a, raw, "\"num_experts_per_tok\": 8", replacement);
        defer a.free(text);
        const c = try dsa.parse(a, text);
        const w: @import("cuda_weights.zig").Weights = .{ .gpa = a, .config = c, .share = try @import("cuda_shard.zig").Share.of(&c, 0, 1) };
        const rows: usize = if (prompt) 2048 else 32;
        var buffers = try @import("cuda_state.zig").Buffers.init(&d, &w, rows, prompt, 8192, .{});
        try t.expectEqual(std.mem.alignForward(u64, rows * count * 4, 256), buffers.moe.pick - buffers.moe.mlog);
        try t.expectEqual(std.mem.alignForward(u64, rows * (c.topk + 1) * 4, 256), buffers.moe.wts - buffers.moe.pick);
        buffers.deinit();
        try t.expectEqual(@as(usize, 0), Record.live);
    };
}

pub fn loaderRefusals(comptime Loader: type) !void {
    const a = t.allocator;
    for ([_]u32{ 168, 256 }) |count| for (0..3) |fault| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const gpa = arena.allocator();
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const n: usize = count + @intFromBool(fault == 0);
        const hidden: usize = if (fault == 1) 511 else 512;
        const b: usize = count + @intFromBool(fault == 2);
        const router = try gpa.alloc(u8, n * hidden * 2);
        @memset(router, 0);
        const bias = try gpa.alloc(u8, b * 4);
        @memset(bias, 0);
        try core.checkpoint_fixture.write(gpa, t.io, tmp.dir, "model.safetensors", &.{
            .{ .name = "model.layers.1.mlp.gate.weight", .dtype = "BF16", .shape = &.{ n, hidden }, .bytes = router },
            .{ .name = "model.layers.1.mlp.gate.e_score_correction_bias", .dtype = "F32", .shape = &.{b}, .bytes = bias },
        });
        const path = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
        var ck = try core.Checkpoint.openModelPrefix(a, t.io, path, "model.");
        defer core.checkpoint.cache.close(&ck);
        const c: cfg.Config = .{ .dsa = true, .exl3 = true, .hidden = 512, .layers = 2, .dense_layers = 1, .experts = count };
        var w: @import("cuda_weights.zig").Weights = .{ .gpa = a, .config = c, .share = try @import("cuda_shard.zig").Share.of(&c, 0, 1) };
        defer w.deinit();
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = Record.alloc;
        d.api.cuMemFree_v2 = Record.free;
        d.api.cuMemcpyHtoD_v2 = Record.copy;
        d.api.cuStreamSynchronize = Record.sync;
        var loader: Loader = .{
            .gpa = a,
            .d = &d,
            .stream = .{ .d = &d, .handle = null },
            .pack_dense = undefined,
            .tools = undefined,
            .w = &w,
            .ck = &ck,
            .prefix = "model.",
        };
        defer loader.host.deinit(a);
        try t.expectError(error.UnexpectedTensor, loader.moeLayer(1));
        try t.expectEqual(@as(usize, 0), Record.live);
    };
}
