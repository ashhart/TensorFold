//! model_index.json dispatch without a GPU: MOSS-Image opens, a registered video class and an unknown class refuse.
const std = @import("std");
const api = @import("engine_api");
const pipeline = @import("cuda_pipeline.zig");
const refusals = @import("cuda_refusal.zig");

fn noCapability(_: std.mem.Allocator, _: ?u32, _: *[]const u8) !?u32 {
    return null;
}

fn index(tmp: *std.testing.TmpDir, io: std.Io, a: std.mem.Allocator, text: []const u8) ![:0]u8 {
    try tmp.dir.writeFile(io, .{ .sub_path = "model_index.json", .data = text });
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

const targets: refusals.Targets = .{ .built_sm = null, .sms = &.{}, .with_kernels = false };
const open: api.Open = .{ .dir = ".", .model_type = "unknown" };

test "cuda pipeline dispatch: MOSS-Image's index opens its host, and no index stays a token family" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var moss = std.testing.tmpDir(.{});
    defer moss.cleanup();
    const dir = try index(&moss, io, a, "{\"_class_name\":\"MOSSImagePipeline\"}");
    const got = pipeline.detect(a, io, dir);
    try std.testing.expect(got.image_host == .moss_image and got.refusal == null);
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(?pipeline.ImageHost, .moss_image), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "unknown" }, targets, noCapability, &problem));

    var none = std.testing.tmpDir(.{});
    defer none.cleanup();
    const token = try none.dir.realPathFileAlloc(io, ".", a);
    const empty = pipeline.detect(a, io, token);
    try std.testing.expect(empty.image_host == .none and empty.refusal == null);
    try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, .{ .dir = token, .model_type = "qwen3_5" }, targets, noCapability, &problem));
}

test "cuda pipeline dispatch: a registered video class and an unknown class refuse by name, never as a text model" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    for ([_]struct { []const u8, []const u8 }{
        .{ "{\"_class_name\":\"WanPipeline\"}", "WanPipeline" },
        .{ "{\"_class_name\":\"MadeUpPipeline\"}", "MadeUpPipeline" },
        .{ "{\"_class_name\":7}", "_class_name" },
    }) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try index(&tmp, io, a, case[0]);
        var problem: []const u8 = "";
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, .{ .dir = dir, .model_type = open.model_type }, targets, noCapability, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, case[1]) != null);
        if (std.mem.eql(u8, case[1], "WanPipeline")) try std.testing.expect(std.mem.indexOf(u8, problem, "never opens as a text model") != null);
    }
}

test "cuda pipeline dispatch: Volta product refusal precedes image pipeline dispatch" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try index(&tmp, io, a, "{\"_class_name\":\"MOSSImagePipeline\"}");
    var problem: []const u8 = "";
    const volta: refusals.Targets = .{ .built_sm = 70, .sms = &.{70}, .with_kernels = true };
    try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "unknown" }, volta, noCapability, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "sm_70 product: MOSS-Image is not qualified") != null);
}

test "cuda pipeline dispatch: Volta refuses Qwen4 before checkpoint weights or family routing" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const mixed: refusals.Targets = .{ .built_sm = null, .sms = &.{ 70, 86 }, .with_kernels = true };
    const volta: refusals.Targets = .{ .built_sm = 70, .sms = &.{70}, .with_kernels = true };
    const capability = struct {
        fn get(_: std.mem.Allocator, device: ?u32, _: *[]const u8) !?u32 {
            return if ((device orelse 0) == 1) @as(u32, 70) else @as(u32, 86);
        }
    }.get;
    for ([_][]const u8{ "qwen4", "qwen4_moe", "qwen4_exp", "qwen4_exp_text" }) |model_type| {
        const on_volta: api.Open = .{ .dir = dir, .model_type = model_type, .device = 1 };
        const on_ampere: api.Open = .{ .dir = dir, .model_type = model_type, .device = 0 };
        var problem: []const u8 = "";
        const expected = try std.fmt.allocPrint(a, "sm_70 product: {s} is not qualified", .{model_type});
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, on_volta, volta, noCapability, &problem));
        try std.testing.expectStringStartsWith(problem, expected);
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, on_volta, mixed, capability, &problem));
        try std.testing.expectStringStartsWith(problem, expected);
        problem = "";
        try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, on_ampere, mixed, capability, &problem));
        try std.testing.expectEqualStrings("", problem);
    }
}
