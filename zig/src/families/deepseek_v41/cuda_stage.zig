//! CUDA stage option validation, layer-range selection, plan building, and rope upload helper for cuda_model.zig.
const std = @import("std");
const env = @import("sys").environment;
const Config = @import("config.zig").Config;
const Pack = @import("pack.zig").Pack;
const plan = @import("plan.zig");
const boot_mem = @import("boot_mem.zig");
const stage = @import("stage_range.zig");

/// TF_DSV41_FRONT_STAGE=1: follower (or front server) opens layers 0..31 without head/DSpark.
pub fn frontStageEnv() !bool {
    return env.read(bool, "TF_DSV41_FRONT_STAGE", false);
}

pub fn isStaged(o: anytype) bool {
    return o.stage_rank != null or o.front_stage;
}

pub fn validateOptions(o: anytype) !void {
    if (o.stage_rank) |which| {
        if (which == .studio or o.front_stage or o.drafts or o.own_prefill or o.layers != null or o.prompt_cache_gib != null or
            o.prefill_rows == 0 or o.prefill_rows > stage.max_window) return error.UnsupportedCudaStage;
    }
    if (o.front_stage) {
        if (o.drafts or o.layers != null or o.prefill_rows == 0 or o.prefill_rows > stage.max_window) return error.UnsupportedCudaStage;
    }
}

pub fn validateTp(o: anytype, rank: u32, world: u32) !void {
    if (o.stage_rank != null and (rank != 0 or world != 1)) return error.UnsupportedCudaStage;
}

pub fn backboneLayers(a: std.mem.Allocator, cfg: *const Config, o: anytype) ![]const u32 {
    if (o.layers) |ls| return a.dupe(u32, ls);
    const range: stage.Range = if (o.stage_rank) |which|
        stage.ranges[@backingInt(which)]
    else if (o.front_stage)
        .{ .first = 0, .end = stage.front_end }
    else
        .{ .first = 0, .end = cfg.layers };
    const all = try a.alloc(u32, range.end - range.first);
    for (all, range.first..) |*l, i| l.* = @intCast(i);
    return all;
}

pub fn buildPlan(gpa: std.mem.Allocator, cfg: *const Config, pack: *const Pack, rank: u32, world: u32, blocks: []const u32, o: anytype, float_linear: bool) !plan.Plan {
    if (o.stage_rank) |which| return plan.buildStage(gpa, cfg, pack, which);
    if (o.front_stage) return plan.buildFrontTp(gpa, cfg, pack, rank, world, float_linear);
    return plan.build(gpa, cfg, pack, .{ .rank = rank, .world = world, .blocks = blocks, .top = true, .dspark = o.drafts, .float_linear = float_linear });
}

pub fn configureForward(f: anytype, backbone: []const u32, o: anytype) void {
    f.layers = backbone;
    f.stage_rank = o.stage_rank;
    f.front_stage = o.front_stage;
    if (o.front_stage) f.graphs_default = true;
}

pub fn validateRuntime(o: anytype, slots: u32, limit: i64, has_kv: bool) !void {
    if (isStaged(o) and (slots != 1 or limit < 1 or limit > stage.max_context))
        return error.UnsupportedCudaStage;
    if ((o.stage_rank == .spark_b or o.front_stage) and !has_kv)
        return error.StageNeedsPagedKv;
}

pub fn loadAot(
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *const @import("cuda").Driver,
    device: @import("cuda").abi.Device,
    dir: []const u8,
) !@import("cuda").aot.Set {
    const manifest = try std.fs.path.join(gpa, &.{ dir, "aot.json" });
    defer gpa.free(manifest);
    std.Io.Dir.cwd().access(io, manifest, .{}) catch |err| switch (err) {
        error.FileNotFound => return .{
            .parsed = try @import("cuda").aot.parseSpecs(gpa, "{\"kernels\":[]}"),
            .variants = &.{},
            .gpa = gpa,
        },
        else => return err,
    };
    return @import("cuda").aot.Set.load(gpa, io, driver, device, dir);
}

pub fn ropeFileRows(io: std.Io, assets: []const u8, rope_name: []const u8) ?u64 {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ assets, rope_name }) catch return null;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    const len = f.length(io) catch return null;
    if (len <= boot_mem.rope_header) return null;
    return (len - boot_mem.rope_header) / (2 * 64 * 4);
}

pub fn uploadRope(gpa: std.mem.Allocator, io: std.Io, a: std.mem.Allocator, assets: []const u8, rope_name: []const u8, want: usize, runner: anytype, f: anytype, driver: anytype) !void {
    const Sink = struct {
        runner: @TypeOf(runner),
        f: @TypeOf(f),
        driver: @TypeOf(driver),
        pub fn table(s: @This(), i: usize, bytes: []const u8) !void {
            const role = ([_][]const u8{ "s.rope.main", "s.rope.comp" })[i];
            const p = s.runner.addressOf(role) orelse return;
            try s.f.upload(p, bytes);
        }
        pub fn done(s: @This()) !void {
            try s.driver.synchronize();
        }
    };
    try boot_mem.uploadRope(gpa, io, try std.fs.path.join(a, &.{ assets, rope_name }), want, Sink{ .runner = runner, .f = f, .driver = driver });
}

test "loadAot: absent aot.json returns empty set, while existing manifest with missing cubin preserves FileNotFound" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    var driver: @import("cuda").Driver = undefined;
    const device: @import("cuda").abi.Device = 0;
    var empty = try loadAot(gpa, io, &driver, device, dir);
    defer empty.deinit();
    try std.testing.expectEqual(@as(usize, 0), empty.variants.len);
    const manifest =
        \\{"kernels":[{"fn":"_probe","hash":"missing_cubin","name":"probe","num_warps":4,"params":[],"consts":{}}]}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "aot.json", .data = manifest });
    try std.testing.expectError(error.FileNotFound, loadAot(gpa, io, &driver, device, dir));
}
