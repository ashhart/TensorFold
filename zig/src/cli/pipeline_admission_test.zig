//! Diffusers model_index.json admission through the three CLI commands, on synthetic trees and hub file lists.
const std = @import("std");
const registry = @import("core").pipeline_registry;
const pull = @import("pull.zig");
const info = @import("info.zig");
const models = @import("models.zig");

const Allocator = std.mem.Allocator;

fn indexFor(a: Allocator, spec: *const registry.Pipeline) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.print("{{\"_class_name\":\"{s}\",\"_diffusers_version\":\"0.38.0\"", .{spec.class_name});
    for (spec.components) |c| try out.writer.print(",\"{s}\":[\"pipeline_test\",\"{s}Component\"]", .{ c.name, c.name });
    try out.writer.writeAll("}");
    return out.written();
}

/// Writes `spec`'s complete checkpoint under `dir`, whose parent must exist.
fn writeCheckpoint(dir: std.Io.Dir, io: std.Io, a: Allocator, spec: *const registry.Pipeline) !void {
    for (spec.components) |c| {
        try dir.createDirPath(io, c.name);
        try dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ c.name, c.markers[0] }), .data = "{}" });
    }
    try dir.writeFile(io, .{ .sub_path = "model_index.json", .data = try indexFor(a, spec) });
}

fn hubPaths(a: Allocator, spec: *const registry.Pipeline) ![]const []const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    try paths.append(a, "model_index.json");
    for (spec.components) |c| try paths.append(a, try std.fmt.allocPrint(a, "{s}/{s}", .{ c.name, c.markers[0] }));
    return paths.items;
}

test "pull: a WanPipeline tree is admitted from the hub file list without a config.json" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const wan = registry.find("WanPipeline").?;
    const bytes = try indexFor(a, wan);
    const paths = try hubPaths(a, wan);
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expect(try pull.admitPipelineIndex(a, &out.writer, &err.writer, .{}, "Org/Wan", bytes, paths));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Org/Wan: WanPipeline (video Diffusers pipeline, not served by this build yet)") != null);
    try std.testing.expectEqual(@as(usize, 0), err.written().len);

    var missing: std.ArrayList([]const u8) = .empty;
    for (paths) |p| if (!std.mem.startsWith(u8, p, "vae/")) try missing.append(a, p);
    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    try std.testing.expect(!try pull.admitPipelineIndex(a, &out.writer, &err.writer, .{}, "Org/Wan", bytes, missing.items));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "WanPipeline needs a vae/ folder") != null);

    out.clearRetainingCapacity();
    err.clearRetainingCapacity();
    try std.testing.expect(!try pull.admitPipelineIndex(a, &out.writer, &err.writer, .{}, "Org/Unknown", "{\"_class_name\":\"MadeUpPipeline\"}", &.{}));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "MadeUpPipeline") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "not a registered Diffusers pipeline") != null);
}

test "info: a MOSS-Image tree reports its class, kind, subcomponents and backend without a config.json" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const moss = registry.find("MOSSImagePipeline").?;
    try writeCheckpoint(tmp.dir, io, a, moss);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
    const text = out.written();
    try std.testing.expect(std.mem.indexOf(u8, text, "pipeline: MOSSImagePipeline (image, Diffusers model_index.json)") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "subcomponents: transformer, text_encoder, tokenizer, vae, scheduler") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "backend: served natively on CUDA") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "memory floor") == null);
}

test "info: a video pipeline is reported as unserved, and a missing subcomponent is refused by name" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ltx = registry.find("LTXPipeline").?;
    try writeCheckpoint(tmp.dir, io, a, ltx);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "pipeline: LTXPipeline (video, Diffusers model_index.json)") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "backend: not served by this build yet") != null);

    try tmp.dir.deleteTree(io, "transformer");
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "LTXPipeline needs the checkpoint's transformer/ folder") != null);
}

test "models: a cached pipeline is listed with its kind and backend, a broken index is skipped" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    const root = try std.fmt.allocPrint(a, ".tf-models-pipeline-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const w = std.Io.Dir.cwd();
    const wan = registry.find("WanPipeline").?;
    const snap = try std.fmt.allocPrint(a, "{s}/models--Org--Wan/snapshots/rev1", .{root});
    try w.createDirPath(io, snap);
    var dir = try w.openDir(io, snap, .{});
    defer dir.close(io);
    try writeCheckpoint(dir, io, a, wan);
    try w.createDirPath(io, try std.fmt.allocPrint(a, "{s}/models--Org--Wan/refs", .{root}));
    try w.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/models--Org--Wan/refs/main", .{root}), .data = "rev1" });
    const bad = try std.fmt.allocPrint(a, "{s}/models--Org--Unknown/snapshots/rev2", .{root});
    try w.createDirPath(io, bad);
    try w.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/model_index.json", .{bad}), .data = "{\"_class_name\":\"MadeUpPipeline\"}" });
    try w.createDirPath(io, try std.fmt.allocPrint(a, "{s}/models--Org--Unknown/refs", .{root}));
    try w.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/models--Org--Unknown/refs/main", .{root}), .data = "rev2" });

    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try models.run(a, io, &out.writer, null, root, .{}, .{}));
    const text = out.written();
    try std.testing.expect(std.mem.indexOf(u8, text, "Org/Wan: WanPipeline (video pipeline, not served by this build yet)") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "Org/Unknown") == null);

    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try models.run(a, io, &out.writer, null, root, .{ .json = true }, .{}));
    var parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed.deinit();
    const listed = parsed.value.object.get("models").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), listed.len);
    try std.testing.expectEqualStrings("WanPipeline", listed[0].object.get("family").?.string);
    try std.testing.expectEqualStrings("video", listed[0].object.get("kind").?.string);
    try std.testing.expectEqualStrings("not served by this build yet", listed[0].object.get("backend").?.string);
}
