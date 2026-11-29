//! What the GLP container says about itself: the keys a consumer reads before it reads the directions.

const std = @import("std");
const gguf = @import("glp_container.zig");
const glp = @import("glp.zig");
const t = @import("glp_test.zig");

test "a file that names itself carries what it said, and the model it came from" {
    const a = std.testing.allocator;
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const bytes = try glp.write(a, .{
        .base_model = "TensorFold/Qwen3.8-27B-MLX-4bit",
        .base_revision = "22d8d538154e0e5b6f8dcb1fcc74a60a0798104c",
        .publication = .{
            .name = "Qwen3.8-27B-sample-cvec-per_layer-L10-58-a1",
            .description = "A sample control vector.",
            .author = "TensorFold",
            .license = "MIT",
            .model_hint = "qwen3_5",
            .measured_effect = "a sample note on the strength",
            .created = "2026-10-27",
        },
        .layers = &layers,
    });
    defer a.free(bytes);
    var read = try t.readOk(bytes);
    defer read.deinit();
    const p = read.vector.publication;
    try std.testing.expectEqualStrings("Qwen3.8-27B-sample-cvec-per_layer-L10-58-a1", p.name.?);
    try std.testing.expectEqualStrings("A sample control vector.", p.description.?);
    try std.testing.expectEqualStrings("TensorFold", p.author.?);
    try std.testing.expectEqualStrings("MIT", p.license.?);
    try std.testing.expectEqualStrings("qwen3_5", p.model_hint.?);
    try std.testing.expectEqualStrings("a sample note on the strength", p.measured_effect.?);
    try std.testing.expectEqualStrings("2026-10-27", p.created.?);

    // The container itself carries the keys a consumer reads, not only the reader.
    var parsed = try t.parseFile(a, bytes);
    defer parsed.deinit();
    try std.testing.expectEqualStrings("Qwen3.8-27B-sample-cvec-per_layer-L10-58-a1", parsed.file.str("general.name").?);
    try std.testing.expectEqualStrings("TensorFold", parsed.file.str("general.author").?);
    try std.testing.expectEqualStrings("qwen3_5", parsed.file.str("controlvector.model_hint").?);
    try std.testing.expectEqual(@as(u64, 1), parsed.file.num("controlvector.layer_count").?);
    try std.testing.expectEqual(@as(u64, 1), parsed.file.num("general.base_model.count").?);
    try std.testing.expectEqualStrings("Qwen3.8-27B-MLX-4bit", parsed.file.str("general.base_model.0.name").?);
    try std.testing.expectEqualStrings("TensorFold", parsed.file.str("general.base_model.0.organization").?);
    try std.testing.expectEqualStrings("22d8d538154e0e5b6f8dcb1fcc74a60a0798104c", parsed.file.str("general.base_model.0.version").?);
    try std.testing.expectEqualStrings("https://huggingface.co/TensorFold/Qwen3.8-27B-MLX-4bit", parsed.file.str("general.base_model.0.repo_url").?);
}

test "a vector written again keeps what the file said about itself" {
    const a = std.testing.allocator;
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const bytes = try glp.write(a, .{
        .base_model = "Qwen/Qwen3.8-27B",
        .publication = .{ .name = "a name", .author = "an author" },
        .layers = &layers,
    });
    defer a.free(bytes);
    var read = try t.readOk(bytes);
    defer read.deinit();
    const again = try glp.writeVector(a, read.vector);
    defer a.free(again);
    var reread = try t.readOk(again);
    defer reread.deinit();
    try std.testing.expectEqualStrings("a name", reread.vector.publication.name.?);
    try std.testing.expectEqualStrings("an author", reread.vector.publication.author.?);
}

test "a file that names no model of its own keeps the base model out of the header" {
    const a = std.testing.allocator;
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const bytes = try glp.write(a, .{ .layers = &layers });
    defer a.free(bytes);
    var parsed = try t.parseFile(a, bytes);
    defer parsed.deinit();
    try std.testing.expect(parsed.file.str("general.base_model.0.repo_url") == null);
    try std.testing.expectEqual(@as(u64, 1), parsed.file.num("controlvector.layer_count").?);
}

test "a file that names no other site names the site it is applied at" {
    const a = std.testing.allocator;
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const bytes = try glp.write(a, .{ .hook_point = glp.residual_site, .layers = &layers });
    defer a.free(bytes);
    var parsed = try t.parseFile(a, bytes);
    defer parsed.deinit();
    // glp.derived_at is the site the direction was captured at, not a time.
    try std.testing.expectEqualStrings("residual_stream_post_layer", parsed.file.str("glp.derived_at").?);
    var read = try t.readOk(bytes);
    defer read.deinit();
    try std.testing.expect(!read.vector.transferred);
}

fn readReasonWithBadKey(a: std.mem.Allocator, base_model: []const u8, bad_key: []const u8) ![]const u8 {
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const base_bytes = try glp.write(a, .{
        .base_model = base_model,
        .base_revision = "1111111111111111111111111111111111111111",
        .layers = &layers,
    });
    defer a.free(base_bytes);
    var parsed = try t.parseFile(a, base_bytes);
    defer parsed.deinit();
    var entries: std.ArrayList(gguf.Entry) = .empty;
    defer entries.deinit(a);
    var replaced = false;
    for (parsed.file.entries) |e| {
        if (std.mem.eql(u8, e.key, bad_key)) {
            try entries.append(a, .{ .key = bad_key, .value = .{ .u32v = 7 } });
            replaced = true;
        } else {
            try entries.append(a, e);
        }
    }
    if (!replaced) try entries.append(a, .{ .key = bad_key, .value = .{ .u32v = 7 } });
    var tensors: std.ArrayList(gguf.OutTensor) = .empty;
    defer tensors.deinit(a);
    for (parsed.file.tensors) |ten| {
        try tensors.append(a, .{ .name = ten.name, .dims = ten.dims, .kind = ten.kind, .data = parsed.file.bytesOf(ten).? });
    }
    const forged = try gguf.write(a, entries.items, tensors.items);
    defer a.free(forged);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var why: glp.Why = .{};
    if (glp.read(arena.allocator(), forged, &why)) |_| {
        return error.NotRefused;
    } else |err| {
        if (err != error.BadGlpVector) return err;
        return a.dupe(u8, why.text());
    }
}

test "non-string executable metadata keys are refused instead of skipped" {
    const a = std.testing.allocator;
    const keys = [_][]const u8{
        "glp.base_model",
        "general.base_model.0.repo_url",
        "glp.base_revision",
        "glp.hook_point",
        "glp.derived_at",
        "glp.layer_ids_zero_based",
    };
    for (keys) |bad_key| {
        for ([_][]const u8{ "Qwen/Qwen3.8-27B", "" }) |model| {
            const why = try readReasonWithBadKey(a, model, bad_key);
            defer a.free(why);
            try std.testing.expect(std.mem.indexOf(u8, why, bad_key) != null);
            try std.testing.expect(std.mem.indexOf(u8, why, "is not text") != null);
        }
    }
}

test "valid string revision still rejects a mismatched snapshot revision" {
    const a = std.testing.allocator;
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const bytes = try glp.write(a, .{
        .base_model = "Qwen/Qwen3.8-27B",
        .base_revision = "22d8d538154e0e5b6f8dcb1fcc74a60a0798104c",
        .layers = &layers,
    });
    defer a.free(bytes);
    var read = try t.readOk(bytes);
    defer read.deinit();
    var why: glp.Why = .{};
    try glp.checkRevision(read.vector, "Qwen/Qwen3.8-27B", "22d8d538154e", &why);
    try std.testing.expectError(error.BadGlpVector, glp.checkRevision(read.vector, "Qwen/Qwen3.8-27B", "0000000000000000000000000000000000000000", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "revision") != null);
}

fn readWithCustomEntries(a: std.mem.Allocator, extra: []const gguf.Entry, drop: []const []const u8, why: *glp.Why) !glp.Vector {
    const dir = try t.unitDir(a, 8, 0);
    defer a.free(dir);
    const layers = [_]glp.Layer{.{ .id = 10, .dir = dir }};
    const base_bytes = try glp.write(a, .{ .layers = &layers });
    defer a.free(base_bytes);
    var parsed = try t.parseFile(a, base_bytes);
    defer parsed.deinit();
    var entries: std.ArrayList(gguf.Entry) = .empty;
    defer entries.deinit(a);
    outer: for (parsed.file.entries) |e| {
        for (drop) |d| if (std.mem.eql(u8, e.key, d)) continue :outer;
        try entries.append(a, e);
    }
    try entries.appendSlice(a, extra);
    var tensors: std.ArrayList(gguf.OutTensor) = .empty;
    defer tensors.deinit(a);
    for (parsed.file.tensors) |ten| {
        try tensors.append(a, .{ .name = ten.name, .dims = ten.dims, .kind = ten.kind, .data = parsed.file.bytesOf(ten).? });
    }
    const forged = try gguf.write(a, entries.items, tensors.items);
    return glp.read(a, forged, why);
}

test "residual files merge canonical base identity and empty GLP fields fall back to canonical" {
    const a = std.testing.allocator;
    const rev = "ed40e7da625f594fc9c4990f5f66be24873c22d7";
    const drop_glp = [_][]const u8{ "glp.base_model", "glp.base_revision" };
    {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var why: glp.Why = .{};
        const v = try readWithCustomEntries(arena.allocator(), &.{
            .{ .key = "general.base_model.0.repo_url", .value = .{ .string = "https://huggingface.co/thinkingmachines/Inkling-2-Mini" } },
            .{ .key = "general.base_model.0.version", .value = .{ .string = rev } },
        }, &drop_glp, &why);
        try std.testing.expectEqualStrings("thinkingmachines/Inkling-2-Mini", v.base_model);
        try std.testing.expectEqualStrings(rev, v.base_revision);
        try std.testing.expectError(error.BadGlpVector, glp.checkPairedRevision(v, "0000000000000000000000000000000000000000", &why));
    }
    {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var why: glp.Why = .{};
        const v = try readWithCustomEntries(arena.allocator(), &.{
            .{ .key = "general.base_model.0.organization", .value = .{ .string = "thinkingmachines" } },
            .{ .key = "general.base_model.0.name", .value = .{ .string = "Inkling-2-Mini" } },
            .{ .key = "general.base_model.0.version", .value = .{ .string = rev } },
            .{ .key = "glp.base_model", .value = .{ .string = "" } },
            .{ .key = "glp.base_revision", .value = .{ .string = "" } },
        }, &drop_glp, &why);
        try std.testing.expectEqualStrings("thinkingmachines/Inkling-2-Mini", v.base_model);
        try std.testing.expectEqualStrings(rev, v.base_revision);
    }
}

test "residual files refuse conflicting, over-counted, wrong-typed, or duplicate identity keys" {
    const a = std.testing.allocator;
    const rev = "ed40e7da625f594fc9c4990f5f66be24873c22d7";
    const drop_glp = [_][]const u8{ "glp.base_model", "glp.base_revision" };
    const cases = [_]struct { extra: []const gguf.Entry, drop: []const []const u8 }{
        .{
            .extra = &.{
                .{ .key = "general.base_model.0.repo_url", .value = .{ .string = "https://huggingface.co/thinkingmachines/Inkling-2-Mini" } },
                .{ .key = "glp.base_model", .value = .{ .string = "Qwen/Qwen3.8-27B" } },
            },
            .drop = &drop_glp,
        },
        .{
            .extra = &.{
                .{ .key = "general.base_model.0.version", .value = .{ .string = rev } },
                .{ .key = "glp.base_revision", .value = .{ .string = "1111111111111111111111111111111111111111" } },
            },
            .drop = &drop_glp,
        },
        .{
            .extra = &.{
                .{ .key = "general.base_model.count", .value = .{ .u32v = 2 } },
            },
            .drop = &drop_glp,
        },
        .{
            .extra = &.{
                .{ .key = "general.base_model.count", .value = .{ .u32v = 0 } },
                .{ .key = "general.base_model.0.name", .value = .{ .string = "Inkling-2-Mini" } },
            },
            .drop = &drop_glp,
        },
        .{
            .extra = &.{
                .{ .key = "general.base_model.0.version", .value = .{ .u32v = 7 } },
            },
            .drop = &drop_glp,
        },
        .{
            .extra = &.{
                .{ .key = "glp.base_revision", .value = .{ .string = rev } },
                .{ .key = "glp.base_revision", .value = .{ .u32v = 7 } },
            },
            .drop = &drop_glp,
        },
        .{
            .extra = &.{
                .{ .key = "glp.base_revision", .value = .{ .string = rev } },
                .{ .key = "glp.base_revision", .value = .{ .string = "1111111111111111111111111111111111111111" } },
            },
            .drop = &drop_glp,
        },
    };
    for (cases) |c| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var why: glp.Why = .{};
        try std.testing.expectError(error.BadGlpVector, readWithCustomEntries(arena.allocator(), c.extra, c.drop, &why));
    }
}
