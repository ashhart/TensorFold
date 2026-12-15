const std = @import("std");
const t = std.testing;
const core = @import("core");
const cfg = @import("config.zig");
const fixture = @import("reader_fixture.zig");
const P = @import("metal_plan_test.zig").P;
const H = @import("native_host.zig").Host(P, core.api, core.lanes);
const lazy = @import("ple_lazy_rows.zig");
const lazy_maps = @import("core").safetensors.File.Lazy.supported;

test "Qwen4 PLE SSD: accepted native option reaches checkpoint and joins sixteen real readers" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var doc = try std.json.parseFromSliceLeaky(std.json.Value, a, @import("device_fixture.zig").config, .{});
    try doc.object.put(a, "model_type", .{ .string = "qwen4_moe" });
    for ([_][]const u8{ "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size" }, [_]i64{ 256, 8, 512, 512 }) |key, value| try doc.object.put(a, key, .{ .integer = value });
    try doc.object.put(a, "norm_topk_prob", .{ .bool = true });
    try doc.object.put(a, "heads_per_ngram", .{ .integer = 4 });
    try doc.object.put(a, "ple_embed_dim", .{ .integer = 32 });
    const text = try std.json.Stringify.valueAlloc(a, doc, .{});
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, text, &problem);
    defer c.deinit();
    P.available = 1 << 30;
    for ([_]@import("weights.zig").PackedPle{ .scaled_fp8, .bf16 }) |ple| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        const items = try fixture.collectLayout(a, &c, .causal, ple, .tfp6);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try fixture.image(a, items, null) });
        const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        const o: core.api.Open = .{ .dir = path, .model_type = "qwen4_moe", .context = 64, .lanes = 8, .lanes_fixed = true, .prompt_cache_gib = 0, .ple_on_ssd = true };
        try t.expect(o.fsrRefusal("metal") == null);
        try t.expect(@import("native_host.zig").refusalFor(o, .metal) == null);
        try expectAliasAdmitted(o, "qwen4_moe_text", &problem);
        if (!lazy_maps) {
            try t.expectError(error.UnsupportedQwen4, H.open(t.allocator, t.io, o, &problem));
            try t.expect(std.mem.startsWith(u8, problem.name(), "--ple-on-ssd:"));
            continue;
        }
        const opened = try H.open(t.allocator, t.io, o, &problem);
        defer opened.close(opened.ctx);
        const h: *H = @ptrCast(@alignCast(opened.ctx));
        const e = h.e.?;
        try t.expect(e.reader.lazy and e.reader.checkpoint.isLazy());
        const table = "model.layers.0.ple.ple_embedding.ngram_embedding";
        const shard = e.reader.header.get(table ++ ".shard_0.weight").?;
        const table_rows = shard.shape[0] * c.ngram_parts;
        var ids: [520]usize = undefined;
        for (&ids, 0..) |*id, i| id.* = (i * 7) % table_rows;
        var serial: [520 * 4]u16 = undefined;
        var batch: [520 * 4]u16 = undefined;
        for (ids, 0..) |id, i| try e.weights.lookup(table, id, serial[i * 4 ..][0..4], &problem);
        for ([_]usize{ 504, 512, 520 }) |reads| {
            lazy.testing.workers = 0;
            try e.weights.lookupPleBatch(table, ids[0..reads], reads / 8, 8, 4, batch[0 .. reads * 4], &problem);
            try t.expectEqualSlices(u16, serial[0 .. reads * 4], batch[0 .. reads * 4]);
            try t.expectEqual(@as(usize, if (reads < 512) 0 else 16), lazy.testing.workers);
            if (reads >= 512) {
                try t.expectEqual(@as(usize, 15), lazy.testing.spawned);
                try t.expectEqual(lazy.testing.spawned, lazy.testing.joined);
            }
        }
        ids[37] = table_rows;
        try t.expectError(error.Qwen4LookupShape, e.weights.lookupPleBatch(table, &ids, ids.len / 8, 8, 4, &batch, &problem));
        try t.expectEqual(@as(usize, 15), lazy.testing.joined);
        var row: [4]u16 = undefined;
        try t.expectError(error.Qwen4LookupShape, e.weights.lookup(table, table_rows, &row, &problem));
        ids[37] = 0;
        try e.weights.lookupPleBatch(table, &ids, ids.len / 8, 8, 4, &batch, &problem);
        for (e.reader.checkpoint.files.items) |file| for (file.lazy.?.views.keys()) |name| {
            try t.expect(!std.mem.startsWith(u8, name, table ++ ".shard_"));
        };
        if (ple == .bf16) {
            e.reader.checkpoint.unmapLazy(0);
            try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "" });
            try t.expectError(error.Qwen4MoeTableShardShape, e.weights.lookup(table, 0, &row, &problem));
            try t.expectError(error.Qwen4MoeTableShardShape, e.weights.lookupPleBatch(table, &ids, ids.len / 8, 8, 4, &batch, &problem));
            try t.expectEqual(@as(usize, 15), lazy.testing.joined);
        }
    }
}

test "Qwen4 PLE SSD: dense native default and explicit option plus unsupported formats" {
    const f = try @import("device_fixture.zig").Fixture.open(t.allocator, t.io);
    defer f.close();
    P.available = 1 << 30;
    var problem: cfg.Problem = .{};
    for ([_]bool{ false, true }) |enabled| {
        const o: core.api.Open = .{ .dir = f.path, .model_type = "qwen4", .context = 64, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0, .ple_on_ssd = enabled };
        try t.expect(o.fsrRefusal("metal") == null);
        if (enabled) try t.expect(@import("native_host.zig").refusalFor(o, .cuda) != null);
        if (enabled) try expectAliasAdmitted(o, "qwen4_text", &problem);
        if (enabled and !lazy_maps) {
            try t.expectError(error.UnsupportedQwen4, H.open(t.allocator, t.io, o, &problem));
            try t.expect(std.mem.startsWith(u8, problem.name(), "--ple-on-ssd:"));
            continue;
        }
        const opened = try H.open(t.allocator, t.io, o, &problem);
        defer opened.close(opened.ctx);
        const h: *H = @ptrCast(@alignCast(opened.ctx));
        try t.expectEqual(enabled or try @import("reader.zig").Reader.lazyMaps(), h.e.?.reader.lazy);
    }
    var c = try cfg.parse(t.allocator, @import("device_fixture.zig").config, &problem);
    defer c.deinit();
    c.quant.mode = .exl3;
    try t.expectError(error.UnsupportedQwen4, @import("reader.zig").Reader.openLayoutSsd(t.allocator, t.io, f.path, &c, .safetensors, true, &problem));
    try t.expect(std.mem.startsWith(u8, problem.name(), "--ple-on-ssd:"));
    c.quant.mode = .bf16;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "dense", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "dense/exlr8-vocab.safetensors", .data = "" });
    const path = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(path);
    try t.expectError(error.UnsupportedQwen4, @import("reader.zig").Reader.openLayoutSsd(t.allocator, t.io, path, &c, .safetensors, true, &problem));
    try t.expect(std.mem.startsWith(u8, problem.name(), "--ple-on-ssd:"));
}

/// A text-only alias passes its base name's option guards and, without lazy maps, gets the same named refusal.
fn expectAliasAdmitted(base: core.api.Open, alias: []const u8, problem: *cfg.Problem) !void {
    var o = base;
    o.model_type = alias;
    try t.expect(o.fsrRefusal("metal") == null);
    try t.expect(@import("native_host.zig").refusalFor(o, .metal) == null);
    try t.expect(@import("native_host.zig").refusalFor(o, .cuda) != null);
    o.speed_up = "pair";
    try t.expect(o.fsrRefusal("metal") != null);
    if (lazy_maps) return;
    o.speed_up = null;
    try t.expectError(error.UnsupportedQwen4, H.open(t.allocator, t.io, o, problem));
    try t.expect(std.mem.startsWith(u8, problem.name(), "--ple-on-ssd:"));
}
