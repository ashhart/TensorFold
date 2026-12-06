//! Complete supplied-header placement, profile selection and named corrupt-input controls without a GPU.
const std = @import("std");
const plan = @import("src/families/gemma4/exlr8_plan.zig");
const inputs = @import("gemma4_exlr8_inputs");
const profiles = [_][]const u8{ "bit217", "bit245", "bit309" };
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    headers: std.json.Value,
    manifest: std.json.Value,
    fn read(a: std.mem.Allocator, name: []const u8) !std.json.Value {
        const path = try std.fs.path.join(a, &.{ inputs.dir, name });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(2 << 20));
        return std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    }
    fn open(profile: []const u8) !Fixture {
        if (inputs.dir.len == 0) return error.SkipZigTest;
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const headers = try read(a, "g4e4b-headers.json");
        const manifest = try read(a, try std.fmt.allocPrint(a, "g4e4b-exlr8-manifest-{s}.json", .{profile}));
        return .{ .arena = arena, .headers = headers, .manifest = manifest };
    }
    fn inspect(f: *Fixture, profile: []const u8, why: *plan.Problem) !plan.Plan {
        return plan.inspect(f.arena.allocator(), f.headers, f.manifest, profile, why);
    }
};
test "Gemma EXLR8 all three profiles place every stored component and plain tensor" {
    for (profiles) |profile| {
        var f = try Fixture.open(profile);
        defer f.arena.deinit();
        var why: plan.Problem = .{};
        const p = f.inspect(profile, &why) catch |e| {
            std.debug.print("{s}\n", .{why.text()});
            return e;
        };
        try std.testing.expectEqual(@as(usize, 4248), p.physical);
        try std.testing.expectEqual(@as(usize, 548), p.matrices);
        var selected: usize = 0;
        var unbound: usize = 0;
        for (p.entries) |entry| {
            if (entry.role == .audio or entry.role == .vision) unbound += 1 else if (entry.selected) selected += 1;
        }
        try std.testing.expectEqual(@as(usize, 1411), unbound);
        try std.testing.expectEqual(@as(usize, 719), selected);
        const q = p.find("language_model.model.layers.0.self_attn.q_proj.weight").?;
        const down = p.find("language_model.model.layers.0.mlp.down_proj.weight").?;
        try std.testing.expectEqual(@as(u8, if (std.mem.eql(u8, profile, "bit309")) 3 else 2), q.width);
        try std.testing.expectEqual(@as(u8, if (std.mem.eql(u8, profile, "bit217")) 2 else 3), down.width);
        const table = p.find("language_model.model.embed_tokens_per_layer.weight").?;
        try std.testing.expectEqual(plan.Format.row_trellis, table.format);
        try std.testing.expectEqualSlices(usize, &.{ 262144, 10752 }, table.shape);
        try std.testing.expectEqual(plan.Format.bf16, p.find("language_model.model.layers.24.self_attn.k_proj.weight").?.format);
        try std.testing.expectEqual(plan.Format.bf16, p.find("language_model.model.layers.0.per_layer_input_gate.weight").?.format);
    }
}
test "Gemma EXLR8 selected file walk excludes only the documented unbound towers" {
    var f = try Fixture.open("bit217");
    defer f.arena.deinit();
    var kept: std.json.ObjectMap = .{};
    var count: usize = 0;
    for (f.headers.object.keys(), f.headers.object.values()) |file, header| if (plan.openFile(file)) {
        try kept.put(f.arena.allocator(), file, header);
        count += 1;
    };
    try std.testing.expectEqual(@as(usize, 44), count);
    f.headers = .{ .object = kept };
    var why: plan.Problem = .{};
    const p = try f.inspect("bit217", &why);
    try std.testing.expectEqual(@as(usize, 2837), p.physical);
    try std.testing.expectEqual(@as(usize, 548), p.matrices);
}
test "Gemma EXLR8 wrong profile book width and missing row components are refused by name" {
    var f = try Fixture.open("bit217");
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    try std.testing.expectError(error.GemmaExlr8Profile, f.inspect("unknown", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "unknown") != null);
    const h = f.headers.object.getPtr("dense/exlr8-dense-000.safetensors").?;
    const book = h.object.getPtr("__metadata__").?.object.getPtr("codebooks").?;
    const old = book.*;
    book.* = .{ .string = "mcg" };
    try std.testing.expectError(error.GemmaExlr8Book, f.inspect("bit217", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense-000") != null);
    book.* = old;
    const width = f.manifest.object.getPtr("dense").?.object.getPtr("0").?.object.getPtr("mlp.down_proj").?;
    width.* = .{ .integer = 4 };
    try std.testing.expectError(error.GemmaExlr8Width, f.inspect("bit217", &why));
    width.* = .{ .integer = 3 };
    try std.testing.expectError(error.GemmaExlr8Width, f.inspect("bit217", &why));
    width.* = .{ .integer = 2 };
    const ple = f.headers.object.getPtr("dense/exlr8-extra-ple.safetensors").?;
    try std.testing.expect(ple.object.swapRemove("model.language_model.embed_tokens_per_layer.suh"));
    try std.testing.expectError(error.GemmaExlr8MissingTensor, f.inspect("bit217", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "embed_tokens_per_layer.suh") != null);
}
test "Gemma EXLR8 missing BF16 record and wrong plain shapes never become affine weights" {
    var f = try Fixture.open("bit245");
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    const h = f.headers.object.getPtr("dense/exlr8-dense-000.safetensors").?;
    const rec = h.object.get("per_layer_input_gate.record").?;
    try std.testing.expect(h.object.swapRemove("per_layer_input_gate.record"));
    try std.testing.expectError(error.GemmaExlr8Tensor, f.inspect("bit245", &why));
    try h.object.put(f.arena.allocator(), "per_layer_input_gate.record", rec);
    const shape = h.object.getPtr("input_layernorm.weight").?.object.getPtr("shape").?;
    shape.array.items[0] = .{ .integer = 2559 };
    try std.testing.expectError(error.GemmaExlr8Shape, f.inspect("bit245", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "input_layernorm.weight") != null);
}
