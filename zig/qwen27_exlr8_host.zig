//! Real-header placement and strict EXLR8-only routing checks; all payload tests use synthetic data.
const std = @import("std");
const plan = @import("src/families/qwen_shared/exlr8_plan.zig");
const inputs = @import("qwen27_exlr8_inputs");
const a = std.testing.allocator;
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    headers: std.json.Value,
    manifest: std.json.Value,
    fn open() !Fixture {
        if (inputs.headers.len == 0 or inputs.manifest.len == 0) return error.SkipZigTest;
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const alloc = arena.allocator();
        const h = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.headers, alloc, .limited(8 << 20));
        const m = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.manifest, alloc, .limited(1 << 20));
        const headers = try std.json.parseFromSliceLeaky(std.json.Value, alloc, h, .{});
        const manifest = try std.json.parseFromSliceLeaky(std.json.Value, alloc, m, .{});
        return .{ .arena = arena, .headers = headers, .manifest = manifest };
    }
    fn inspect(f: *Fixture, why: *plan.Problem) !plan.Plan {
        return plan.inspect(f.arena.allocator(), f.headers, f.manifest, "bit235", why);
    }
};
test "qwen27 EXLR8 real headers: every physical tensor and all400 selections have a family slot" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    const p = f.inspect(&why) catch |e| {
        std.debug.print("{s}\n", .{why.text()});
        return e;
    };
    try std.testing.expectEqual(@as(usize, 400), p.matrices);
    try std.testing.expectEqual(@as(usize, 2799), p.physical);
    try std.testing.expectEqual(@as(usize, 1199), p.entries.len);
    try std.testing.expectEqualSlices(usize, &.{ 248320, 5120 }, p.find("model.embed_tokens.weight").?.shape);
    try std.testing.expectEqual(@as(u8, 2), p.find("model.layers.0.linear_attn.in_proj_qkv.weight").?.width);
    try std.testing.expectEqualSlices(usize, &.{ 5120, 10240 }, p.find("mtp.fc.weight").?.shape);
}
test "qwen27 EXLR8 real headers: wrong book and wrong width refuse with the selected tensor named" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    const h = f.headers.object.getPtr("dense/exlr8-dense-000.safetensors").?;
    const meta = h.object.getPtr("__metadata__").?;
    const book = meta.object.getPtr("codebooks").?;
    const old = book.*;
    book.* = .{ .string = "mcg 0xCBAC1FED, E4M3 rounding" };
    try std.testing.expectError(error.QwenExlr8Book, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense-000") != null);
    book.* = old;
    const layer = f.manifest.object.getPtr("dense").?.object.getPtr("0").?;
    const width = layer.object.getPtr("linear_attn.in_proj_qkv").?;
    width.* = .{ .integer = 3 };
    try std.testing.expectError(error.QwenExlr8Width, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "in_proj_qkv") != null);
}
test "qwen27 EXLR8 real headers: unknown profile, unknown tensor and wrong shape refuse before a device exists" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, plan.inspect(f.arena.allocator(), f.headers, f.manifest, "unknown", &why));
    const h = f.headers.object.getPtr("dense/exlr8-dense-000.safetensors").?;
    const t = h.object.getPtr("input_layernorm.weight").?;
    const shape = t.object.getPtr("shape").?;
    shape.array.items[0] = .{ .integer = 5119 };
    try std.testing.expectError(error.QwenExlr8Shape, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "input_layernorm.weight") != null);
    shape.array.items[0] = .{ .integer = 5120 };
    try h.object.put(f.arena.allocator(), "unexpected.weight", t.*);
    try std.testing.expectError(error.QwenExlr8UnknownTensor, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "unexpected.weight") != null);
}
const reader = @import("src/families/qwen_shared/exlr8_reader.zig");
const R = reader.Reader(@import("src/core/exlr8.zig"));
test "qwen27 EXLR8: legacy checkpoint formats never enter manifest-only refusal gates" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    for ([_][]const u8{ "BF16", "NVFP4", "TFQ3", "MLX-4bit", "EXL3-3.00bpw", "EXL3-4.00bpw", "Q4_K_M", "exlr8-v1" }) |kind| {
        const text = try std.fmt.allocPrint(a, "{{\"quantization_config\":{{\"quant_method\":\"{s}\"}}}}", .{kind});
        defer a.free(text);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
        var why: plan.Problem = .{};
        try std.testing.expect(try R.open(a, std.testing.io, root, "unknown", &why) == null);
        try std.testing.expectEqual(@as(usize, 0), why.len);
    }
}
test "qwen27 EXLR8: release sha256sum filenames and FORMAT sizes verify the original stored file" {
    var why: plan.Problem = .{};
    const digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    try reader.verifyHash(digest ++ "  dense/a.safetensors\n", "dense/a.safetensors", "abc", &why);
    try reader.verifyHash(digest ++ " 3", "dense/a.safetensors", "abc", &why);
    try std.testing.expectError(error.QwenExlr8Hash, reader.verifyHash(digest ++ " dense/b.safetensors", "dense/a.safetensors", "abc", &why));
    try std.testing.expectError(error.QwenExlr8Hash, reader.verifyHash(digest ++ " 3", "dense/a.safetensors", "abd", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense/a.safetensors") != null);
}

test "qwen27 EXLR8 real headers: missing selected matrix and missing plain tensor are refused by name" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    const h = f.headers.object.getPtr("dense/exlr8-dense-000.safetensors").?;
    const removed = h.object.fetchSwapRemove("input_layernorm.weight").?;
    try std.testing.expectError(error.QwenExlr8MissingTensor, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "input_layernorm.weight") != null);
    try h.object.put(f.arena.allocator(), removed.key, removed.value);
    _ = h.object.swapRemove("linear_attn.in_proj_qkv.k2.record");
    try std.testing.expectError(error.QwenExlr8MissingTensor, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "in_proj_qkv.k2.record") != null);
}

test "qwen27 EXLR8 real config: native dense geometry and layer pattern accept the supplied release" {
    if (inputs.config.len == 0) return error.SkipZigTest;
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.config, a, .limited(1 << 20));
    defer a.free(text);
    const c = try @import("src/families/qwen27/config.zig").parse(a, text, null);
    try std.testing.expectEqual(@as(usize, 5120), c.hidden);
    try std.testing.expectEqual(@as(usize, 17408), c.intermediate);
    try std.testing.expectEqual(@as(usize, 248320), c.vocab);
    try std.testing.expectEqual(@as(usize, 24), c.heads);
    try std.testing.expectEqual(@as(usize, 16), c.k_heads);
    try std.testing.expectEqual(@as(usize, 48), c.v_heads);
    for (0..64) |id| try std.testing.expectEqual((id + 1) % 4 == 0, c.kind(id) == .attention);
}

test "qwen27 EXLR8: legacy manifests bypass new gates and an unknown v4 profile is named before weight allocation" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(std.testing.io, "manifests");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-home.json", .data = "{\"format\":\"exlr8-manifest\",\"name\":\"home\"}" });
    try std.testing.expect(!try R.probe(a, std.testing.io, root));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-future.json", .data = "{\"format\":\"exlr8-v4-manifest\",\"name\":\"future\",\"layers\":{},\"dense\":{}}" });
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, R.open(a, std.testing.io, root, "bit235", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "future") != null);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-bit235.json", .data = "{\"format\":\"exlr8-v4-manifest\",\"name\":\"bit235\",\"layers\":{},\"dense\":{}}" });
    try std.testing.expect(try R.probe(a, std.testing.io, root));
}

test "qwen27 EXLR8: unknown safetensors manifest profiles are named before weight allocation" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(std.testing.io, "manifests");
    const header = "{\"__metadata__\":{\"format\":\"exlr8-v4-manifest\",\"name\":\"future-st\"}}";
    var bytes: [8 + header.len]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..], header);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-future-st.safetensors", .data = &bytes });
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, R.open(a, std.testing.io, root, "bit235", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "future-st") != null);
}
