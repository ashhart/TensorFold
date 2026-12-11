//! A folder read for admission: synthetic one-layer shards on disk, the refusals' sentences, and a local pack.
const std = @import("std");
const st = @import("../../core/safetensors.zig");
const fixture = @import("../../core/checkpoint_fixture.zig");
const cfg = @import("config.zig");
const map = @import("map.zig");
const pack = @import("pack.zig");
const fx = @import("fixtures.zig");

const t = std.testing;

/// The fixture config cut to one dense layer, one head and 64 tokens: the fixed GLM-5.3 widths in about 15 MB.
fn smallConfig(a: std.mem.Allocator) ![]u8 {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, fx.config, .{});
    var o = parsed.value.object;
    try o.put(a, "num_hidden_layers", .{ .integer = 1 });
    try o.put(a, "first_k_dense_replace", .{ .integer = 1 });
    try o.put(a, "num_attention_heads", .{ .integer = 1 });
    try o.put(a, "intermediate_size", .{ .integer = 64 });
    try o.put(a, "vocab_size", .{ .integer = 64 });
    var kinds: std.json.Array = .init(a);
    try kinds.append(.{ .string = "full" });
    try o.put(a, "indexer_types", .{ .array = kinds });
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = o }, .{});
}

/// Collects the map's tensors as zero-filled fixture entries at the family's width.
const Writer = struct {
    a: std.mem.Allocator,
    zeros: []const u8,
    entries: std.ArrayList(fixture.Entry) = .empty,

    fn add(w: *Writer, name: []const u8, comptime suffix: []const u8, dtype: []const u8, size: usize, dims: []const usize) !void {
        var bytes = size;
        for (dims) |d| bytes *= d;
        try w.entries.append(w.a, .{ .name = try std.fmt.allocPrint(w.a, "{s}" ++ suffix, .{name}), .dtype = dtype, .shape = try w.a.dupe(usize, dims), .bytes = w.zeros[0..bytes] });
    }

    pub fn affine(w: *Writer, module: []const u8, want: map.Want) !void {
        const d = try @import("../../core/quant/mlx_affine.zig").dims(want, cfg.bits, cfg.group);
        try w.add(module, ".weight", "U32", 4, d.words[0..d.rank]);
        try w.add(module, ".scales", "BF16", 2, d.tables[0..d.rank]);
        try w.add(module, ".biases", "BF16", 2, d.tables[0..d.rank]);
    }

    pub fn plain(w: *Writer, name: []const u8, dtypes: []const st.DType, dims: []const usize) !void {
        try w.add(name, "", if (dtypes[0] == .f32) "F32" else "BF16", dtypes[0].size(), dims);
    }
};

const Folder = struct {
    tmp: std.testing.TmpDir,
    dir: []const u8,
    entries: []const fixture.Entry,
};

/// A folder holding the small config and its tensors over two shards, split at `cut`.
fn folder(a: std.mem.Allocator, cut: usize) !Folder {
    const json = try smallConfig(a);
    const c = try cfg.parse(a, json);
    var w: Writer = .{ .a = a, .zeros = try a.alloc(u8, 8 << 20) };
    @memset(@constCast(w.zeros), 0);
    try map.all(&c, &w, false);
    var tmp = t.tmpDir(.{});
    errdefer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = json });
    try fixture.write(a, t.io, tmp.dir, "model-00001-of-00002.safetensors", w.entries.items[0..cut]);
    try fixture.write(a, t.io, tmp.dir, "model-00002-of-00002.safetensors", w.entries.items[cut..]);
    return .{ .tmp = tmp, .dir = try tmp.dir.realPathFileAlloc(t.io, ".", a), .entries = w.entries.items };
}

test "glm_ax: a folder's shards are read by header and admitted; drafts on without the head is refused by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try folder(a, 20);
    defer f.tmp.cleanup();
    var p = try pack.open(t.allocator, t.io, f.dir, .{ .drafts = false });
    defer p.deinit();
    try p.admit(.{ .drafts = false });
    try t.expectEqual(@as(usize, 2), p.files);
    try t.expectEqual(f.entries.len, p.report.expected);
    try t.expectEqual(f.entries.len, p.entries.count());
    var bytes: u64 = 0;
    for (f.entries) |e| bytes += e.bytes.len;
    try t.expectEqual(bytes, p.report.bytes);
    try t.expectEqual(@as(u32, 0), p.config.mtp);
    var drafted = try pack.open(t.allocator, t.io, f.dir, .{});
    defer drafted.deinit();
    try t.expectError(error.GlmMtpHeadMissing, drafted.admit(.{}));
    const said = try pack.sentence(a, "pack", error.GlmMtpHeadMissing, &drafted.report);
    try t.expectEqualStrings("drafts are on but pack has no GLM-5.3 MTP head under mtp.* names: serve it with --no-drafts, or the folder that holds the head", said);
}

test "glm_ax: a tensor in two shards, a shard cut short and another width in config.json are refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try folder(a, 20);
    defer f.tmp.cleanup();
    try fixture.write(a, t.io, f.tmp.dir, "model-00003-of-00002.safetensors", f.entries[0..1]);
    try t.expectError(error.DuplicateGlmTensor, pack.open(t.allocator, t.io, f.dir, .{}));
    try fixture.write(a, t.io, f.tmp.dir, "model-00003-of-00002.safetensors", &.{.{ .name = "model.layers.0.self_attn.kv_b_proj.weight", .shape = &.{4}, .bytes = "abcd" }});
    var extra = try pack.open(t.allocator, t.io, f.dir, .{ .drafts = false });
    defer extra.deinit();
    try t.expectError(error.UnknownGlmTensor, extra.admit(.{ .drafts = false }));
    const said = try pack.sentence(a, "pack", error.UnknownGlmTensor, &extra.report);
    try t.expectEqualStrings("pack holds a tensor GLM-5.3's weight map does not name: model.layers.0.self_attn.kv_b_proj.weight", said);
    const whole = try fixture.image(a, f.entries[0..1]);
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "model-00003-of-00002.safetensors", .data = whole[0 .. whole.len - 1] });
    try t.expect(std.meta.isError(pack.open(t.allocator, t.io, f.dir, .{})));
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = try fx.edit(a, fx.config, "\"bits\": 4", "\"bits\": 8") });
    try t.expectError(error.UnsupportedGlmQuantization, pack.open(t.allocator, t.io, f.dir, .{}));
}

test "glm_ax: each refusal's sentence names the folder, the width and the tensors behind it" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const only = "GLM-5.3 on MLX weights is read at 4 bits in groups of 64 (mlx-q4g64) and nothing else";
    var r: map.Report = .{};
    try r.width.append(a, "lm_head (8-bit, groups of 64)");
    try r.width.append(a, "model.embed_tokens (8-bit, groups of 64)");
    try r.missing.append(a, "model.norm.weight");
    try r.wrong.append(a, "model.layers.0.self_attn.q_b_proj");
    try t.expectEqualStrings("pack stores lm_head (8-bit, groups of 64) and 1 more: " ++ only, try pack.sentence(a, "pack", error.UnsupportedGlmQuantization, &r));
    try t.expectEqualStrings("pack's config.json names another width: " ++ only, try pack.sentence(a, "pack", error.UnsupportedGlmQuantization, null));
    try t.expectEqualStrings("pack's config.json has no MLX affine quantization block: " ++ only, try pack.sentence(a, "pack", error.NotMlxAffine, null));
    try t.expectEqualStrings("pack has no tensor model.norm.weight", try pack.sentence(a, "pack", error.MissingGlmTensor, &r));
    try t.expectEqualStrings("pack holds model.layers.0.self_attn.q_b_proj in a dtype or shape GLM-5.3's config does not give", try pack.sentence(a, "pack", error.UnexpectedGlmTensor, &r));
    try t.expectEqualStrings("pack is not a glm_moe_dsa checkpoint", try pack.sentence(a, "pack", error.NotGlmMoeDsa, null));
    try t.expectEqualStrings("pack's config.json is not GLM-5.3's shape (UnsupportedGlmShape)", try pack.sentence(a, "pack", error.UnsupportedGlmShape, null));
    try t.expectEqualStrings("the native GLM-5.3 (MLX affine) engine cannot load pack (NoSafetensors)", try pack.sentence(a, "pack", error.NoSafetensors, null));
}

test "glm_ax: a local pack's headers pass the map, with its MTP head (TF_GLM_AX_PACK)" {
    const dir = std.mem.span(std.c.getenv("TF_GLM_AX_PACK") orelse return error.SkipZigTest);
    if (std.mem.trim(u8, dir, " \t\r\n").len == 0) return error.SkipZigTest;
    var p = try pack.open(t.allocator, t.io, dir, .{});
    defer p.deinit();
    try p.admit(.{});
    try t.expect(p.report.head);
    try t.expectEqual(@as(u32, 1), p.config.mtp);
    try t.expectEqual(@as(usize, fx.tensors), p.report.expected);
    try t.expectEqual(@as(u64, fx.bytes), p.report.bytes);
    std.debug.print("glm_ax local pack: {d} shards, {d} tensors, {d} bytes, MTP head present\n", .{ p.files, p.report.expected, p.report.bytes });
}
