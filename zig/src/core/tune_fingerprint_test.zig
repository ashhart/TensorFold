//! Host tests tying a recipe's checkpoint id to content: weights, nested or hidden shards, links, tokenizer, template.
const std = @import("std");
const fingerprint = @import("tune_fingerprint.zig");
const recipe = @import("tune_recipe.zig");
const names = @import("checkpoint_names.zig");
const target: @import("tune_registry.zig").Target = .{ .backend = .cuda, .sm = 120, .model_type = "qwen3_5" };

const a = std.testing.allocator;
const io = std.testing.io;

fn idOf(dir: []const u8) ![64]u8 {
    const got = try fingerprint.modelIdentityCached(a, io, dir, null);
    a.free(got.format);
    return got.id;
}

const Fixture = struct {
    tmp: std.testing.TmpDir,
    dir: []const u8,

    fn init() !Fixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.createDirPath(io, "ckpt/shards");
        try tmp.dir.createDirPath(io, "blobs");
        const files = [_][2][]const u8{
            .{ "ckpt/config.json", "{\"model_type\":\"qwen3_5\",\"torch_dtype\":\"bfloat16\"}" },
            .{ "ckpt/model.safetensors.index.json", "{\"weight_map\":{\"w\":\"shards/m.safetensors\"}}" },
            .{ "ckpt/shards/m.safetensors", "weights-AAAA" },
            .{ "ckpt/tokenizer.json", "{\"model\":{\"vocab\":{\"a\":0}}}" },
            .{ "ckpt/tokenizer_config.json", "{\"chat_template\":\"{{ messages }}\"}" },
            .{ "ckpt/chat_template.jinja", "{% for m in messages %}{{ m.content }}{% endfor %}" },
            .{ "blobs/0123", "linked-BBBB" },
        };
        for (files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f[0], .data = f[1] });
        try tmp.dir.symLink(io, "../blobs/0123", "ckpt/model-extra.safetensors", .{});
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(root);
        return .{ .tmp = tmp, .dir = try std.fs.path.join(a, &.{ root, "ckpt" }) };
    }

    fn deinit(f: *Fixture) void {
        a.free(f.dir);
        f.tmp.cleanup();
    }

    fn write(f: *Fixture, path: []const u8, data: []const u8) !void {
        try f.tmp.dir.writeFile(io, .{ .sub_path = path, .data = data });
    }
};

test "tune fingerprint: a same-size swap of weight bytes, nested or behind a symlink, changes the checkpoint id" {
    var f = try Fixture.init();
    defer f.deinit();
    const base = try idOf(f.dir);
    try std.testing.expectEqualStrings(&base, &try idOf(f.dir));

    try f.write("ckpt/shards/m.safetensors", "weights-AAAB");
    const nested = try idOf(f.dir);
    try std.testing.expect(!std.mem.eql(u8, &base, &nested));
    try f.write("ckpt/shards/m.safetensors", "weights-AAAA");
    try std.testing.expectEqualStrings(&base, &try idOf(f.dir));

    try f.write("blobs/0123", "linked-BBBC");
    const linked = try idOf(f.dir);
    try std.testing.expect(!std.mem.eql(u8, &base, &linked));
    try f.write("blobs/0123", "linked-BBBB");
    try std.testing.expectEqualStrings(&base, &try idOf(f.dir));
}

test "tune fingerprint: the tokenizer, its config and the chat template each bind the checkpoint id" {
    var f = try Fixture.init();
    defer f.deinit();
    const base = try idOf(f.dir);
    const edits = [_][3][]const u8{
        .{ "ckpt/tokenizer.json", "{\"model\":{\"vocab\":{\"b\":0}}}", "{\"model\":{\"vocab\":{\"a\":0}}}" },
        .{ "ckpt/tokenizer_config.json", "{\"chat_template\":\"{{ m }}\"}", "{\"chat_template\":\"{{ messages }}\"}" },
        .{ "ckpt/chat_template.jinja", "{{ m.role }}", "{% for m in messages %}{{ m.content }}{% endfor %}" },
    };
    for (edits) |e| {
        try f.write(e[0], e[1]);
        try std.testing.expect(!std.mem.eql(u8, &base, &try idOf(f.dir)));
        try f.write(e[0], e[2]);
        try std.testing.expectEqualStrings(&base, &try idOf(f.dir));
    }
    // a renamed file is another checkpoint; hidden hub bookkeeping is not part of it
    try f.tmp.dir.rename("ckpt/chat_template.jinja", f.tmp.dir, "ckpt/template.jinja", io);
    try std.testing.expect(!std.mem.eql(u8, &base, &try idOf(f.dir)));
    try f.tmp.dir.rename("ckpt/template.jinja", f.tmp.dir, "ckpt/chat_template.jinja", io);
    try f.tmp.dir.createDirPath(io, "ckpt/.cache/huggingface");
    try f.write("ckpt/.cache/huggingface/download.lock", "x");
    try std.testing.expectEqualStrings(&base, &try idOf(f.dir));
}

fn hiddenShardRecipe(model_id: []const u8, fingerprint_id: *[64]u8) recipe.Body {
    const fp: fingerprint.Fingerprint = .{
        .backend = "cuda",
        .device = "NVIDIA GeForce RTX 5090",
        .arch = "sm_120",
        .memory_tier_gib = 32,
        .driver = "580.95.05",
        .engine = "1.4.0",
        .model_type = "qwen3_5",
        .model_format = "bfloat16",
        .model_id = model_id,
    };
    fingerprint_id.* = fingerprint.id(fp);
    const hex_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    return .{
        .fingerprint_id = fingerprint_id,
        .fingerprint = fp,
        .overrides = &.{ .{ .name = "TF_QWEN_DECODE_W2", .value = "1" }, .{ .name = "TF_QWEN_PDL", .value = "1" } },
        .receipt = .{
            .corpus_sha256 = hex_a,
            .prompts = 8,
            .tokens_sha256 = hex_a,
            .logits_sha256 = hex_a,
            .logit_evidence = .logprobs,
            .baseline_tok_s = 100.0,
            .candidate_tok_s = 106.5,
            .baseline_ttft_ms = 41.25,
            .candidate_ttft_ms = 40.5,
            .gain_pct = 6.5,
            .min_gain_pct = 3.0,
        },
        .created_utc = "2026-12-13T12:00:00Z",
    };
}

test "tune fingerprint: a top-level shard named with a leading dot binds the id, so its sealed recipe goes stale" {
    var f = try Fixture.init();
    defer f.deinit();
    const index = "{\"weight_map\":{\"w\":\"shards/m.safetensors\",\"v\":\".hidden.safetensors\"}}";
    try f.write("ckpt/model.safetensors.index.json", index);
    try f.write("ckpt/.hidden.safetensors", "hidden-CCCC");
    const parsed = try std.json.parseFromSlice(std.json.Value, a, index, .{});
    defer parsed.deinit();
    const map = try names.weightMap(parsed.value);
    try std.testing.expectEqualStrings(".hidden.safetensors", map.get("v").?.string);

    const sealed_id = try idOf(f.dir);
    var sealed_fp_id: [64]u8 = undefined;
    const body = hiddenShardRecipe(&sealed_id, &sealed_fp_id);
    const recipes = try std.fs.path.join(a, &.{ f.dir, "..", "recipes" });
    defer a.free(recipes);
    const saved = try recipe.save(a, io, recipes, body);
    defer a.free(saved);

    try f.write("ckpt/.hidden.safetensors", "hidden-CCCD");
    const live_id = try idOf(f.dir);
    try std.testing.expect(!std.mem.eql(u8, &sealed_id, &live_id));
    var live_fp_id: [64]u8 = undefined;
    const live = hiddenShardRecipe(&live_id, &live_fp_id).fingerprint;
    const lookup = try recipe.pathFor(a, recipes, live);
    defer a.free(lookup);
    try std.testing.expect(!std.mem.eql(u8, saved, lookup));
    var stale = try recipe.load(a, io, saved);
    defer stale.deinit();
    try std.testing.expectError(error.ModelMismatch, recipe.verify(stale.body(), live, target));

    try f.write("ckpt/.hidden.safetensors", "hidden-CCCC");
    try std.testing.expectEqualStrings(&sealed_id, &try idOf(f.dir));
    try recipe.verify(stale.body(), body.fingerprint, target);
}

test "tune fingerprint: a dangling symlink or a missing config leaves the checkpoint unidentified" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.tmp.dir.symLink(io, "../blobs/gone", "ckpt/model-gone.safetensors", .{});
    try std.testing.expectError(error.FileNotFound, fingerprint.modelIdentityCached(a, io, f.dir, null));
    try f.tmp.dir.deleteFile(io, "ckpt/model-gone.safetensors");
    _ = try idOf(f.dir);
    try f.tmp.dir.deleteFile(io, "ckpt/config.json");
    try std.testing.expectError(error.FileNotFound, fingerprint.modelIdentityCached(a, io, f.dir, null));
}

test "tune fingerprint: an unknown driver or architecture is no identity" {
    const model_hex: [64]u8 = @splat('a');
    var fp: fingerprint.Fingerprint = .{
        .backend = "cuda",
        .device = "NVIDIA GeForce RTX 5090",
        .arch = "sm_120",
        .memory_tier_gib = 32,
        .driver = "580.95.05",
        .engine = "1.4.0+ab",
        .model_type = "qwen3_5",
        .model_format = "bfloat16",
        .model_id = &model_hex,
    };
    try fingerprint.validate(fp);
    fp.driver = "unknown";
    try std.testing.expectError(error.InvalidFingerprint, fingerprint.validate(fp));
    fp.driver = "580.95.05";
    for ([_][]const u8{ "sm_unknown", "gfx_unknown", "apple_unknown", "unknown" }) |arch| {
        fp.arch = arch;
        try std.testing.expectError(error.InvalidFingerprint, fingerprint.validate(fp));
    }
}
