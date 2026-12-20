//! The Qwen3.8-27B admission check lives beside the target it binds to; `families/dflash` stays target-free.
const std = @import("std");
const draft_config = @import("dflash").config;
const target_config = @import("../config.zig");

/// --drafter's config against the target's, from the two folders' config.json: a refusal comes before either loads.
pub fn admit(gpa: std.mem.Allocator, io: std.Io, target_dir: []const u8, draft_dir: []const u8) !draft_config.Config {
    const target_text = try readConfig(gpa, io, target_dir, 64 << 20);
    defer gpa.free(target_text);
    const draft_text = try readConfig(gpa, io, draft_dir, 64 << 20);
    defer gpa.free(draft_text);
    const t = try target_config.parse(gpa, target_text, null);
    const c = try draft_config.parseWith(gpa, draft_text, .{ .layers = std.math.cast(u32, t.layers) orelse return error.DraftForAnotherTarget });
    try c.bind(t.hidden, t.vocab, t.layers);
    return c;
}

fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, limit: usize) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(limit));
}

fn targetJson(a: std.mem.Allocator, hidden: u32, intermediate: u32, layers: u32, heads: u32, v_heads: u32) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"model_type":"qwen3_5","text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"intermediate_size":{d},
        \\"num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":4,"head_dim":256,"vocab_size":248320,
        \\"linear_num_key_heads":16,"linear_num_value_heads":{d},"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}}}
    , .{ hidden, intermediate, layers, heads, v_heads });
}
/// Two checkpoint folders holding only their config.json: `admit` reads no weights, since none exist.
fn admitFolders(target: []const u8, draft: []const u8) !draft_config.Config {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "target");
    try tmp.dir.createDirPath(io, "draft");
    try tmp.dir.writeFile(io, .{ .sub_path = "target/config.json", .data = target });
    try tmp.dir.writeFile(io, .{ .sub_path = "draft/config.json", .data = draft });
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    const t = try std.fs.path.join(a, &.{ root, "target" });
    defer a.free(t);
    const d = try std.fs.path.join(a, &.{ root, "draft" });
    defer a.free(d);
    return admit(a, io, t, d);
}

test "a 9B target refuses the 27B's DFlash2 and a 9B-shaped DFlash2 by name from their configs alone" {
    const a = std.testing.allocator;
    const nine = try targetJson(a, 4096, 12288, 32, 16, 32);
    defer a.free(nine);
    const big = try targetJson(a, 5120, 17408, 64, 24, 48);
    defer a.free(big);
    try std.testing.expectEqualDeep(draft_config.Config{}, try admitFolders(big, draft_config.fixture));
    try std.testing.expectError(error.DraftForAnotherTarget, admitFolders(nine, draft_config.fixture));
    var small = try a.dupe(u8, draft_config.fixture);
    defer a.free(small);
    const edits = [_][2][]const u8{ .{ "\"hidden_size\":5120", "\"hidden_size\":4096" }, .{ "\"intermediate_size\":17408", "\"intermediate_size\":12288" }, .{ "\"num_target_layers\":64", "\"num_target_layers\":32" }, .{ "[5,19,33,47,61]", "[1,8,15,22,29]" } };
    for (edits) |e| {
        const next = try std.mem.replaceOwned(u8, a, small, e[0], e[1]);
        a.free(small);
        small = next;
    }
    try std.testing.expectError(error.NotStockDFlash2, admitFolders(nine, small));
}

test "the 9B target takes its own DFlash v1 drafter, and the 27B target refuses it by name" {
    const a = std.testing.allocator;
    const nine = try targetJson(a, 4096, 12288, 32, 16, 32);
    defer a.free(nine);
    const big = try targetJson(a, 5120, 17408, 64, 24, 48);
    defer a.free(big);
    try std.testing.expectEqual(draft_config.Variant.v1, (try admitFolders(nine, draft_config.v1_fixture)).variant);
    try std.testing.expectError(error.DraftForAnotherTarget, admitFolders(big, draft_config.v1_fixture));
}

test "DFlash target layers: admission reads an omitted count from the target's own config, refusals by name" {
    const a = std.testing.allocator;
    const nine = try targetJson(a, 4096, 12288, 32, 16, 32);
    defer a.free(nine);
    const big = try targetJson(a, 5120, 17408, 64, 24, 48);
    defer a.free(big);
    const v2 = try draft_config.omitTargetLayers(a, draft_config.fixture);
    defer a.free(v2);
    const v1 = try draft_config.omitTargetLayers(a, draft_config.v1_fixture);
    defer a.free(v1);
    try std.testing.expectEqualDeep(try admitFolders(big, draft_config.fixture), try admitFolders(big, v2));
    try std.testing.expectEqualDeep(try admitFolders(nine, draft_config.v1_fixture), try admitFolders(nine, v1));
    try std.testing.expectError(error.BadDraftConfig, admitFolders(nine, v2)); // the 27B's taps lie past the 9B's 32
    try std.testing.expectError(error.DraftForAnotherTarget, admitFolders(big, v1)); // the 9B's drafter on the 27B
}
