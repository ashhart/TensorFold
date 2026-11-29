//! The text a model switch keeps (#4816): the tokenizer and template inputs hf_text itself reads.
const std = @import("std");
const model_text = @import("model_text.zig");
const files = @import("hf_text_files.zig");
const Allocator = std.mem.Allocator;

/// The text files hf_text reads verbatim, besides the tokenizer itself.
const compared = [_][]const u8{ "tokenizer_config.json", "chat_template.jinja", "chat_template.json" };

/// Whether `dir` serves the text of the startup folder, or of the running `served` text: --chat-template fixes it.
pub fn same(a: Allocator, io: std.Io, startup: []const u8, dir: []const u8, override: bool, served: ?model_text.Text) !bool {
    const ours = try tokenizerJson(a, io, startup);
    const theirs = try tokenizerJson(a, io, dir);
    if (!maybeEqual(ours, theirs)) return false;
    for (compared) |name| {
        if (override and std.mem.eql(u8, name, "chat_template.jinja")) continue;
        if (override and std.mem.eql(u8, name, "chat_template.json")) continue;
        // a chat template rides tokenizer_config.json's own document too: raw bytes keep both sides honest
        const x = try maybe(a, io, startup, name);
        const y = try maybe(a, io, dir, name);
        if (!maybeEqual(x, y)) return false;
    }
    if (override) return true;
    return templateEqual(a, io, startup, dir, served);
}

/// The template the checkpoint would render with, against the one this server renders with.
fn templateEqual(a: Allocator, io: std.Io, startup: []const u8, dir: []const u8, served: ?model_text.Text) !bool {
    const candidate = files.templates(io, a, dir, files.readJson(io, a, dir, "tokenizer_config.json")).source;
    const running = if (served) |text| text.templateSource() else files.templates(io, a, startup, files.readJson(io, a, startup, "tokenizer_config.json")).source;
    return std.mem.eql(u8, candidate, running);
}

/// The checkpoint's tokenizer.json, as hf_text opens it: the folder's own, else the tokenizer/ folder's.
fn tokenizerJson(a: Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    if (dir.len == 0) return null;
    return (try maybe(a, io, dir, "tokenizer.json")) orelse try maybe(a, io, dir, "tokenizer/tokenizer.json");
}

fn maybe(a: Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]const u8 {
    if (dir.len == 0) return null;
    const full = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(io, full, a, .limited(64 << 20)) catch null;
}

/// Both sides name no file, or both name the same bytes; a file one side has and the other does not differs.
fn maybeEqual(x: ?[]const u8, y: ?[]const u8) bool {
    if (x == null and y == null) return true;
    if (x == null or y == null) return false;
    return std.mem.eql(u8, x.?, y.?);
}

test "switch text: the same folder shares its text, and a template or tokenizer difference does not" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "a", "b", "c", "d" }) |name| try tmp.dir.createDirPath(io, name);
    const tok = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}";
    for ([_][]const u8{ "a", "b", "d" }) |name| {
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{name}), .data = tok });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "c/tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"b\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b/chat_template.jinja", .data = "one{{ messages }}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "c/chat_template.jinja", .data = "one{{ messages }}" });
    for ([_][]const u8{ "e", "f", "g" }) |name| {
        try tmp.dir.createDirPath(io, name);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{name}), .data = tok });
    }
    // tokenizer_config.json's own chat_template is a text input too, even with no chat_template.jinja beside it
    try tmp.dir.writeFile(io, .{ .sub_path = "e/tokenizer_config.json", .data = "{\"chat_template\":\"same{{ messages }}\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "f/tokenizer_config.json", .data = "{\"chat_template\":\"same{{ messages }}\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "g/tokenizer_config.json", .data = "{\"chat_template\":\"other{{ messages }}\"}" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const at = struct {
        fn dir(a2: Allocator, r: []const u8, n: []const u8) ![]const u8 {
            return std.fs.path.join(a2, &.{ r, n });
        }
    };
    try std.testing.expect(try same(a, io, try at.dir(a, root, "a"), try at.dir(a, root, "a"), false, null));
    try std.testing.expect(!try same(a, io, try at.dir(a, root, "a"), try at.dir(a, root, "b"), false, null)); // a template one side lacks
    try std.testing.expect(!try same(a, io, try at.dir(a, root, "a"), try at.dir(a, root, "c"), false, null)); // another tokenizer
    try std.testing.expect(!try same(a, io, try at.dir(a, root, "b"), try at.dir(a, root, "c"), false, null)); // same template, another tokenizer
    try std.testing.expect(try same(a, io, try at.dir(a, root, "a"), try at.dir(a, root, "d"), false, null)); // no templates either side
    try std.testing.expect(try same(a, io, try at.dir(a, root, "e"), try at.dir(a, root, "f"), false, null)); // one embedded template
    try std.testing.expect(!try same(a, io, try at.dir(a, root, "e"), try at.dir(a, root, "g"), false, null)); // another embedded one
    // --chat-template fixes the template: only the tokenizer has to match
    try std.testing.expect(try same(a, io, try at.dir(a, root, "a"), try at.dir(a, root, "b"), true, null));
}
