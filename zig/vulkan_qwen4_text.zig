//! The shared template and tokenizer preserve chat control-token provenance for standalone Vulkan.
const std = @import("std");
const template = @import("src/core/template/template.zig");
const tokenizer = @import("tokenizer");

pub const Text = struct {
    tok: tokenizer.Tokenizer,
    chat: ?template.Compiled,

    /// Keep ordinary checkpoint tokenizer files ahead of the explicit compatibility bundle.
    pub fn tokenizerPath(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, fallback: ?[]const u8) ![]u8 {
        if (try hasTokenizer(a, io, model_dir)) return a.dupe(u8, model_dir);
        const nested = try std.fs.path.join(a, &.{ model_dir, "tokenizer" });
        errdefer a.free(nested);
        if (try hasTokenizer(a, io, nested)) return nested;
        const overlay = fallback orelse return error.Qwen4TokenizerMissing;
        if (!try hasTokenizer(a, io, overlay)) return error.Qwen4TokenizerMissing;
        const result = try a.dupe(u8, overlay);
        a.free(nested);
        return result;
    }

    pub fn open(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, tokenizer_dir: []const u8) !Text {
        const path = try std.fs.path.join(a, &.{ tokenizer_dir, "tokenizer.json" });
        defer a.free(path);
        var tok = try tokenizer.loadTokenizer(io, a, path);
        errdefer tok.deinit();
        const local_source = try templateSource(a, io, model_dir);
        const source = local_source orelse if (!std.mem.eql(u8, model_dir, tokenizer_dir)) try templateSource(a, io, tokenizer_dir) else null;
        defer if (source) |s| a.free(s);
        return .{ .tok = tok, .chat = if (source) |s| try template.compile(a, s, null) else null };
    }

    pub fn deinit(text: *Text) void {
        if (text.chat) |*c| c.deinit();
        text.tok.deinit();
    }

    pub fn completion(text: *const Text, a: std.mem.Allocator, prompt: []const u8) ![]u32 {
        const spans: []const tokenizer.Span = if (prompt.len == 0) &.{} else &.{.{ 0, prompt.len }};
        return text.tok.encodeMasked(a, prompt, spans);
    }

    pub fn chatPrompt(text: *const Text, a: std.mem.Allocator, messages: std.json.Value, thinking: bool) ![]u32 {
        const compiled = if (text.chat) |*c| c else return error.MissingChatTemplate;
        var variables: std.json.ObjectMap = .empty;
        defer variables.deinit(a);
        try variables.put(a, "enable_thinking", .{ .bool = thinking });
        const rendered = try template.renderProvenance(a, compiled, messages, .null, .{ .object = variables }, true, null);
        defer a.free(rendered.s);
        defer a.free(rendered.spans);
        return text.tok.encodeMasked(a, rendered.s, rendered.spans);
    }
};

fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

fn templateSource(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]u8 {
    if (try read(a, io, dir, "chat_template.jinja")) |source| return source;
    for ([_][]const u8{ "chat_template.json", "tokenizer_config.json" }) |name| {
        const source = (try read(a, io, dir, name)) orelse continue;
        defer a.free(source);
        const doc = try std.json.parseFromSlice(std.json.Value, a, source, .{});
        defer doc.deinit();
        if (doc.value != .object) continue;
        const found = doc.value.object.get("chat_template") orelse continue;
        const body = if (found == .object) found.object.get("default") orelse continue else found;
        if (body == .string) return try a.dupe(u8, body.string);
        if (body == .array) for (body.array.items) |item| {
            if (item != .object) continue;
            const kind = item.object.get("name") orelse continue;
            const value = item.object.get("template") orelse continue;
            if (kind == .string and std.mem.eql(u8, kind.string, "default") and value == .string)
                return try a.dupe(u8, value.string);
        };
    }
    return null;
}

fn hasTokenizer(a: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const path = try std.fs.path.join(a, &.{ dir, "tokenizer.json" });
    defer a.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}
