//! The text a switch keeps (#4816): the effective identity the live text and a candidate serve.
const std = @import("std");
const api = @import("engine_api");
const tokenizer = @import("tokenizer");
const model_text = @import("model_text.zig");
const files = @import("hf_text_files.zig");
const builtin = @import("hf_text_parse.zig").builtIn;
const eosFor = @import("hf_text.zig").eosIdsFor;
const KimiText = @import("kimi_text.zig").KimiText;
const zonos = @import("zonos_request");
const Allocator = std.mem.Allocator;

/// How a checkpoint's text is produced: a Jinja template, DeepSeek's encoder, or Kimi's release XTML.
pub const Kind = enum { template, native_deepseek, native_kimi };

/// What a model serves text with, as the values that change its tokens, not the files that name them.
pub const Identity = struct {
    kind: Kind = .template,
    /// The effective default template, with the tool template appended as `templateSource` reports it.
    template: []const u8 = "",
    /// The ids a reply stops on.
    eos: []const u32 = &.{},
    /// A stable identity of the parsed tokenizer (or the Kimi release assets); all zero: unknown.
    tokenizer: [32]u8 = @splat(0),
    /// Tokenizer overrides outside tokenizer.json: a Clef checkpoint's pretokenize regex, else empty.
    extra: []const u8 = "",
};

/// The startup's own facts: the live text and the tokenizer identity `main` built it from.
pub const Startup = struct {
    text: ?model_text.Text = null,
    /// HfText.identity of the live tokenizer; null when this server runs without a checkpoint text.
    tokenizer: ?[32]u8 = null,
    /// The startup folder, for the overrides the live text applied on top of tokenizer.json.
    dir: []const u8 = "",
};

/// The live text's identity, pinned once at startup: later edits to the folder cannot change what it serves.
pub fn capture(a: Allocator, io: std.Io, startup: Startup) Identity {
    const text = startup.text orelse return .{};
    return .{
        .kind = kindOf(text, null),
        .template = a.dupe(u8, text.templateSource()) catch "",
        .eos = a.dupe(u32, text.eosIds()) catch &.{},
        .tokenizer = startup.tokenizer orelse @splat(0),
        .extra = override(io, a, startup.dir),
    };
}

/// The tokenizer overrides a checkpoint applies outside tokenizer.json: a Clef checkpoint's pretokenize regex.
fn override(io: std.Io, a: Allocator, dir: []const u8) []const u8 {
    if (dir.len == 0) return "";
    const head = std.fs.path.join(a, &.{ dir, "joint_head_config.json" }) catch return "";
    std.Io.Dir.cwd().access(io, head, .{}) catch return ""; // only a Clef checkpoint reads this field
    const config = files.readJson(io, a, dir, "tokenizer_config.json");
    if (config != .object) return "";
    const re = config.object.get("pretokenize_regex") orelse return "";
    return if (re == .string) re.string else "";
}

/// The model types whose text is not Jinja: DeepSeek's encoder and Kimi's release XTML renderer.
pub fn kindOfModel(model_type: []const u8) Kind {
    if (std.mem.eql(u8, model_type, "deepseek_v4") or std.mem.eql(u8, model_type, "deepseek_v41")) return .native_deepseek;
    if (std.mem.eql(u8, model_type, "kimi_k3") or std.mem.eql(u8, model_type, "kimi_k31")) return .native_kimi;
    return .template;
}

fn kindOf(text: model_text.Text, model_type: ?[]const u8) Kind {
    if (text.vtable.format == .kimi) return .native_kimi;
    if (text.native_deepseek) return .native_deepseek;
    return if (model_type) |m| kindOfModel(m) else .template;
}

/// The candidate's identity from its folder, without weights: the production tokenizer/text readers only.
pub fn resolve(a: Allocator, gpa: Allocator, io: std.Io, dir: []const u8, model_type: []const u8) !?Identity {
    const kind = kindOfModel(model_type);
    if (kind == .native_kimi) {
        const kimi = KimiText.load(gpa, io, dir) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer kimi.deinit();
        const text = kimi.text();
        return .{ .kind = kind, .tokenizer = kimi.identity(), .eos = try a.dupe(u32, text.eosIds()) };
    }
    var read: []const u8 = dir;
    var tok = files.openTokenizer(io, a, gpa, try zonos.release.tokenizerAt(a, io, dir), &read) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer tok.deinit();
    const tokenizer_id = try tokenizer.identity(&tok, a);
    const model = files.readEosJson(io, a, dir, "config.json", 64 << 20) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const generation = files.readEosJson(io, a, dir, "generation_config.json", 1 << 20) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const config = files.readJson(io, a, dir, "tokenizer_config.json");
    const eos = eosFor(a, &tok, model, generation, config, tok.id_to_token.tokens.items.len) catch return null;
    if (kind == .native_deepseek) return .{ .kind = kind, .tokenizer = tokenizer_id, .eos = eos, .extra = override(io, a, dir) };
    const found = files.templates(io, a, dir, config);
    const source = builtin(model, found.source) orelse found.source;
    const template = if (found.tool_source.len > 0)
        try std.mem.concat(a, u8, &.{ source, " ", found.tool_source })
    else
        source;
    return .{ .kind = kind, .tokenizer = tokenizer_id, .eos = eos, .template = template, .extra = override(io, a, dir) };
}

/// Whether a candidate serves the text `live` serves: the same kind, tokenizer, EOS and effective template.
pub fn same(allocator: Allocator, live: Identity, candidate: Identity, template_fixed: bool) !bool {
    _ = allocator;
    if (live.kind != candidate.kind) return false;
    if (!std.mem.eql(u8, &live.tokenizer, &candidate.tokenizer)) return false;
    if (!std.mem.eql(u32, live.eos, candidate.eos)) return false;
    if (!std.mem.eql(u8, live.extra, candidate.extra)) return false;
    if (template_fixed or live.kind != .template) return true; // the override, or a native renderer, fixes the template
    return std.mem.eql(u8, live.template, candidate.template);
}

test "switch text: an identity follows the parsed tokenizer, EOS and effective template, not the folder's path" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "a", "b", "c", "d" }) |name| try tmp.dir.createDirPath(io, name);
    const tok = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]},\"added_tokens\":[{\"id\":0,\"content\":\"</s>\",\"special\":true}]}";
    for ([_][]const u8{ "a", "b", "d" }) |name| try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{name}), .data = tok });
    try tmp.dir.writeFile(io, .{ .sub_path = "c/tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"b\":0},\"merges\":[]}}" });
    for ([_][]const u8{ "a", "b", "c", "d" }) |name| {
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/config.json", .{name}), .data = "{\"model_type\":\"stub\",\"eos_token_id\":0}" });
    }
    for ([_][]const u8{ "a", "b" }) |name| {
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer_config.json", .{name}), .data = "{\"chat_template\":\"same{{ messages }}\"}" });
    }
    // d serves the same tokenizer with another template: only --chat-template makes the two compatible
    try tmp.dir.writeFile(io, .{ .sub_path = "d/tokenizer_config.json", .data = "{\"chat_template\":\"other{{ messages }}\"}" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const dir = struct {
        fn of(ar: Allocator, r: []const u8, n: []const u8) ![]const u8 {
            return std.fs.path.join(ar, &.{ r, n });
        }
    };
    const ia = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "a"), "stub")).?;
    const ib = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "b"), "stub")).?;
    const ic = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "c"), "stub")).?;
    const id = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "d"), "stub")).?;
    try std.testing.expect(try same(a, ia, ib, false)); // the same parsed tokenizer, EOS and template
    try std.testing.expect(!try same(a, ia, ic, false)); // another tokenizer
    try std.testing.expect(!try same(a, ia, ic, true)); // --chat-template does not forgive another tokenizer
    try std.testing.expect(!try same(a, ia, id, false)); // another template
    try std.testing.expect(try same(a, ia, id, true)); // --chat-template fixes the template, so it is the same text
}
