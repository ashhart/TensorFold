//! The text a switch keeps (#4816): the effective identity the live text and a candidate serve.
const std = @import("std");
const api = @import("engine_api");
const tokenizer = @import("tokenizer");
const model_text = @import("model_text.zig");
const files = @import("hf_text_files.zig");
const builtin = @import("hf_text_parse.zig").builtIn;
const eosFor = @import("hf_text.zig").eosIdsFor;
const KimiText = @import("kimi_text.zig").KimiText;
const NemochonkText = @import("nemochonk_text.zig").NemochonkText;
const zonos = @import("zonos_request");
const gguf = @import("core").gguf;
const Allocator = std.mem.Allocator;

/// How a checkpoint's text is produced: a Jinja template, DeepSeek's encoder, or Kimi's release XTML.
pub const Kind = enum { template, native_deepseek, native_kimi, native_nemochonk };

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
    /// The files' structure the parsed digest misses: normalizer, pre-tokenizer, post-processor, decoder and specials.
    structure: [32]u8 = @splat(0),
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
        .structure = structure(io, a, startup.dir),
    };
}

/// The tokenizer files' own structure, digested with sorted object keys, so two copies of one tokenizer compare equal.
fn structure(io: std.Io, a: Allocator, dir: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold tokenizer structure 1");
    if (@import("gguf_refusal.zig").isGguf(dir)) {
        hashGguf(&h, io, a, dir) catch h.update(dir); // an unreadable file matches no other
        return h.finalResult();
    }
    // the same file `openTokenizer` reads: the folder's own tokenizer.json, else the pipeline's tokenizer/ one
    var tokenizer_json = files.readJson(io, a, dir, "tokenizer.json");
    if (tokenizer_json == .null) {
        if (std.fs.path.join(a, &.{ dir, "tokenizer" })) |nested| tokenizer_json = files.readJson(io, a, nested, "tokenizer.json") else |_| {}
    }
    hashSections(&h, a, "tokenizer.json", tokenizer_json, &.{ "normalizer", "pre_tokenizer", "post_processor", "decoder" }) catch h.update("!oom");
    const config = files.readJson(io, a, dir, "tokenizer_config.json");
    hashSections(&h, a, "tokenizer_config.json", config, &.{ "added_tokens_decoder", "special_tokens_map", "specials", "post_processor" }) catch h.update("!oom");
    return h.finalResult();
}

/// A GGUF's own structure: the tokenizer.json its text is parsed from, its BOS/EOS rule and its special token ids.
fn hashGguf(h: anytype, io: std.Io, a: Allocator, path: []const u8) !void {
    var file = try gguf.File.open(a, io, path, .{});
    defer file.close(io);
    const meta = try gguf.tokenizer_codec.readMetadata(&file.document);
    // none for a score-ranked SPM, whose parsed digest already covers its scores, token types and flags
    if (try gguf.tokenizer_codec.toHfTokenizerJson(a, &file.document)) |tokenizer_json| h.update(tokenizer_json);
    h.update(&.{ @intFromBool(meta.add_bos), @intFromBool(meta.add_eos) });
    for ([_]?u32{ meta.bos_id, meta.eos_id, meta.eot_id, meta.unk_id, meta.pad_id }) |id| {
        const held: u32 = id orelse std.math.maxInt(u32); // past any vocabulary, so an absent id stays absent
        h.update(std.mem.asBytes(&held));
    }
}

/// Hashes `keys` of `doc` by name: an absent key hashes as absent, so the files' structure decides, not their order.
fn hashSections(h: anytype, a: Allocator, file: []const u8, doc: std.json.Value, keys: []const []const u8) Allocator.Error!void {
    h.update(file);
    for (keys) |key| {
        h.update(key);
        h.update(if (doc == .object and doc.object.get(key) != null) "1" else "0");
        if (doc != .object) continue;
        if (doc.object.get(key)) |value| try hashJson(h, a, value, 0);
    }
}

/// One JSON value in a fixed form: object keys sorted, so equal documents hash alike.
fn hashJson(h: anytype, a: Allocator, v: std.json.Value, depth: u8) Allocator.Error!void {
    if (depth > 64) return h.update("!"); // a nested document this deep is not a tokenizer: stop, do not recurse
    switch (v) {
        .null => h.update("n"),
        .bool => |b| h.update(if (b) "t" else "f"),
        .integer => |i| {
            h.update("i");
            h.update(std.mem.asBytes(&i));
        },
        .float => |f| {
            h.update("d");
            h.update(std.mem.asBytes(&f));
        },
        .number_string, .string => |s| {
            h.update("s");
            const n: u64 = s.len;
            h.update(std.mem.asBytes(&n));
            h.update(s);
        },
        .array => |x| {
            h.update("[");
            for (x.items) |item| try hashJson(h, a, item, depth + 1);
            h.update("]");
        },
        .object => |o| {
            const keys = try a.alloc([]const u8, o.count());
            var it = o.iterator();
            var i: usize = 0;
            while (it.next()) |e| : (i += 1) keys[i] = e.key_ptr.*;
            std.mem.sort([]const u8, keys, {}, struct {
                fn lt(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lt);
            h.update("{");
            for (keys) |k| {
                try hashJson(h, a, .{ .string = k }, depth + 1);
                try hashJson(h, a, o.get(k).?, depth + 1);
            }
            h.update("}");
        },
    }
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
    if (std.mem.eql(u8, model_type, "mistral_large5") or std.mem.eql(u8, model_type, "nemochonk")) return .native_nemochonk;
    return .template;
}

fn kindOf(text: model_text.Text, model_type: ?[]const u8) Kind {
    if (text.vtable.format == .kimi) return .native_kimi;
    if (text.native_deepseek) return .native_deepseek;
    return if (model_type) |m| kindOfModel(m) else .template;
}

/// The candidate's identity from its folder; `template_fixed`: --chat-template reads no native renderer either.
pub fn resolve(a: Allocator, gpa: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, template_fixed: bool) !?Identity {
    if (@import("gguf_refusal.zig").isGguf(dir)) {
        var ignored: []const u8 = "";
        const gg = @import("gguf_text.zig").GgufText.load(gpa, io, dir, null, a, &ignored) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer gg.deinit();
        const text = gg.text();
        return .{ .kind = .template, .tokenizer = try gg.identity(a), .eos = try a.dupe(u32, text.eosIds()), .template = try a.dupe(u8, text.templateSource()), .extra = override(io, a, dir), .structure = structure(io, a, dir) };
    }
    const own = kindOfModel(model_type);
    const kind: Kind = if (template_fixed and own == .native_deepseek) .template else own;
    if (kind == .native_nemochonk) {
        const nc = NemochonkText.load(gpa, io, dir) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer nc.deinit();
        const text = nc.text();
        return .{ .kind = kind, .tokenizer = nc.identity(), .eos = try a.dupe(u32, text.eosIds()), .structure = structure(io, a, dir) };
    }
    if (kind == .native_kimi) {
        const kimi = KimiText.load(gpa, io, dir) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer kimi.deinit();
        const text = kimi.text();
        return .{ .kind = kind, .tokenizer = kimi.identity(), .eos = try a.dupe(u32, text.eosIds()), .structure = structure(io, a, dir) };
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
    const shape = structure(io, a, dir);
    if (kind == .native_deepseek) return .{ .kind = kind, .tokenizer = tokenizer_id, .eos = eos, .extra = override(io, a, dir), .structure = shape };
    const found = files.templates(io, a, dir, config);
    const source = builtin(model, found.source) orelse found.source;
    const template = if (found.tool_source.len > 0)
        try std.mem.concat(a, u8, &.{ source, " ", found.tool_source })
    else
        source;
    return .{ .kind = kind, .tokenizer = tokenizer_id, .eos = eos, .template = template, .extra = override(io, a, dir), .structure = shape };
}

/// Whether a candidate serves the text `live` serves: the same kind, tokenizer files, EOS and effective template.
pub fn same(allocator: Allocator, live: Identity, candidate: Identity, template_fixed: bool) !bool {
    _ = allocator;
    if (live.kind != candidate.kind) return false;
    if (!std.mem.eql(u8, &live.tokenizer, &candidate.tokenizer)) return false;
    if (!std.mem.eql(u8, &live.structure, &candidate.structure)) return false;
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
    const ia = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "a"), "stub", false)).?;
    const ib = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "b"), "stub", false)).?;
    const ic = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "c"), "stub", false)).?;
    const id = (try resolve(a, std.testing.allocator, io, try dir.of(a, root, "d"), "stub", false)).?;
    try std.testing.expect(try same(a, ia, ib, false)); // the same parsed tokenizer, EOS and template
    try std.testing.expect(!try same(a, ia, ic, false)); // another tokenizer
    try std.testing.expect(!try same(a, ia, ic, true)); // --chat-template does not forgive another tokenizer
    try std.testing.expect(!try same(a, ia, id, false)); // another template
    try std.testing.expect(try same(a, ia, id, true)); // --chat-template fixes the template, so it is the same text
}

test "switch text: the structure outside the vocabulary counts, and --chat-template reads no native renderer" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "norm", "pretok", "decoder", "post", "specials", "deep" }) |name| try tmp.dir.createDirPath(io, name);
    const vocab = "\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}";
    // five checkpoints: one plain, and one differing from it in a single section outside the vocabulary
    const cases = [_]struct { name: []const u8, sections: []const u8, config: []const u8 }{
        .{ .name = "norm", .sections = "\"normalizer\":{\"type\":\"NFC\"}", .config = "{}" },
        .{ .name = "pretok", .sections = "\"pre_tokenizer\":{\"type\":\"ByteLevel\"}", .config = "{}" },
        .{ .name = "decoder", .sections = "\"decoder\":{\"type\":\"ByteLevel\"}", .config = "{}" },
        .{ .name = "post", .sections = "\"post_processor\":{\"type\":\"ByteLevel\"}", .config = "{}" },
        .{ .name = "specials", .sections = "", .config = "{\"post_processor\":{\"type\":\"ByteLevel\"}}" },
    };
    for (cases) |c| {
        const json = if (c.sections.len == 0) try std.fmt.allocPrint(a, "{{{s}}}", .{vocab}) else try std.fmt.allocPrint(a, "{{{s},{s}}}", .{ vocab, c.sections });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{c.name}), .data = json });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/config.json", .{c.name}), .data = "{\"model_type\":\"stub\",\"eos_token_id\":0}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer_config.json", .{c.name}), .data = c.config });
    }
    // the DeepSeek family: a native renderer, unless --chat-template makes the file the text
    try tmp.dir.writeFile(io, .{ .sub_path = "deep/tokenizer.json", .data = try std.fmt.allocPrint(a, "{{{s}}}", .{vocab}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "deep/config.json", .data = "{\"model_type\":\"deepseek_v41\",\"eos_token_id\":0}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "deep/tokenizer_config.json", .data = "{\"chat_template\":\"mine{{ messages }}\"}" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const of = struct {
        fn f(ar: Allocator, r: []const u8, n: []const u8) ![]const u8 {
            return std.fs.path.join(ar, &.{ r, n });
        }
    }.f;
    const base = (try resolve(a, std.testing.allocator, io, try of(a, root, "norm"), "stub", false)).?;
    for (cases[1..]) |c| {
        const other = (try resolve(a, std.testing.allocator, io, try of(a, root, c.name), "stub", false)).?;
        try std.testing.expect(!try same(a, base, other, true)); // --chat-template fixes no tokenizer structure
    }
    // two checkpoints whose tokenizer files say the same thing with their keys written in another order
    try tmp.dir.createDirPath(io, "order1");
    try tmp.dir.createDirPath(io, "order2");
    try tmp.dir.writeFile(io, .{ .sub_path = "order1/tokenizer.json", .data = try std.fmt.allocPrint(a, "{{\"normalizer\":{{\"type\":\"NFC\",\"x\":1}},{s}}}", .{vocab}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "order2/tokenizer.json", .data = try std.fmt.allocPrint(a, "{{{s},\"normalizer\":{{\"x\":1,\"type\":\"NFC\"}}}}", .{vocab}) });
    for ([_][]const u8{ "order1", "order2" }) |name| {
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/config.json", .{name}), .data = "{\"model_type\":\"stub\",\"eos_token_id\":0}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/tokenizer_config.json", .{name}), .data = "{}" });
    }
    const one = (try resolve(a, std.testing.allocator, io, try of(a, root, "order1"), "stub", false)).?;
    const two = (try resolve(a, std.testing.allocator, io, try of(a, root, "order2"), "stub", false)).?;
    try std.testing.expectEqualSlices(u8, &one.structure, &two.structure);
    try std.testing.expect(try same(a, one, two, false));
    const native = (try resolve(a, std.testing.allocator, io, try of(a, root, "deep"), "deepseek_v41", false)).?;
    const fixed = (try resolve(a, std.testing.allocator, io, try of(a, root, "deep"), "deepseek_v41", true)).?;
    try std.testing.expectEqual(Kind.native_deepseek, native.kind);
    try std.testing.expectEqual(Kind.template, fixed.kind); // hf_text reads --chat-template's file instead
}
