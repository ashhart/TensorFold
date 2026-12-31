//! A checkpoint folder's text files: its JSON documents, the tokenizer they configure and its special tokens.
const std = @import("std");
const tokenizer = @import("tokenizer");
const qwen4_assets = @import("qwen4_release_assets.zig");
const post_processor = @import("hf_post_processor.zig");
const Allocator = std.mem.Allocator;

/// The templates a checkpoint publishes, borrowed from `a`: the default one and the tool one.
pub const Templates = struct { source: []const u8 = "", tool_source: []const u8 = "" };

pub fn readJson(io: std.Io, a: Allocator, dir: []const u8, name: []const u8) std.json.Value {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return .null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .null;
    return std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch .null;
}

/// What `dir`'s own tokenizer.json adds around one text, in `a`; the file and its parse are freed on return.
pub fn postProcessor(io: std.Io, gpa: Allocator, a: Allocator, dir: []const u8, vocab: usize) !post_processor.Tokens {
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const s = scratch.allocator();
    const path = std.fs.path.join(s, &.{ dir, "tokenizer.json" }) catch return .{};
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, s, .limited(64 << 20)) catch return .{};
    return post_processor.ofJson(a, s, bytes, vocab);
}

/// Optional EOS documents are absent only on FileNotFound; malformed present data refuses the text load.
pub fn readEosJson(io: std.Io, a: Allocator, dir: []const u8, name: []const u8, limit: usize) !std.json.Value {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit)) catch |e| switch (e) {
        error.FileNotFound => return .null,
        else => return e,
    };
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .allocate = .alloc_always });
    if (doc != .object) return error.BadEos;
    return doc;
}

/// The templates `HfText.readTemplates` takes, in its own order, as the default and tool sources; empty when none.
pub fn templates(io: std.Io, a: Allocator, dir: []const u8, config: std.json.Value) Templates {
    var out: Templates = .{};
    const jinja = std.fs.path.join(a, &.{ dir, "chat_template.jinja" }) catch return out;
    if (std.Io.Dir.cwd().readFileAlloc(io, jinja, a, .limited(16 << 20))) |s| {
        out.source = s;
        return out;
    } else |_| {}
    const sidecar = readJson(io, a, dir, "chat_template.json");
    if (sidecar == .object) if (sidecar.object.get("chat_template")) |s| if (s == .string) {
        out.source = s.string;
        return out;
    };
    if (config != .object) return out;
    const found = config.object.get("chat_template") orelse return out;
    switch (found) {
        .string => |s| out.source = s,
        .array => |list| for (list.items) |entry| {
            if (entry != .object) continue;
            const name = entry.object.get("name") orelse continue;
            const body = entry.object.get("template") orelse continue;
            if (name != .string or body != .string) continue;
            if (std.mem.eql(u8, name.string, "default")) out.source = body.string;
            if (std.mem.eql(u8, name.string, "tool_use")) out.tool_source = body.string;
        },
        .object => |o| {
            if (o.get("default")) |d| if (d == .string) {
                out.source = d.string;
            };
            if (o.get("tool_use")) |d| if (d == .string) {
                out.tool_source = d.string;
            };
        },
        else => {},
    }
    return out;
}

/// The checkpoint's tokenizer.json, else the tokenizer/ folder a pipeline keeps it in; `path` names what was read.
pub fn openTokenizer(io: std.Io, a: Allocator, gpa: Allocator, dir: []const u8, path: *[]const u8) !tokenizer.Tokenizer {
    path.* = dir;
    return tokenizer.loadTokenizer(io, gpa, dir) catch |e| {
        // UnsupportedModel: no root tokenizer.json, and the root config names a slow class we do not convert
        if (e != error.FileNotFound and e != error.UnsupportedModel) return e;
        // the join lives in the caller's arena, so the fallback costs no allocation of its own
        const sub = try std.fs.path.join(a, &.{ dir, "tokenizer" });
        if (tokenizer.loadTokenizer(io, gpa, sub)) |tok| {
            path.* = sub;
            return tok;
        } else |f| {
            if (f != error.FileNotFound and f != error.UnsupportedModel) {
                path.* = sub;
                return f;
            }
            const te_sub = try std.fs.path.join(a, &.{ dir, "text_encoder" });
            if (tokenizer.loadTokenizer(io, gpa, te_sub)) |tok| {
                path.* = te_sub;
                return tok;
            } else |_| {
                if (openEmbeddedTokenizer(io, a, gpa, dir, path)) |maybe_tok| {
                    if (maybe_tok) |tok| return tok;
                } else |g| return g;
                // with no tokenizer/ or text_encoder/ either, the root's own refusal is the answer
                if (e == error.UnsupportedModel and f == error.FileNotFound) return e;
                path.* = sub;
                return f;
            }
        }
    };
}

/// Reads an embedded `tokenizer_json` U8 tensor from official LTX-2.5 Gemma 4 safetensors when present.
fn openEmbeddedTokenizer(io: std.Io, a: Allocator, gpa: Allocator, dir: []const u8, path: *[]const u8) !?tokenizer.Tokenizer {
    const safetensors = @import("core").safetensors;
    const gemma = try std.fs.path.join(a, &.{ dir, "text_encoders", "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" });
    var sf = safetensors.File.openPrefixes(gpa, io, gemma, &.{"tokenizer_json"}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer sf.close(io);
    const entry = sf.names.get("tokenizer_json") orelse return null;
    if (entry.dtype != .u8 or entry.rank != 1) return error.InvalidTokenizerJson;
    const tensor = sf.get("tokenizer_json") orelse return null;
    path.* = gemma;
    return try tokenizer.parse(gpa, tensor.bytes);
}

const Opened = struct { tok: tokenizer.Tokenizer, release: ?qwen4_assets.Bundle = null };

/// Select the pinned release bundle only for a Qwen4 model whose ordinary tokenizer files are absent.
pub fn openTextTokenizer(io: std.Io, a: Allocator, gpa: Allocator, lookup_dir: []const u8, model_dir: []const u8, probe: std.json.Value, pa: Allocator, problem: *[]const u8) !Opened {
    var path: []const u8 = model_dir;
    if (openTokenizer(io, a, gpa, lookup_dir, &path)) |tok| return .{ .tok = tok } else |e| {
        if ((e == error.FileNotFound or e == error.UnsupportedModel) and qwen4_assets.family(probe)) {
            var why: qwen4_assets.Why = .{};
            const bundle = qwen4_assets.load(a, io, model_dir, &why) catch |err| {
                if (err == error.OutOfMemory) return err;
                problem.* = try qwen4_assets.refusal(pa, err, why);
                return error.Load;
            };
            if (bundle) |b| return .{ .tok = try tokenizer.parse(gpa, b.json), .release = b };
        }
        problem.* = try std.fmt.allocPrint(pa, "cannot read {s}/tokenizer.json ({s})", .{ path, @errorName(e) });
        return error.Load;
    }
}

/// Every ``*_token`` string (or ``{"content": ...}``) in tokenizer_config.json, as apply_chat_template passes them.
pub fn specialsOf(a: Allocator, config: std.json.Value) !std.json.Value {
    var out: std.json.ObjectMap = .empty;
    if (config == .object) {
        var it = config.object.iterator();
        while (it.next()) |e| {
            if (!std.mem.endsWith(u8, e.key_ptr.*, "_token")) continue;
            switch (e.value_ptr.*) {
                .string => try out.put(a, e.key_ptr.*, e.value_ptr.*),
                .object => |o| if (o.get("content")) |c| if (c == .string) try out.put(a, e.key_ptr.*, c),
                else => {},
            }
        }
    }
    return .{ .object = out };
}

/// The least tokenizer.json `loadTokenizer` accepts: a BPE model with a vocabulary and no merges.
const mini =
    \\{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}
;

test "tokenizer.json: the root's own file is read and `path` stays the checkpoint folder" {
    const io = std.testing.io;
    // the join in the fallback is the caller's arena's, as hf_text.zig's load passes it
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = mini });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var path: []const u8 = "";
    var t = try openTokenizer(io, a, std.testing.allocator, dir, &path);
    defer t.deinit();
    try std.testing.expectEqualStrings(dir, path);
}

test "tokenizer.json: a folder holding only tokenizer/ is opened there and `path` names that join" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tokenizer");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer/tokenizer.json", .data = mini });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var path: []const u8 = "";
    var t = try openTokenizer(io, a, std.testing.allocator, dir, &path);
    defer t.deinit();
    try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ dir, "tokenizer" }), path);
}

test "tokenizer.json: a root config naming a slow class we do not convert still opens tokenizer/" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"tokenizer_class\":\"Qwen4Tokenizer\"}" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var path: []const u8 = "";
    // no tokenizer/ yet: the root's UnsupportedModel stands and `path` names the root
    try std.testing.expectError(error.UnsupportedModel, openTokenizer(io, a, std.testing.allocator, dir, &path));
    try std.testing.expectEqualStrings(dir, path);
    try tmp.dir.createDirPath(io, "tokenizer");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer/tokenizer.json", .data = mini });
    var t = try openTokenizer(io, a, std.testing.allocator, dir, &path);
    defer t.deinit();
    try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ dir, "tokenizer" }), path);
}

test "tokenizer.json: neither place has it, so the loader's own error is the answer" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var path: []const u8 = "";
    try std.testing.expectError(error.FileNotFound, openTokenizer(io, a, std.testing.allocator, dir, &path));
    try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ dir, "tokenizer" }), path);
}

test "tokenizer.json: a malformed primary is refused, never replaced by the folder fallback" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tokenizer");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer/tokenizer.json", .data = mini });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{ not a tokenizer" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var path: []const u8 = "";
    if (openTokenizer(io, a, std.testing.allocator, dir, &path)) |_| return error.TestUnexpectedResult else |e| try std.testing.expect(e != error.FileNotFound);
}

test "tokenizer.json: official LTX-2.5 embedded tokenizer_json U8 tensor opens without standalone files" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "text_encoders");
    const hdr = try std.fmt.allocPrint(a, "{{\"tokenizer_json\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ mini.len, mini.len });
    var buf = try a.alloc(u8, 8 + hdr.len + mini.len);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    @memcpy(buf[8 + hdr.len ..][0..mini.len], mini);
    try tmp.dir.writeFile(io, .{ .sub_path = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", .data = buf });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var path: []const u8 = "";
    var t = try openTokenizer(io, a, std.testing.allocator, dir, &path);
    defer t.deinit();
    try std.testing.expect(std.mem.endsWith(u8, path, "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"));
}
