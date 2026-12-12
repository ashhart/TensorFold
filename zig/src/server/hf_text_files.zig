//! A checkpoint folder's text files: its JSON documents, the tokenizer they configure and its special tokens.
const std = @import("std");
const tokenizer = @import("tokenizer");
const qwen4_assets = @import("qwen4_release_assets.zig");
const Allocator = std.mem.Allocator;

/// The templates a checkpoint publishes, borrowed from `a`: the default one and the tool one.
pub const Templates = struct { source: []const u8 = "", tool_source: []const u8 = "" };

pub fn readJson(io: std.Io, a: Allocator, dir: []const u8, name: []const u8) std.json.Value {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return .null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .null;
    return std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch .null;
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
            // with no tokenizer/ either, the root's own refusal is the answer
            if (e == error.UnsupportedModel and f == error.FileNotFound) return e;
            path.* = sub;
            return f;
        }
    };
}

const Opened = struct { tok: tokenizer.Tokenizer, text_dir: []const u8, release: ?qwen4_assets.Bundle = null };

fn qwen4Compat(probe: std.json.Value) bool {
    if (probe != .object) return false;
    const kind = probe.object.get("model_type") orelse return false;
    if (kind != .string) return false;
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" }) |name| {
        if (std.mem.eql(u8, kind.string, name)) return true;
    }
    return false;
}

/// A Qwen4 sidecar can replace absent ordinary files or a native tokenizer class without tokenizer.json.
fn compatAllowed(io: std.Io, a: Allocator, lookup_dir: []const u8, probe: std.json.Value, err: anyerror) !bool {
    if (!qwen4Compat(probe)) return false;
    if (err == error.FileNotFound) return true;
    if (err != error.UnsupportedModel) return false;
    const path = try std.fs.path.join(a, &.{ lookup_dir, "tokenizer.json" });
    std.Io.Dir.cwd().access(io, path, .{}) catch |e| return if (e == error.FileNotFound) true else e;
    return false;
}

/// Open the checkpoint's tokenizer, its Qwen4 sidecar or the exact pinned release bundle.
pub fn openTextTokenizer(io: std.Io, a: Allocator, gpa: Allocator, lookup_dir: []const u8, model_dir: []const u8, probe: std.json.Value, pa: Allocator, problem: *[]const u8) !Opened {
    var path: []const u8 = model_dir;
    if (openTokenizer(io, a, gpa, lookup_dir, &path)) |tok| return .{ .tok = tok, .text_dir = model_dir } else |e| {
        if ((e == error.FileNotFound or e == error.UnsupportedModel) and qwen4_assets.family(probe)) {
            var why: qwen4_assets.Why = .{};
            const bundle = qwen4_assets.load(a, io, model_dir, &why) catch |err| {
                if (err == error.OutOfMemory) return err;
                problem.* = try qwen4_assets.refusal(pa, err, why);
                return error.Load;
            };
            if (bundle) |b| return .{ .tok = try tokenizer.parse(gpa, b.json), .text_dir = model_dir, .release = b };
        }
        if (try compatAllowed(io, a, lookup_dir, probe, e)) {
            const text_dir = try std.fs.path.join(a, &.{ model_dir, "tokenizer-compat" });
            var compat_path: []const u8 = text_dir;
            if (openTokenizer(io, a, gpa, text_dir, &compat_path)) |tok| return .{ .tok = tok, .text_dir = text_dir } else |err| {
                if (err != error.FileNotFound) {
                    problem.* = try std.fmt.allocPrint(pa, "cannot read {s}/tokenizer.json ({s})", .{ compat_path, @errorName(err) });
                    return error.Load;
                }
            }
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
