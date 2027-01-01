//! Every file a HIP group source depends on, so an edit to one rebuilds the code objects that include it.
const std = @import("std");

/// The .hpp headers and the files a source includes under root, walked: a list is one a new header can be left out of.
pub fn collect(a: std.mem.Allocator, io: std.Io, root: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (out.items) |p| a.free(p);
        out.deinit(a);
    }
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(a);
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    var walk = try dir.walk(a);
    defer walk.deinit();
    while (try walk.next(io)) |e| {
        if (e.kind != .file) continue;
        if (std.mem.endsWith(u8, e.path, ".hpp")) try keep(a, &out, &seen, try a.dupe(u8, e.path));
        // the file's own local includes are dependencies too: a .hip (attention_fa.hip) or a shared .hpp
        const text = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ root, e.path }), a, .limited(1 << 24)) catch continue;
        defer a.free(text);
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |line| if (includeTarget(line)) |target| {
            if (try resolve(a, dir, io, e.path, target)) |path| try keep(a, &out, &seen, path);
        };
    }
    std.mem.sort([]const u8, out.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    return out.items;
}

/// The `"..."` of a `#include "..."` line, or null: an angle-bracket include is a system header, not ours.
fn includeTarget(line: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, line, " \t\r");
    if (!std.mem.startsWith(u8, trimmed, "#include")) return null;
    const rest = std.mem.trimStart(u8, trimmed["#include".len..], " \t");
    if (rest.len < 2 or rest[0] != '"') return null;
    const end = std.mem.indexOfScalarPos(u8, rest, 1, '"') orelse return null;
    return rest[1..end];
}

/// `target` as a path under `root`: beside the including file first, as clang reads `"..."`, then at the `-I` root.
fn resolve(a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, from: []const u8, target: []const u8) !?[]const u8 {
    if (std.fs.path.isAbsolute(target)) return null;
    const beside = try std.fs.path.join(a, &.{ std.fs.path.dirname(from) orelse "", target });
    if (dir.statFile(io, beside, .{})) |_| return beside else |_| a.free(beside);
    if (dir.statFile(io, target, .{})) |_| return try a.dupe(u8, target) else |_| {}
    return null;
}

/// Appends `path` once, freeing it when it is already held.
fn keep(a: std.mem.Allocator, out: *std.ArrayList([]const u8), seen: *std.StringHashMapUnmanaged(void), path: []const u8) !void {
    if ((try seen.getOrPut(a, path)).found_existing) {
        a.free(path);
        return;
    }
    try out.append(a, path);
}

/// `collect` over the engine's own kernels root, for the build's code object inputs.
pub fn of(b: *std.Build) []const []const u8 {
    return collect(b.allocator, b.graph.io, "zig/kernels/hip") catch @panic("the kernels header walk failed");
}

test "the dependency scan takes every .hpp and the .hip a source includes, and no other" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "attention.hip", .data = "#include <hip/hip_runtime.h>\n#include \"attention_fa.hip\"\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "attention_fa.hip", .data = "// included device code\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "gemm.hpp", .data = "// a header\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "dot2.hip", .data = "// a compiland that includes nothing\n" });
    try tmp.dir.createDir(io, "nemochonk", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "nemochonk/mxfp4.hip", .data = "#include \"mxfp4_panel.hpp\"\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "nemochonk/mxfp4_panel.hpp", .data = "// panel code\n" });
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const root = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const got = try collect(arena.allocator(), io, root);
    // attention.hip's include is a dependency; the compiland itself and dot2.hip are not
    try std.testing.expectEqual(@as(usize, 3), got.len);
    try std.testing.expectEqualStrings("attention_fa.hip", got[0]);
    try std.testing.expectEqualStrings("gemm.hpp", got[1]);
    try std.testing.expectEqualStrings("nemochonk" ++ std.fs.path.sep_str ++ "mxfp4_panel.hpp", got[2]);
}

const SourceTokens = struct {
    rest: []const u8,
    line: usize = 1,

    fn take(self: *SourceTokens, len: usize) []const u8 {
        const text = self.rest[0..len];
        self.rest = self.rest[len..];
        self.line += std.mem.countScalar(u8, text, '\n');
        return text;
    }

    fn next(self: *SourceTokens) ?[]const u8 {
        while (self.rest.len != 0) {
            const text = self.rest;
            const ch = text[0];
            if (std.ascii.isWhitespace(ch)) {
                _ = self.take(1);
            } else if (std.mem.startsWith(u8, text, "//")) {
                _ = self.take(std.mem.indexOfScalar(u8, text, '\n') orelse text.len);
            } else if (text.len >= 2 and ch == '/' and text[1] == '*') {
                _ = self.take(if (std.mem.indexOf(u8, text[2..], "*/")) |end| end + 4 else text.len);
            } else if (ch == '"' or ch == '\'') {
                var end: usize = 1;
                while (end < text.len) {
                    const byte = text[end];
                    end += 1;
                    if (byte == ch) break;
                    if (byte == '\\' and end < text.len) end += 1;
                }
                return self.take(end);
            } else {
                var end: usize = 1;
                if (identifierByte(ch)) {
                    while (end < text.len and identifierByte(text[end])) : (end += 1) {}
                }
                return self.take(end);
            }
        }
        return null;
    }
};

fn identifierByte(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or byte == '_';
}

fn nextMisplacedAlignment(tokens: *SourceTokens) ?usize {
    var has_hip_attribute = false;
    var alignment_line: ?usize = null;
    while (tokens.next()) |token| {
        if (alignment_line) |line| if (token[0] == '(') return line;
        alignment_line = null;
        if (!identifierByte(token[0])) {
            has_hip_attribute = false;
        } else if (has_hip_attribute and std.mem.eql(u8, token, "alignas")) {
            alignment_line = tokens.line;
        } else if (std.mem.eql(u8, token, "__shared__") or std.mem.eql(u8, token, "__device__") or
            std.mem.eql(u8, token, "__constant__"))
        {
            has_hip_attribute = true;
        }
    }
    return null;
}

test "HIP alignment check distinguishes declarations from comments, literals and names" {
    var tokens: SourceTokens = .{ .rest =
        \\alignas(16) __shared__ int ok;
        \\// __shared__ alignas(16) int ignored;
        \\const char* s = "__device__ alignas(16)";
        \\int not__shared__; alignas(16) int other;
        \\__shared__ /
    ++ "* inline comment */ alignas (16) int bad;\n" ++
        \\__device__ static
        \\    alignas(16) int also_bad;
        \\__constant__ alignas(16) int constant_bad;
    };
    for ([_]usize{ 5, 7, 8 }) |line| try std.testing.expectEqual(@as(?usize, line), nextMisplacedAlignment(&tokens));
    try std.testing.expectEqual(null, nextMisplacedAlignment(&tokens));
}

test "HIP alignas precedes shared, device and constant attributes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const root = "zig/kernels/hip";
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    var walk = try dir.walk(a);
    defer walk.deinit();
    var failures: usize = 0;
    while (try walk.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const ext = std.fs.path.extension(entry.path);
        if (!std.mem.eql(u8, ext, ".hip") and !std.mem.eql(u8, ext, ".hpp") and !std.mem.eql(u8, ext, ".h")) continue;
        const source = try dir.readFileAlloc(io, entry.path, a, .limited(1 << 24));
        defer a.free(source);
        var tokens: SourceTokens = .{ .rest = source };
        while (nextMisplacedAlignment(&tokens)) |line| {
            std.debug.print("{s}/{s}:{d}: place alignas before the HIP attribute\n", .{ root, entry.path, line });
            failures += 1;
        }
    }
    try std.testing.expectEqual(0, failures);
}
