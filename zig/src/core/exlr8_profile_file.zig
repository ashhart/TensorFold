//! One unambiguous profile file, with owned JSON or mapped safetensors lifetime and validated qheal targets.
const std = @import("std");
const Io = std.Io;
const meta = @import("exlr8_metadata.zig");
const st = @import("safetensors.zig");
const profiles = @import("exlr8_profiles.zig");
const qheal = @import("exlr8_qheal.zig");
pub const File = struct {
    arena: std.heap.ArenaAllocator,
    mapping: ?st.File = null,
    document: profiles.Document,
    pub fn open(gpa: std.mem.Allocator, io: Io, root: []const u8, name: []const u8) !File {
        if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.BadExlr8ProfileName;
        for (name) |c| if (c == '/' or c == '\\' or c == 0) return error.BadExlr8ProfileName;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const json = try std.fmt.allocPrint(a, "{s}/manifests/exlr8-manifest-{s}.json", .{ root, name });
        const tensor = try std.fmt.allocPrint(a, "{s}/manifests/exlr8-manifest-{s}.safetensors", .{ root, name });
        const has_json = try exists(io, json);
        const has_tensor = try exists(io, tensor);
        if (has_json and has_tensor) return error.AmbiguousExlr8Manifest;
        if (!has_json and !has_tensor) return error.FileNotFound;
        var mapping: ?st.File = null;
        errdefer if (mapping) |*m| m.close(io);
        const document = if (has_json) try profiles.Document.parse(a, try Io.Dir.cwd().readFileAlloc(io, json, a, .limited(64 << 20))) else blk: {
            mapping = try st.File.open(gpa, io, tensor);
            break :blk try profiles.Document.fromView(a, try meta.View.parse(a, mapping.?.map.memory));
        };
        if (!std.mem.eql(u8, document.name, name)) return error.Exlr8ManifestIdentity;
        if (document.payload) |payload| {
            const overlay = try qheal.Overlay.init(payload);
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            for (payload.names.keys()) |key| {
                const target = try qheal.address(key);
                if (target.slice or seen.contains(target.namespace)) continue;
                try seen.put(a, target.namespace, {});
                const path = try targetPath(a, root, target.namespace);
                var base = try st.File.open(gpa, io, path);
                defer base.close(io);
                try overlay.validate(try meta.View.parse(a, base.map.memory), target.namespace);
            }
        }
        return .{ .arena = arena, .mapping = mapping, .document = document };
    }
    pub fn deinit(f: *File, io: Io) void {
        if (f.mapping) |*m| m.close(io);
        f.arena.deinit();
        f.* = undefined;
    }
};
fn exists(io: Io, path: []const u8) !bool {
    var file = Io.Dir.cwd().openFile(io, path, .{}) catch |e| if (e == error.FileNotFound) return false else return e;
    file.close(io);
    return true;
}
fn targetPath(a: std.mem.Allocator, root: []const u8, namespace: []const u8) ![]const u8 {
    if (std.mem.eql(u8, namespace, "vocab")) return std.fmt.allocPrint(a, "{s}/dense/exlr8-vocab.safetensors", .{root});
    if (std.mem.startsWith(u8, namespace, "extra.")) return std.fmt.allocPrint(a, "{s}/dense/exlr8-extra-{s}.safetensors", .{ root, namespace[6..] });
    const dot = std.mem.indexOfScalar(u8, namespace, '.').?;
    const layer = namespace[dot + 2 ..];
    return if (std.mem.startsWith(u8, namespace, "experts."))
        std.fmt.allocPrint(a, "{s}/experts/exlr8-layer-{s}.index.safetensors", .{ root, layer })
    else
        std.fmt.allocPrint(a, "{s}/dense/exlr8-dense-{s}.safetensors", .{ root, layer });
}
