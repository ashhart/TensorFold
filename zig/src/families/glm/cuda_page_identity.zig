//! Content identities for TFQ files outside the safetensors index; the disk tier checks the pre-load descriptors.
const std = @import("std");
const core = @import("core");
const sys = @import("sys");
const Sha = std.crypto.hash.sha2.Sha256;
fn weight(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".tffpw") or std.mem.endsWith(u8, name, ".tffp5");
}
fn table(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "pw_") and std.mem.endsWith(u8, name, ".bin");
}
fn fingerprint(a: std.mem.Allocator, io: std.Io, dir: []const u8, content: bool) ![32]u8 {
    var h = Sha.init(.{});
    h.update(if (content) "glm-page-extra-weights-v1" else "glm-page-source-stamps-v1");
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const scratch = arena.allocator();
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    var weights: usize = 0;
    var tables: usize = 0;
    while (try it.next(io)) |entry| {
        if (!weight(entry.name) and !table(entry.name)) continue;
        weights += @intFromBool(weight(entry.name));
        tables += @intFromBool(table(entry.name));
        try names.append(scratch, try scratch.dupe(u8, entry.name));
    }
    if (weights == 0 or tables == 0) return error.PageDiskTfqSourcesMissing;
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    const root = if (content) try core.digest_cache.environmentRoot(a) else null;
    defer if (root) |r| a.free(r);
    const cache: core.digest_cache.Cache = .{ .root = root };
    for (names.items) |name| {
        const f = try d.openFile(io, name, .{});
        defer f.close(io);
        const len: u64 = name.len;
        h.update(std.mem.asBytes(&len));
        h.update(name);
        if (content) {
            // Reuse only a content-verified descriptor; a miss hashes all bytes and writes no cache record.
            const known = try cache.lookupFile(scratch, io, f);
            const digest = if (known) |k| k.value.sha256 else try sys.file_identity.hashFile(io, f, std.math.maxInt(u64));
            h.update(&digest);
        } else {
            const key = try core.digest_cache.Key.of(f, io);
            inline for (.{ "device", "inode", "size", "mtime", "ctime" }) |field| h.update(std.mem.asBytes(&@field(key, field)));
        }
    }
    return h.finalResult();
}
pub fn stamps(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![32]u8 {
    return fingerprint(a, io, dir, false);
}
/// Inactive orphan tables never activate TFQ or affect an ordinary checkpoint's namespace.
pub fn files(a: std.mem.Allocator, io: std.Io, dir: []const u8, active: bool) ![32]u8 {
    if (!active) {
        var h = Sha.init(.{});
        h.update("glm-page-no-extra-weights-v1");
        return h.finalResult();
    }
    return fingerprint(a, io, dir, true);
}
pub fn checked(a: std.mem.Allocator, io: std.Io, dir: []const u8, before: [32]u8) ![32]u8 {
    if (dir.len == 0 or !std.mem.eql(u8, &before, &(try stamps(a, io, dir)))) return error.PageDiskTfqSourcesChanged;
    const digest = try files(a, io, dir, true);
    if (!std.mem.eql(u8, &before, &(try stamps(a, io, dir)))) return error.PageDiskTfqSourcesChanged;
    return digest;
}
