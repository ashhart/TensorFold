//! GLM TP checkpoint identity, including the sidecars outside the safetensors index.
const std = @import("std");
const cuda = @import("cuda");
const ranks = @import("cuda_ranks.zig");

/// TP1 and non-TFQ keep the original identity; all TFQ formats use the loader's detection result.
pub fn of(a: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, is_tfq: bool) ![32]u8 {
    const base = try ranks.artifact(a, io, dir);
    if (!is_tfq or world == 1) return base;
    return sidecarIdentity(a, io, dir, base);
}

fn sidecarIdentity(a: std.mem.Allocator, io: std.Io, dir: []const u8, base: [32]u8) ![32]u8 {
    const root = try @import("core").digest_cache.environmentRoot(a);
    defer if (root) |path| a.free(path);
    const cache: @import("core").digest_cache.Cache = .{ .root = root };
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update("GLM-TFQ-TP-v2");
    hash.update(&base);
    for ([_][]const u8{ "pw_v3_tables.bin", "pw_v4_e8p_tables.bin", "pw_v5_tables.bin" }) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        try hashSidecar(a, io, cache, &hash, path);
    }
    const paths = try listSidecars(a, io, dir);
    defer cuda.tfq3_format.freePaths(a, paths);
    for (paths) |path| try hashSidecar(a, io, cache, &hash, path);
    return hash.finalResult();
}

fn listSidecars(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![][]u8 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var paths: std.ArrayList([]u8) = .empty;
    errdefer {
        for (paths.items) |path| a.free(path);
        paths.deinit(a);
    }
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".tffpw") and !std.mem.endsWith(u8, entry.name, ".tffp5") and !std.mem.endsWith(u8, entry.name, ".tffp6")) continue;
        const path = try std.fs.path.join(a, &.{ dir, entry.name });
        errdefer a.free(path);
        try paths.append(a, path);
    }
    std.mem.sort([]u8, paths.items, {}, struct {
        fn less(_: void, x: []u8, y: []u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.less);
    return paths.toOwnedSlice(a);
}

fn hashSidecar(a: std.mem.Allocator, io: std.Io, cache: @import("core").digest_cache.Cache, hash: *std.crypto.hash.sha2.Sha256, path: []const u8) !void {
    const item = try cache.get(a, io, path, false, SidecarHash{ .io = io });
    const name = std.fs.path.basename(path);
    const n: u64 = name.len;
    hash.update(std.mem.asBytes(&n));
    hash.update(name);
    hash.update(&item.value.sha256);
}

const SidecarHash = struct {
    io: std.Io,

    pub fn read(self: SidecarHash, file: std.Io.File, size: u64) !@import("core").digest_cache.Value {
        var buffer: [256 * 1024]u8 = undefined;
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        var pos: u64 = 0;
        while (pos < size) {
            const count: usize = @intCast(@min(size - pos, buffer.len));
            if (try file.readPositionalAll(self.io, buffer[0..count], pos) != count) return error.ShortTfq3File;
            hash.update(buffer[0..count]);
            pos += count;
        }
        return .{ .sha256 = hash.finalResult() };
    }
};

test "CUDA TFQ3: TP sidecar content and membership bind rank and cache identity without a folder-name dependency" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pw_v3_tables.bin", .data = "synthetic table identity" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "layer_03.tffpw", .data = "synthetic expert identity" });
    const before = try sidecarIdentity(std.testing.allocator, std.testing.io, dir, @splat(0));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "layer_03.tffpw", .data = "SYNTHETIC expert identity" });
    const after = try sidecarIdentity(std.testing.allocator, std.testing.io, dir, @splat(0));
    try std.testing.expect(!std.mem.eql(u8, &before, &after));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "layer_04.tffpw", .data = "another expert identity" });
    const added = try sidecarIdentity(std.testing.allocator, std.testing.io, dir, @splat(0));
    try std.testing.expect(!std.mem.eql(u8, &added, &after));
}

test {
    _ = @import("cuda_checkpoint_identity_test.zig");
}
