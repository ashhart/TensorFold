//! Complete no-dump packs are immutable cache entries, published by one directory rename.
const std = @import("std");
const Io = std.Io;
const pio = @import("pack_io.zig");
const vocab = @import("proposal_table.zig").text;
const pack_names = [_][]const u8{ "pack.safetensors", "pack_mlx.safetensors", "pack_mtp_mlx.safetensors" };

pub fn requiredNames(has_mtp: bool) []const []const u8 {
    return if (has_mtp) pack_names[0..3] else pack_names[0..2];
}

fn builderHasMtp(builder: anytype) bool {
    const T = @TypeOf(builder);
    const Base = switch (@typeInfo(T)) {
        .pointer => |p| p.child,
        else => T,
    };
    return if (@hasField(Base, "has_mtp")) builder.has_mtp else true;
}

pub fn defaultRoot(gpa: std.mem.Allocator, home: []const u8) ![]u8 {
    if (home.len == 0 or !std.fs.path.isAbsolute(home)) return error.CacheHomeMissing;
    return std.fs.path.join(gpa, &.{ home, ".cache", "tensorfold", "packs" });
}

pub fn directory(gpa: std.mem.Allocator, root: []const u8, identity: []const u8) ![]u8 {
    return std.fs.path.join(gpa, &.{ root, &std.fmt.bytesToHex(pio.hashBytes(identity), .lower) });
}

pub fn ready(gpa: std.mem.Allocator, io: Io, dir: []const u8, identity: []const u8) !bool {
    return readyFor(gpa, io, dir, identity, true);
}

pub fn readyFor(gpa: std.mem.Allocator, io: Io, dir: []const u8, identity: []const u8, has_mtp: bool) !bool {
    for (requiredNames(has_mtp)) |name| {
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(path);
        if (!try pio.packReady(gpa, io, path, identity)) return false;
    }
    return true;
}

/// A lookup never creates a cache root, lock, output directory or weight pack.
pub fn lookup(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, cache_root: []const u8, identity: []const u8) !?[]u8 {
    return lookupFor(gpa, io, model_dir, cache_root, identity, true);
}

pub fn lookupFor(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, cache_root: []const u8, identity: []const u8, has_mtp: bool) !?[]u8 {
    const legacy = try std.fs.path.join(gpa, &.{ model_dir, "zig-pack" });
    defer gpa.free(legacy);
    if (try readyFor(gpa, io, legacy, identity, has_mtp) and try sourceReady(gpa, io, legacy, model_dir, has_mtp)) return try gpa.dupe(u8, legacy);
    const dir = try directory(gpa, cache_root, identity);
    errdefer gpa.free(dir);
    if (try readyFor(gpa, io, dir, identity, has_mtp) and try sourceReady(gpa, io, dir, model_dir, has_mtp)) return dir;
    gpa.free(dir);
    return null;
}

pub fn ensure(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, cache_root: []const u8, identity: []const u8, builder: anytype) ![]u8 {
    return ensureFor(gpa, io, model_dir, cache_root, identity, builderHasMtp(builder), builder);
}

pub fn ensureFor(gpa: std.mem.Allocator, io: Io, model_dir: []const u8, cache_root: []const u8, identity: []const u8, has_mtp: bool, builder: anytype) ![]u8 {
    if (try lookupFor(gpa, io, model_dir, cache_root, identity, has_mtp)) |dir| return dir;
    const dir = try directory(gpa, cache_root, identity);
    errdefer gpa.free(dir);
    try Io.Dir.cwd().createDirPath(io, cache_root);
    const lock_path = try std.fmt.allocPrint(gpa, "{s}.lock", .{dir});
    defer gpa.free(lock_path);
    const lock = try Io.Dir.cwd().createFile(io, lock_path, .{ .truncate = false, .lock = .exclusive });
    defer lock.close(io);
    // Every writer for this identity holds the persistent lock before touching its stale or final entries.
    try cleanStale(gpa, io, cache_root, std.fs.path.basename(dir));
    if (try readyFor(gpa, io, dir, identity, has_mtp) and try sourceReady(gpa, io, dir, model_dir, has_mtp)) return dir;
    var random: [16]u8 = undefined;
    var temp: []u8 = undefined;
    while (true) {
        io.random(&random);
        temp = try std.fmt.allocPrint(gpa, "{s}.part-{s}", .{ dir, &std.fmt.bytesToHex(random, .lower) });
        Io.Dir.cwd().createDir(io, temp, .default_dir) catch |err| {
            gpa.free(temp);
            if (err == error.PathAlreadyExists) continue;
            return err;
        };
        break;
    }
    defer gpa.free(temp);
    defer Io.Dir.cwd().deleteTree(io, temp) catch {};
    const path = try std.fs.path.join(gpa, &.{ temp, "draft_vocab.txt" });
    defer gpa.free(path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = vocab });
    try builder.build(gpa, io, model_dir, temp, path);
    if (!try readyFor(gpa, io, temp, identity, has_mtp) or !try sourceReady(gpa, io, temp, model_dir, has_mtp)) return error.IncompletePackBuild;
    for (requiredNames(has_mtp)) |name| try syncFile(gpa, io, temp, name);
    try syncFile(gpa, io, temp, "draft_vocab.txt");
    try Io.Dir.cwd().deleteTree(io, dir);
    try Io.Dir.cwd().renamePreserve(temp, .cwd(), dir, io);
    return dir;
}

fn syncFile(gpa: std.mem.Allocator, io: Io, dir: []const u8, name: []const u8) !void {
    const file_path = try std.fs.path.join(gpa, &.{ dir, name });
    defer gpa.free(file_path);
    const file = try Io.Dir.cwd().openFile(io, file_path, .{});
    defer file.close(io);
    try file.sync(io);
}

fn sourceReady(a: std.mem.Allocator, io: Io, dir: []const u8, model: []const u8, has_mtp: bool) !bool {
    for (requiredNames(has_mtp)) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        pio.checkKnownContentPath(a, io, path, model) catch |err| switch (err) {
            error.PackHasNoSource, error.PackSourceMismatch => return false,
            else => return err,
        };
    }
    return true;
}

fn cleanStale(gpa: std.mem.Allocator, io: Io, root: []const u8, key: []const u8) !void {
    var dir = try Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    const prefix = try std.fmt.allocPrint(gpa, "{s}.part-", .{key});
    defer gpa.free(prefix);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory or entry.name.len != prefix.len + 32 or !std.mem.startsWith(u8, entry.name, prefix)) continue;
        var valid = true;
        for (entry.name[prefix.len..]) |c| if (!std.ascii.isHex(c)) {
            valid = false;
            break;
        };
        if (valid) try dir.deleteTree(io, entry.name);
    }
}

test {
    _ = @import("pack_cache_test.zig");
}
