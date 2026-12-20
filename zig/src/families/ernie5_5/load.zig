//! ERNIE 5.5's model folder opened for loading: config.json read, every shard mapped, headers held to the weight map.
const std = @import("std");
const core = @import("core");
const synth = @import("synth.zig");

pub const config = synth.config;
pub const names = synth.names;
pub const fixture = @import("fixture.zig");
pub const config_edit = @import("config_edit.zig");

const Checkpoint = core.checkpoint.Checkpoint;

/// config.json's read limit, as Kolibri's.
const config_limit = 64 << 20;

/// `dir`/config.json parsed; a refusal names the file and its key in the log.
pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !config.Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(config_limit));
    defer gpa.free(text);
    var p: config.Problem = .{};
    return config.parse(gpa, text, &p) catch |e| {
        if (p.len > 0) std.log.err("{s}: {s}", .{ path, p.text() });
        return e;
    };
}

/// Every shard's header merged and held to the weight map; the lists live in `arena`.
pub fn checkHeaders(arena: std.mem.Allocator, c: *const config.Config, ck: *const Checkpoint) !names.Report {
    var all: core.safetensors.Header = .empty;
    for (ck.files.items) |f| try names.merge(arena, &all, f.names);
    return names.check(arena, c, all);
}

/// A folder whose config parsed and whose tensors are exactly the weight map's, mapped read-only.
pub const Folder = struct {
    config: config.Config,
    ck: Checkpoint,

    pub fn close(f: *Folder) void {
        core.checkpoint.cache.close(&f.ck);
    }
};

fn first(list: []const []const u8) []const u8 {
    return if (list.len == 0) "-" else list[0];
}

/// `dir` opened; a tensor missing, of another dtype or shape, or not in the map refuses it, the first of each named.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Folder {
    const c = try readConfig(gpa, io, dir);
    var ck = try Checkpoint.openModel(gpa, io, dir);
    errdefer ck.close();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const r = try checkHeaders(arena.allocator(), &c, &ck);
    if (!r.clean()) {
        std.log.err("{s}: {d} missing (first {s}), {d} of another dtype or shape (first {s}), {d} not in the weight map (first {s})", .{
            dir, r.missing.items.len, first(r.missing.items), r.wrong.items.len, first(r.wrong.items), r.unknown.items.len, first(r.unknown.items),
        });
        return error.WeightMap;
    }
    return .{ .config = c, .ck = ck };
}
