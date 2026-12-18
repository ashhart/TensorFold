//! The MCP tune tools: `tensorfold tune`'s catalog, saved profiles, profile checks and resets, with its JSON.
const std = @import("std");
const json = @import("json");
const mcp = @import("mcp.zig");
const tools = @import("mcp_tools.zig");
const tune_catalog = @import("sys").tune_catalog;
const tune_profile = @import("core").tune_profile;
const Allocator = std.mem.Allocator;

pub const backend_choices: []const []const u8 = &.{ "all", "cuda", "metal", "hip" };

/// tune_catalog: `tensorfold tune --catalog [--backend B] [--all] --json`'s document, as text and as structure.
pub fn catalog(a: Allocator, backend: ?[]const u8, all: bool) !*json.Object {
    const scope = tune_catalog.parseBackend(backend orelse "all") orelse return tools.failed(a, "tune_catalog: backend must be one of all, cuda, metal or hip", .{});
    return document(a, try tune_catalog.catalogJson(a, scope, all));
}

/// tune_show: one saved profile under this home, as `tensorfold tune --show --json` prints it.
pub fn show(c: *mcp.Call, device: []const u8, checkpoint: []const u8) !*json.Object {
    const a = c.a;
    if (!tune_profile.isSafeSegment(device) or !tune_profile.isSafeSegment(checkpoint))
        return tools.failed(a, "tune_show: invalid device fingerprint or checkpoint id", .{});
    var prof = tune_profile.load(a, c.ctx().io, c.ctx().home, device, checkpoint) catch |e| {
        if (e == error.OutOfMemory) return e;
        return tools.failed(a, "tune_show: cannot load profile ({s})", .{@errorName(e)});
    };
    defer prof.deinit(a);
    return document(a, try tune_profile.formatJson(a, prof));
}

/// tune_verify: `--verify-profile --json`'s verdict for an absolute path; a failing profile is an answer, not an error.
pub fn verify(c: *mcp.Call, path: []const u8) !*json.Object {
    var parts = std.mem.tokenizeAny(u8, path, "/\\");
    const dotdot = while (parts.next()) |part| {
        if (std.mem.eql(u8, part, "..")) break true;
    } else false;
    if (!std.fs.path.isAbsolute(path) or dotdot) return tools.failed(c.a, "tune_verify: path must be an absolute path to a profile JSON file, without ..", .{});
    const v = tune_profile.verifyAtPath(c.a, c.ctx().io, path);
    if (!v.valid and std.mem.eql(u8, v.detail, "OutOfMemory")) return error.OutOfMemory;
    return document(c.a, try tune_profile.verdictJson(c.a, v, path));
}

/// tune_reset: removes one profile, one device's profiles or all of them, and only with confirm set to true.
pub fn reset(c: *mcp.Call, device: ?[]const u8, checkpoint: ?[]const u8, confirm: bool) !*json.Object {
    const a = c.a;
    if (!confirm) return tools.failed(a, "tune_reset deletes saved tune profiles: call it again with confirm set to true", .{});
    if (checkpoint != null and device == null) return tools.failed(a, "tune_reset: checkpoint needs device", .{});
    for ([_]?[]const u8{ device, checkpoint }) |seg| if (seg) |s| if (!tune_profile.isSafeSegment(s))
        return tools.failed(a, "tune_reset: invalid device fingerprint or checkpoint id", .{});
    const home = c.ctx().home;
    const io = c.ctx().io;
    const scope: []const u8 = if (checkpoint != null) "profile" else if (device != null) "device" else "all";
    const removed = if (checkpoint) |ckpt| try tune_profile.remove(a, io, home, device.?, ckpt) else blk: {
        const dir = if (device) |dev| try tune_profile.deviceDir(a, home, dev) else try tune_profile.tuneRootDir(a, home);
        break :blk try tune_profile.removeTreeIfPresent(io, dir);
    };
    const what = if (checkpoint) |ckpt| try std.fmt.allocPrint(a, "{s}/{s}", .{ device.?, ckpt }) else device orelse "all tune profiles";
    const o = try json.newObject(a);
    try o.put(a, "removed", .{ .bool = removed });
    try o.put(a, "scope", .{ .string = scope });
    try o.put(a, "device", tools.optString(device));
    try o.put(a, "checkpoint", tools.optString(checkpoint));
    return tools.answered(a, try std.fmt.allocPrint(a, "{s}: {s}", .{ if (removed) "removed" else "not found", what }), o);
}

/// The CLI's JSON bytes as the tool's text, and the same document as its structured content.
fn document(a: Allocator, text: []const u8) !*json.Object {
    const v = switch (try json.parse(a, text)) {
        .ok => |v| v,
        .err => unreachable, // std.json wrote it
    };
    return tools.answered(a, text, v.object);
}
