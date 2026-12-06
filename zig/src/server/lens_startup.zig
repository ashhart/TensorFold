//! --record-lens at startup: the served model's facts, then the lens header checked against them.
const std = @import("std");
const jl = @import("core").jacobian_lens;
const hub = @import("hub.zig");
const config = @import("checkpoint_config");
const Allocator = std.mem.Allocator;

/// The served checkpoint's identity and text shape: the lens may not name another.
pub const Facts = struct { model_id: ?[]const u8, revision: ?[]const u8, hidden: u32, layers: u32 };

/// Reads `path`'s header only, refusing a lens fitted for another model, revision, width or layer range.
pub fn load(a: Allocator, io: std.Io, path: []const u8, target: []const u8, dir: []const u8) !jl.Lens {
    var problem: []const u8 = "";
    const bytes = (try config.read(a, io, dir, &problem)) orelse return error.LensModelUnreadable;
    defer a.free(bytes);
    const facts = try factsOf(a, bytes, target, dir);
    defer if (facts.model_id) |id| a.free(id);
    defer if (facts.revision) |r| a.free(r);
    return jl.load(a, io, path, .{ .model_id = facts.model_id, .revision = facts.revision, .hidden = facts.hidden, .layers = facts.layers });
}

fn factsOf(a: Allocator, bytes: []const u8, target: []const u8, dir: []const u8) !Facts {
    var parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return error.LensModelUnreadable;
    defer parsed.deinit();
    if (parsed.value != .object) return error.LensModelUnreadable;
    const text = if (parsed.value.object.get("text_config")) |t| if (t == .object) t else parsed.value else parsed.value;
    const hidden = integer(text.object.get("hidden_size")) orelse return error.LensModelUnreadable;
    const layers = integer(text.object.get("num_hidden_layers")) orelse return error.LensModelUnreadable;
    return .{
        .model_id = if (hub.isRepoId(target)) try a.dupe(u8, target) else try repoFromCache(a, dir),
        .revision = if (snapshotRevision(dir)) |r| try a.dupe(u8, r) else null,
        .hidden = std.math.cast(u32, hidden) orelse return error.LensModelUnreadable,
        .layers = std.math.cast(u32, layers) orelse return error.LensModelUnreadable,
    };
}

fn integer(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(u64, i),
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

/// An HF cache path's owner/name (`.../models--org--name/snapshots/<rev>`), null for another folder.
fn repoFromCache(a: Allocator, dir: []const u8) !?[]const u8 {
    const marker = "models--";
    const at = std.mem.lastIndexOf(u8, dir, marker) orelse return null;
    const rest = dir[at + marker.len ..];
    const end = std.mem.indexOfAny(u8, rest, "/\\") orelse rest.len;
    const name = rest[0..end];
    const split = std.mem.indexOf(u8, name, "--") orelse return null;
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ name[0..split], name[split + 2 ..] });
}

/// The commit a HF cache snapshot directory is named for (40 or 64 lowercase hex).
fn snapshotRevision(dir: []const u8) ?[]const u8 {
    const name = std.fs.path.basename(dir);
    const parent = std.fs.path.basename(std.fs.path.dirname(dir) orelse "");
    if (!std.mem.eql(u8, parent, "snapshots") or (name.len != 40 and name.len != 64)) return null;
    for (name) |ch| if (!(std.ascii.isDigit(ch) or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F'))) return null;
    return name;
}

/// The startup refusal in words; null when `e` is not a lens or model-fact error.
pub fn reason(e: anyerror) ?[]const u8 {
    if (jl.reason(e)) |why| return why;
    return switch (e) {
        error.LensModelUnreadable => "the served checkpoint's config.json names no text hidden size or layer count",
        else => null,
    };
}

test "a snapshot revision accepts uppercase hex" {
    const rev = "ABCDEF0123456789ABCDEF0123456789ABCDEF01";
    const path = "cache/models--Org--Model/snapshots/" ++ rev;
    try std.testing.expectEqualStrings(rev, snapshotRevision(path).?);
}
