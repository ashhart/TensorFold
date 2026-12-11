//! A GLM-5.3 MLX folder read for admission: config.json and each shard's header, no tensor byte mapped or read.
const std = @import("std");
const st = @import("../../core/safetensors.zig");
const shards = @import("../../core/checkpoint.zig");
const cfg = @import("config.zig");
const map = @import("map.zig");

pub const Pack = struct {
    arena: std.heap.ArenaAllocator,
    /// The shape, with the MTP layer counted only when the folder holds the head and drafts are on.
    config: cfg.Config,
    /// Every shard's header entries under one namespace; offsets are each shard's own.
    entries: st.Header,
    report: map.Report,
    files: usize,

    /// The named reason the family refuses this folder, or nothing: the pack is GLM-5.3 at mlx-q4g64.
    pub fn admit(p: *const Pack, o: map.Options) map.Refusal!void {
        return p.report.refusal(o) orelse {};
    }

    pub fn deinit(p: *Pack) void {
        p.arena.deinit();
        p.* = undefined;
    }
};

/// `dir`'s config (a shape or width the family does not take is an error here) and its headers against the map.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: map.Options) !Pack {
    const config = try cfg.read(gpa, io, dir);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const files = try shards.shardFiles(gpa, io, dir);
    defer shards.freeShardFiles(gpa, files);
    var entries: st.Header = .empty;
    for (files) |path| {
        var one = try st.Metadata.read(gpa, io, path);
        defer one.deinit();
        try entries.ensureUnusedCapacity(a, one.names.count());
        for (one.names.keys(), one.names.values()) |name, entry| {
            const slot = entries.getOrPutAssumeCapacity(name);
            if (slot.found_existing) return error.DuplicateGlmTensor;
            slot.key_ptr.* = try a.dupe(u8, name);
            slot.value_ptr.* = entry;
        }
    }
    const report = try map.check(a, &config, entries, o);
    return .{ .arena = arena, .config = try cfg.headed(config, report.head), .entries = entries, .report = report, .files = files.len };
}

fn listed(a: std.mem.Allocator, names: []const []const u8) ![]const u8 {
    if (names.len == 0) return "";
    if (names.len == 1) return names[0];
    return std.fmt.allocPrint(a, "{s} and {d} more", .{ names[0], names.len - 1 });
}

/// What the server says for `e` from `open` or `admit` on `dir`; `report` gives a tensor refusal its names.
pub fn sentence(a: std.mem.Allocator, dir: []const u8, e: anyerror, report: ?*const map.Report) ![]const u8 {
    const names: []const []const u8 = if (report) |r| switch (e) {
        error.UnsupportedGlmQuantization, error.MissingGlmTensor, error.UnexpectedGlmTensor, error.UnknownGlmTensor => |x| r.names(x),
        else => &.{},
    } else &.{};
    const which = try listed(a, names);
    const only = "GLM-5.3 on MLX weights is read at 4 bits in groups of 64 (" ++ cfg.format ++ ") and nothing else";
    return switch (e) {
        error.NotGlmMoeDsa => std.fmt.allocPrint(a, "{s} is not a glm_moe_dsa checkpoint", .{dir}),
        error.NotMlxAffine => std.fmt.allocPrint(a, "{s}'s config.json has no MLX affine quantization block: " ++ only, .{dir}),
        error.UnsupportedGlmQuantization => if (names.len == 0) std.fmt.allocPrint(a, "{s}'s config.json names another width: " ++ only, .{dir}) else std.fmt.allocPrint(a, "{s} stores {s}: " ++ only, .{ dir, which }),
        error.UnsupportedGlmShape, error.UnsupportedRope, error.BadConfig => std.fmt.allocPrint(a, "{s}'s config.json is not GLM-5.3's shape ({s})", .{ dir, @errorName(e) }),
        error.MissingGlmTensor => std.fmt.allocPrint(a, "{s} has no tensor {s}", .{ dir, which }),
        error.UnexpectedGlmTensor => std.fmt.allocPrint(a, "{s} holds {s} in a dtype or shape GLM-5.3's config does not give", .{ dir, which }),
        error.UnknownGlmTensor => std.fmt.allocPrint(a, "{s} holds a tensor GLM-5.3's weight map does not name: {s}", .{ dir, which }),
        error.GlmMtpHeadMissing => std.fmt.allocPrint(a, "drafts are on but {s} has no GLM-5.3 MTP head under mtp.* names: serve it with --no-drafts, or the folder that holds the head", .{dir}),
        else => std.fmt.allocPrint(a, "the native GLM-5.3 (MLX affine) engine cannot load {s} ({s})", .{ dir, @errorName(e) }),
    };
}
