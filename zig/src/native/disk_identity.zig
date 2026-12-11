//! What a kept state on disk is read under: a checkpoint's files and stamps, the OS build and the chip.
const std = @import("std");
const api = @import("engine_api");
const digests = @import("tensorfold").digest_cache;
const Allocator = std.mem.Allocator;
const checkpoint_files = @import("tensorfold").disk_checkpoint_identity;
pub const tfq3_table_bytes = checkpoint_files.tfq3_table_bytes;
pub const promptFiles = checkpoint_files.promptFiles;
pub const checkpoint = checkpoint_files.checkpoint;

/// This Mac's OS build and chip: a macOS update or another chip can compile a kernel to other bits.
pub fn machine(h: anytype, chip: []const u8) void {
    var os: [64]u8 = undefined;
    h.update(api.prompt_imprint.osBuild(&os));
    h.update(chip);
}

/// The family/backend's reviewed profile values; tests can supply a registry row and an isolated environment.
pub const Profile = struct {
    family: []const u8,
    backend: []const u8,
    entries: []const api.profile.Entry = &api.profile.entries,
    environment: *const fn ([:0]const u8) ?[:0]const u8 = processEnvironment,

    fn processEnvironment(name: [:0]const u8) ?[:0]const u8 {
        return if (std.c.getenv(name)) |value| std.mem.span(value) else null;
    }
};

/// Only applicable non-identical entries partition kept state; defaults and `on_with` resolve before values are hashed.
pub fn profile(h: anytype, p: Profile) void {
    var began = false;
    for (p.entries) |e| {
        if (e.class == .identical or !e.applies(p.family, p.backend)) continue;
        if (!began) {
            field(h, "profile-values-v1");
            field(h, p.family);
            field(h, p.backend);
            began = true;
        }
        field(h, e.name());
        field(h, @tagName(e.class));
        if (e.members) |members| {
            for (members) |member| {
                if (!member.applies(p.family)) continue;
                field(h, member.name);
                valueField(h, member.syntax, p.environment(member.name));
            }
            continue;
        }
        const value = e.served(p.environment(e.name()), if (e.on_with) |w| p.environment(@tagName(w)) else null) orelse e.stable;
        if (e.report_values != null) {
            field(h, if (value != null) "explicit" else "default");
            field(h, value orelse "");
            continue;
        }
        valueField(h, e.syntax, value);
    }
}

fn valueField(h: anytype, syntax: api.profile.Syntax, value: ?[]const u8) void {
    switch (syntax) {
        .one => field(h, if (value != null and std.mem.eql(u8, value.?, "1")) "1" else "0"),
        .auto => field(h, value orelse "auto"),
        .count => {
            const count = std.fmt.parseInt(u64, value orelse "0", 10) catch {
                field(h, "invalid-count");
                field(h, value.?);
                return;
            };
            var bytes: [8]u8 = undefined;
            std.mem.writeInt(u64, &bytes, count, .little);
            field(h, &bytes);
        },
        .present => {
            field(h, if (value != null) "explicit" else "default");
            field(h, value orelse "");
        },
        .not_zero => field(h, if (value != null and !std.mem.eql(u8, value.?, "0")) "1" else "0"),
    }
}

fn field(h: anytype, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, @intCast(bytes.len), .little);
    h.update(&len);
    h.update(bytes);
}

/// A persisted serving namespace extends its probe identity with the checkpoint at the current open.
pub fn scoped(a: Allocator, io: std.Io, dir: []const u8, legacy: u64) !u64 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var h = std.hash.Wyhash.init(0x70657273);
    h.update("kept-checkpoint-v1");
    h.update(std.mem.asBytes(&legacy));
    try checkpoint(&h, arena.allocator(), io, dir);
    try @import("sys").file_identity.current(&h, arena.allocator(), io);
    return h.final();
}

/// Stable serving namespaces require verified content; unknown copies can serve with optional state kept cold.
pub fn scopedVerified(a: Allocator, io: std.Io, dir: []const u8, legacy: u64) !u64 {
    const root = try digests.environmentRoot(a);
    defer if (root) |r| a.free(r);
    return scopedVerifiedWithCache(a, io, dir, legacy, root);
}
pub fn scopedVerifiedWithCache(a: Allocator, io: std.Io, dir: []const u8, legacy: u64, root: ?[]const u8) !u64 {
    var h = std.hash.Wyhash.init(0x70657273);
    h.update("kept-verified-checkpoint-v2");
    h.update(std.mem.asBytes(&legacy));
    try checkpoint_files.checkpointWithCache(&h, a, io, dir, root, true);
    try @import("sys").file_identity.current(&h, a, io);
    return h.final();
}
