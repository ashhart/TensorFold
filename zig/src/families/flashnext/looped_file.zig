//! Own a validated Looped v3 sidecar and adapter header, with the actual file digest bound before any device load.
const std = @import("std");
const core = @import("core");
const config = @import("looped_config.zig");
const schema = @import("looped_adapter.zig");

pub const Error = error{AdapterDigestMismatch};

pub const Owned = struct {
    arena: std.heap.ArenaAllocator,
    adapter: config.Adapter,
    loops: usize,
    metadata: core.safetensors.Metadata,

    pub fn deinit(o: *Owned) void {
        o.metadata.deinit();
        o.arena.deinit();
        o.* = undefined;
    }
};

fn verifyDigest(io: std.Io, path: []const u8, expected: []const u8) !void {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = try file.length(io);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [1024 * 1024]u8 = undefined;
    var at: u64 = 0;
    while (at < size) {
        const n = try file.readPositionalAll(io, &buf, at);
        if (n == 0) return error.AdapterDigestMismatch;
        hash.update(buf[0..n]);
        at += n;
    }
    if (try file.length(io) != size) return error.AdapterDigestMismatch;
    var got: [32]u8 = undefined;
    hash.final(&got);
    var want: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&want, expected) catch return error.BadAdapterConfig;
    if (!std.mem.eql(u8, &got, &want)) return error.AdapterDigestMismatch;
}

/// `dir` contains ckpt_final.json and ckpt_final.safetensors; requested 0 selects the checkpoint default.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, requested: usize) !Owned {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const json_path = try std.fs.path.join(a, &.{ dir, "ckpt_final.json" });
    const weights_path = try std.fs.path.join(a, &.{ dir, "ckpt_final.safetensors" });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, json_path, a, .limited(1 << 20));
    var parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{ .duplicate_field_behavior = .@"error" });
    defer parsed.deinit();
    var adapter = try config.parseAdapter(parsed.value);
    adapter.sha256 = try a.dupe(u8, adapter.sha256);
    const loops = try config.passes(adapter, requested);
    try verifyDigest(io, weights_path, adapter.sha256);
    var metadata = try core.safetensors.Metadata.read(gpa, io, weights_path);
    errdefer metadata.deinit();
    try schema.check(adapter, .{}, &metadata.names);
    return .{ .arena = arena, .adapter = adapter, .loops = loops, .metadata = metadata };
}

test "looped Flash Next file: an explicitly selected real adapter passes digest and schema together" {
    const path = std.c.getenv("TF_LOOPED_ADAPTER_DIR") orelse return error.SkipZigTest;
    var owned = try load(std.testing.allocator, std.testing.io, std.mem.span(path), 0);
    defer owned.deinit();
    try std.testing.expectEqual(@as(usize, 2), owned.loops);
    try std.testing.expectEqual(@as(usize, 863), owned.metadata.names.count());
    try std.testing.expectEqualStrings("43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81", owned.adapter.sha256);
}
