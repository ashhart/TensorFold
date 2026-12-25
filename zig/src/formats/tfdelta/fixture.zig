//! Two checkpoint folders for the pack tests, and what every pack between them must achieve.
const std = @import("std");
const core = @import("core");
const format = @import("format.zig");
const manifest = @import("manifest.zig");
const diffFolders = @import("diff.zig").diff;
const applyPack = @import("apply.zig").apply;
const Io = std.Io;
const t = std.testing;
const io = t.io;

pub const Entry = core.checkpoint_fixture.Entry;
pub const pack_name = "update.tfdelta";
pub const built_name = "built";

/// Bytes with no zero and no short period, the same on every host.
pub fn noise(comptime len: usize, seed: u8) [len]u8 {
    var out: [len]u8 = undefined;
    for (&out, 0..) |*byte, i| {
        const mixed: u8 = @truncate((i *% 167) ^ (i >> 3) ^ (i >> 7));
        byte.* = (mixed +% seed) | 1;
    }
    return out;
}

pub const Fixture = struct {
    tmp: t.TmpDir,
    old: Io.Dir,
    new: Io.Dir,

    pub fn init() !Fixture {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const old = try tmp.dir.createDirPathOpen(io, "old", .{});
        errdefer old.close(io);
        return .{ .tmp = tmp, .old = old, .new = try tmp.dir.createDirPathOpen(io, "new", .{}) };
    }

    pub fn deinit(self: *Fixture) void {
        self.old.close(io);
        self.new.close(io);
        self.tmp.cleanup();
    }

    /// One release and the next: tensors kept, tuned, renamed, moved, grown, new and gone, and files likewise.
    pub fn release(self: *Fixture) !void {
        const embed = noise(512, 1);
        const tuned = noise(256, 2);
        const moved = noise(256, 3);
        const head = noise(384, 4);
        const norm = noise(64, 5);
        try put(self.old, "config.json", "{\"model_type\":\"demo\",\"revision\":1}\n");
        try put(self.old, "notes.txt", "dropped by the next release\n");
        try putTensors(self.old, "model-00001-of-00002.safetensors", &.{
            .{ .name = "embed", .dtype = "BF16", .shape = &.{256}, .bytes = &embed },
            .{ .name = "expert.0", .dtype = "BF16", .shape = &.{128}, .bytes = &tuned },
            .{ .name = "expert.1", .dtype = "BF16", .shape = &.{128}, .bytes = &moved },
        });
        try putTensors(self.old, "model-00002-of-00002.safetensors", &.{
            .{ .name = "lm_head", .dtype = "BF16", .shape = &.{ 2, 96 }, .bytes = &head },
            .{ .name = "norm", .dtype = "F32", .shape = &.{16}, .bytes = &norm },
            .{ .name = "old_bias", .shape = &.{5}, .bytes = "biase" },
        });

        var tuned_next = tuned;
        tuned_next[10] ^= 1;
        tuned_next[201] ^= 0x80;
        var head_next: [512]u8 = noise(512, 9);
        @memcpy(head_next[0..head.len], &head);
        head_next[4] ^= 2;
        const extra = noise(48, 6);
        try put(self.new, "config.json", "{\"model_type\":\"demo\",\"revision\":2}\n");
        try putTensors(self.new, "model-00001-of-00002.safetensors", &.{
            .{ .name = "embed", .dtype = "BF16", .shape = &.{256}, .bytes = &embed },
            .{ .name = "expert.0", .dtype = "BF16", .shape = &.{128}, .bytes = &tuned_next },
        });
        try putTensors(self.new, "model-00002-of-00002.safetensors", &.{
            .{ .name = "lm_head", .dtype = "BF16", .shape = &.{ 2, 128 }, .bytes = &head_next },
            .{ .name = "final_norm", .dtype = "F32", .shape = &.{16}, .bytes = &norm },
            .{ .name = "expert.1", .dtype = "BF16", .shape = &.{128}, .bytes = &moved },
            .{ .name = "extra", .dtype = "F16", .shape = &.{24}, .bytes = &extra },
        });
        try put(self.new, "tensors/readme.txt", "new folder\n");
    }

    /// Diffs the folders, checks that applying the pack rebuilds `new` byte for byte, and returns the open pack.
    pub fn expectExact(self: *Fixture) !format.Pack {
        const summary = try diffFolders(t.allocator, io, self.old, self.new, self.tmp.dir, pack_name);
        var pack = try self.open(pack_name);
        errdefer pack.close(io);
        try t.expectEqualSlices(u8, &summary.id, &pack.id);
        try t.expectEqualSlices(u8, &summary.source, &pack.header.source);
        const tallies = [_]format.Tally{ summary.copied, summary.patched, summary.added, summary.dropped };
        for (std.enums.values(format.Kind), tallies) |kind, tally| try t.expectEqual(pack.tally(kind), tally);
        const report = try applyPack(t.allocator, io, &pack, summary.target, self.old, self.tmp.dir, built_name, null);
        try t.expectEqual(summary.target_bytes, report.bytes);
        var built = try self.tmp.dir.openDir(io, built_name, .{});
        defer built.close(io);
        try expectSame(self.new, built);
        const digest = try manifest.digestOf(t.allocator, io, built);
        try t.expectEqualSlices(u8, &summary.target, &digest);
        return pack;
    }

    pub fn open(self: *Fixture, name: []const u8) !format.Pack {
        return format.Pack.open(t.allocator, io, self.tmp.dir, name);
    }

    pub fn read(self: *Fixture, name: []const u8) ![]u8 {
        return self.tmp.dir.readFileAlloc(io, name, t.allocator, .limited(1 << 24));
    }
};

pub fn put(dir: Io.Dir, path: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(path)) |folder| try dir.createDirPath(io, folder);
    try dir.writeFile(io, .{ .sub_path = path, .data = data });
}

pub fn putTensors(dir: Io.Dir, path: []const u8, entries: []const Entry) !void {
    try core.checkpoint_fixture.write(t.allocator, io, dir, path, entries);
}

/// The same files with the same bytes.
pub fn expectSame(want: Io.Dir, got: Io.Dir) !void {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const want_paths = try manifest.paths(a, io, want, null);
    const got_paths = try manifest.paths(a, io, got, null);
    try t.expectEqual(want_paths.len, got_paths.len);
    for (want_paths, got_paths) |want_path, got_path| {
        try t.expectEqualStrings(want_path, got_path);
        const want_bytes = try want.readFileAlloc(io, want_path, a, .limited(1 << 24));
        const got_bytes = try got.readFileAlloc(io, got_path, a, .limited(1 << 24));
        try t.expectEqualSlices(u8, want_bytes, got_bytes);
    }
}

/// The op that makes, or drops, the named tensor.
pub fn opNamed(pack: format.Pack, name: []const u8) !format.Op {
    for (pack.contents.ops) |op| if (std.mem.eql(u8, op.name, name)) return op;
    return error.NoSuchTensor;
}
