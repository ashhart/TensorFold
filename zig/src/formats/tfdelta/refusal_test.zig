//! What must never make a checkpoint: a damaged pack, another base, another target, or a name already taken.
const std = @import("std");
const builtin = @import("builtin");
const applyPack = @import("apply.zig").apply;
const diffFolders = @import("diff.zig").diff;
const fixture = @import("fixture.zig");
const format = @import("format.zig");
const manifest = @import("manifest.zig");
const publish = @import("files.zig").publish;
const Fixture = fixture.Fixture;
const t = std.testing;
const io = t.io;
const staging_name = "." ++ fixture.built_name ++ ".partial";

fn expectNothingBuilt(f: *Fixture) !void {
    for ([_][]const u8{ fixture.built_name, staging_name }) |name| {
        try t.expectError(error.FileNotFound, f.tmp.dir.statFile(io, name, .{ .follow_symlinks = false }));
    }
}

/// `apply` gives `want`, removes everything it wrote and leaves the source as it was. A wrong base names its file.
fn expectRefused(f: *Fixture, pack: *const format.Pack, want: anyerror) !void {
    const before = try manifest.digestOf(t.allocator, io, f.old);
    var wrong: []const u8 = "";
    try t.expectError(want, applyPack(t.allocator, io, pack, pack.header.target, f.old, f.tmp.dir, fixture.built_name, &wrong));
    try t.expectEqualStrings(if (want == error.WrongBase) shard else "", wrong);
    try expectNothingBuilt(f);
    const after = try manifest.digestOf(t.allocator, io, f.old);
    try t.expectEqualSlices(u8, &before, &after);
}

const shard = "model-00001-of-00002.safetensors";

test "a base with one wrong bit, another size or a missing file is refused" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    _ = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, fixture.pack_name);
    var pack = try f.open(fixture.pack_name);
    defer pack.close(io);
    const good = try f.old.readFileAlloc(io, shard, t.allocator, .limited(1 << 20));
    defer t.allocator.free(good);
    const bad = try t.allocator.dupe(u8, good);
    defer t.allocator.free(bad);
    // The tensor table, then a kept, a patched and a moved tensor.
    const data = good.len - 1024;
    for ([_]usize{ 20, data + 100, data + 512 + 50, data + 768 + 3 }) |at| {
        bad[at] ^= 1;
        try fixture.put(f.old, shard, bad);
        try expectRefused(&f, &pack, error.WrongBase);
        bad[at] ^= 1;
    }
    try fixture.put(f.old, shard, good[0 .. good.len - 1]);
    try expectRefused(&f, &pack, error.WrongBase);
    try f.old.deleteFile(io, shard);
    try expectRefused(&f, &pack, error.WrongBase);

    try fixture.put(f.old, shard, good);
    _ = try applyPack(t.allocator, io, &pack, pack.header.target, f.old, f.tmp.dir, fixture.built_name, null);
}

test "a base that differs only where no op reads still gives the exact target" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    const summary = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, fixture.pack_name);
    var pack = try f.open(fixture.pack_name);
    defer pack.close(io);
    try f.old.deleteFile(io, "notes.txt");
    _ = try applyPack(t.allocator, io, &pack, summary.target, f.old, f.tmp.dir, fixture.built_name, null);
    const built = try f.tmp.dir.openDir(io, fixture.built_name, .{});
    defer built.close(io);
    try fixture.expectSame(f.new, built);
}

/// Neither opening nor applying these bytes may work.
fn expectDamaged(f: *Fixture, bytes: []const u8) !void {
    try fixture.put(f.tmp.dir, "damaged.tfdelta", bytes);
    var pack = f.open("damaged.tfdelta") catch |err| switch (err) {
        error.NotDeltaPack, error.UnsupportedPackVersion, error.IndexTooLarge, error.CorruptPack => return,
        else => return err,
    };
    defer pack.close(io);
    try t.expectError(error.CorruptPack, pack.checkPayloads(t.allocator, io));
    const got = applyPack(t.allocator, io, &pack, pack.header.target, f.old, f.tmp.dir, fixture.built_name, null);
    try t.expectError(error.CorruptPack, got);
    try expectNothingBuilt(f);
}

test "every flipped bit, every truncation and a trailing byte are refused" {
    var f = try Fixture.init();
    defer f.deinit();
    var patched = fixture.noise(40, 1);
    try fixture.put(f.old, "a.bin", &patched);
    patched[9] ^= 0x20;
    try fixture.put(f.new, "a.bin", &patched);
    try fixture.put(f.new, "b.bin", "added");
    _ = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, fixture.pack_name);
    const bytes = try f.read(fixture.pack_name);
    defer t.allocator.free(bytes);
    for (0..bytes.len) |i| {
        for (0..8) |bit| {
            errdefer std.debug.print("byte {d}, bit {d}\n", .{ i, bit });
            const mask = @as(u8, 1) << @intCast(bit);
            bytes[i] ^= mask;
            try expectDamaged(&f, bytes);
            bytes[i] ^= mask;
        }
    }
    for (0..bytes.len) |len| try expectDamaged(&f, bytes[0..len]);
    const longer = try std.mem.concat(t.allocator, u8, &.{ bytes, "\x00" });
    defer t.allocator.free(longer);
    try expectDamaged(&f, longer);
}

test "another target and a taken name are refused, and what is there stays" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    const summary = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, fixture.pack_name);
    var pack = try f.open(fixture.pack_name);
    defer pack.close(io);
    const out = f.tmp.dir;
    const other = try manifest.digestOf(t.allocator, io, f.old);
    try t.expectError(error.WrongTarget, applyPack(t.allocator, io, &pack, other, f.old, out, fixture.built_name, null));
    for ([_][]const u8{ "", "..", "../built", ".built", "sub/built" }) |name| {
        try t.expectError(error.UnsupportedPath, applyPack(t.allocator, io, &pack, summary.target, f.old, out, name, null));
    }
    try expectNothingBuilt(&f);

    const taken = [_]struct { []const u8, anyerror }{
        .{ staging_name, error.StagingExists },
        .{ fixture.built_name, error.DestinationExists },
    };
    for (taken) |case| {
        const folder, const refusal = case;
        const mine = try std.fs.path.join(t.allocator, &.{ folder, "mine.txt" });
        defer t.allocator.free(mine);
        try fixture.put(out, mine, "mine");
        const got = applyPack(t.allocator, io, &pack, summary.target, f.old, out, fixture.built_name, null);
        try t.expectError(refusal, got);
        const kept = try f.read(mine);
        defer t.allocator.free(kept);
        try t.expectEqualStrings("mine", kept);
    }
}

test "a pack's own payloads read back clean, and a leftover shows before anything is read" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    _ = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, fixture.pack_name);
    var pack = try f.open(fixture.pack_name);
    defer pack.close(io);
    try pack.checkPayloads(t.allocator, io);

    // An empty checkpoint would be refused too, so the leftover was looked for first.
    var empty = try f.tmp.dir.createDirPathOpen(io, "empty", .{});
    defer empty.close(io);
    try fixture.put(f.tmp.dir, ".next.tfdelta.partial", "left by a stopped run");
    try t.expectError(error.StagingExists, diffFolders(t.allocator, io, empty, f.new, f.tmp.dir, "next.tfdelta"));
    const kept = try f.read(".next.tfdelta.partial");
    defer t.allocator.free(kept);
    try t.expectEqualStrings("left by a stopped run", kept);
}

test "publishing never replaces what took the name at the last moment" {
    var f = try Fixture.init();
    defer f.deinit();
    const out = f.tmp.dir;
    try fixture.put(out, "staged.bin", "new");
    try fixture.put(out, "taken.bin", "mine");
    try t.expectError(error.DestinationExists, publish(io, out, "staged.bin", "taken.bin"));
    // A plain rename replaces an empty folder. Windows words its refusal differently.
    if (builtin.os.tag != .windows) {
        try fixture.put(out, "staged/config.json", "{}");
        try out.createDir(io, "taken", .default_dir);
        try t.expectError(error.DestinationExists, publish(io, out, "staged", "taken"));
        _ = try out.statFile(io, "staged/config.json", .{});
    }
    _ = try publish(io, out, "staged.bin", "free.bin");
    try t.expectError(error.FileNotFound, out.statFile(io, "staged.bin", .{}));
    for ([_][]const u8{ "taken.bin", "free.bin" }, [_][]const u8{ "mine", "new" }) |name, want| {
        const got = try f.read(name);
        defer t.allocator.free(got);
        try t.expectEqualStrings(want, got);
    }
}

/// Writes the release pack again with `contents` as its index, every digest of the container itself made to agree.
fn forge(f: *Fixture, pack: format.Pack, contents: format.Contents) !format.Pack {
    const index = try format.writeIndex(t.allocator, contents);
    defer t.allocator.free(index);
    var header = pack.header;
    header.index_bytes = index.len;
    header.target = contents.target.digest();
    std.crypto.hash.sha2.Sha256.hash(index, &header.index, .{});
    const whole = try f.read(fixture.pack_name);
    defer t.allocator.free(whole);
    const payloads = whole[format.header_bytes..][0..@intCast(header.payload_bytes)];
    const forged = try std.mem.concat(t.allocator, u8, &.{ &header.write(), payloads, index });
    defer t.allocator.free(forged);
    try fixture.put(f.tmp.dir, "forged.tfdelta", forged);
    return f.open("forged.tfdelta");
}

test "a pack that lies about its result is caught after the rebuild and rolled back" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    _ = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, fixture.pack_name);
    var pack = try f.open(fixture.pack_name);
    defer pack.close(io);

    var contents = pack.contents;
    const files = try t.allocator.dupe(manifest.File, contents.target.files);
    defer t.allocator.free(files);
    files[files.len - 1].sha256[0] ^= 1;
    contents.target = .{ .files = files };
    {
        var forged = try forge(&f, pack, contents);
        defer forged.close(io);
        try expectRefused(&f, &forged, error.TargetMismatch);
    }
    const ops = try t.allocator.dupe(format.Op, contents.ops);
    defer t.allocator.free(ops);
    try t.expectEqual(format.Kind.xor_rle_patch, ops[0].kind);
    ops[0].sha256[0] ^= 1;
    contents = .{ .source = pack.contents.source, .target = pack.contents.target, .ops = ops };
    {
        var forged = try forge(&f, pack, contents);
        defer forged.close(io);
        try expectRefused(&f, &forged, error.TargetMismatch);
    }
}
