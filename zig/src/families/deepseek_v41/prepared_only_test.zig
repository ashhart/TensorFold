const std = @import("std");
const prepared = @import("prepared.zig");
const only = @import("prepared_only.zig");
const pack_mod = @import("pack.zig");
const named = @import("named.zig");
const Io = std.Io;
const Cache = prepared.Cache;
const Key = prepared.Key;
const packIdentity = prepared.packIdentity;

test "Pack identity: a boot with the prepared cache reads the pack's bytes once, not again for sessions" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var pack = pack_mod.Pack.init(a);
    defer pack.deinit();
    pack.dir = "/nonexistent-dsv41-pack";
    try pack.files.append(pack.arena.allocator(), "absent.safetensors");
    const key: Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    var cache = try Cache.open(a, io, root, @splat(7), key, false, false);
    defer cache.deinit();
    const want: [32]u8 = @splat(7);
    try std.testing.expectEqualSlices(u8, &want, &try packIdentity(io, &pack, &cache));
    try std.testing.expectError(error.FileNotFound, packIdentity(io, &pack, null));
}

test "prepared: a release key moves with its resolved cuts, even at the same shape" {
    const gpa = std.testing.allocator;
    var c: @import("config.zig").Config = .{};
    c.format = .release_fp8;
    const cuts = try @import("release_shard.zig").Cuts.of(&c, 1, 4);
    var moved = cuts;
    moved.width.lo += 64;
    const digest: [32]u8 = @splat(7);
    var roots: [3][]const u8 = undefined;
    for ([_]?@import("release_shard.zig").Cuts{ cuts, moved, cuts }, &roots) |k, *r| {
        const key: Key = .{ .rank = 1, .world = 4, .o_groups = 8, .blocks = &.{ 0, 1 }, .dspark = false, .format = .release_fp8, .cuts = k };
        var cache = try Cache.open(gpa, io, "/nonexistent-prepared", digest, key, false, false);
        r.* = try gpa.dupe(u8, cache.root);
        cache.deinit();
    }
    defer for (roots) |r| gpa.free(r);
    try std.testing.expect(!std.mem.eql(u8, roots[0], roots[1]));
    try std.testing.expectEqualStrings(roots[0], roots[2]);
}

const a = std.testing.allocator;
const io = std.testing.io;
const t = std.testing;
const env = struct {
    extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
    extern "c" fn unsetenv([*:0]const u8) c_int;
};
const config_json = @embedFile("fixtures/config.json");
pub const fixture_key: Key = .{ .rank = 0, .world = 1, .o_groups = 8, .blocks = &.{0}, .dspark = false };

pub fn descriptorCount() !usize {
    var dir = try Io.Dir.cwd().openDir(io, "/proc/self/fd", .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var count: usize = 0;
    while (try it.next(io)) |_| count += 1;
    return count;
}

pub fn checkpoint(tmp: *t.TmpDir) ![:0]u8 {
    try tmp.dir.createDir(io, "checkpoint", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "checkpoint/config.json", .data = config_json });
    const image = try pack_mod.image(a, &.{
        .{ .name = "q.weight", .dtype = "BF16", .shape = &.{4}, .fill = 0x45 },
        .{ .name = "head.mul1", .dtype = "I32", .shape = &.{} },
    });
    defer a.free(image);
    std.mem.writeInt(u32, image[image.len - 4 ..][0..4], @import("core").exl3_layout.marker_mul1, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "checkpoint/weights.safetensors", .data = image });
    return tmp.dir.realPathFileAlloc(io, "checkpoint", a);
}

pub fn images(p: *pack_mod.Pack) !named.Builder {
    var b: named.Builder = .{ .gpa = a, .io = io, .pack = p };
    errdefer b.deinit();
    const bytes = try a.alignedAlloc(u8, .@"16", 8);
    @memset(bytes, 0x45);
    errdefer a.free(bytes);
    const name = try a.dupe(u8, "q.weight");
    errdefer a.free(name);
    try b.out.append(a, .{ .name = name, .kind = .bf16, .rank = 1, .shape = .{ 4, 1, 1, 1 }, .bytes = bytes });
    return b;
}

fn folderHex(c: *const Cache) []const u8 {
    return std.fs.path.basename(std.fs.path.dirname(c.root).?);
}

pub fn publish(tmp: *t.TmpDir, root: []const u8, k: Key) !Cache {
    return publishConfig(tmp, root, k, config_json);
}

pub fn publishConfig(tmp: *t.TmpDir, root: []const u8, k: Key, config: []const u8) !Cache {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const dir = try checkpoint(tmp);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "checkpoint/config.json", .data = config });
    var p = try pack_mod.Pack.open(a, io, dir);
    defer p.deinit();
    var c = try Cache.open(a, io, root, try prepared.packDigest(io, &p), k, true, false);
    errdefer c.deinit();
    var b = try images(&p);
    defer b.deinit();
    try c.put(&b, "L0");
    try c.put(&b, "top");
    try only.write(&c, &p, k);
    return c;
}

test "prepared-only: write then delete checkpoint boots with exact images, config, markers and session identity" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try publish(&tmp, root, fixture_key);
    defer c.deinit();
    const identity = c.pack_digest;
    try tmp.dir.deleteTree(io, "checkpoint");
    var boot = try only.open(a, io, root, 0, 1, null);
    defer boot.deinit();
    try boot.check(fixture_key);
    try t.expectEqualStrings(config_json, boot.manifest.value.config_json);
    try t.expectEqual(@as(u32, 129280), boot.cfg.vocab);
    try t.expectEqual(@as(usize, 1), boot.pack.handles.items.len);
    try t.expectEqualStrings("/proc/self/fd", boot.pack.dir);
    try t.expect(boot.cache.only and boot.cache.verify and !boot.cache.write);
    try t.expectEqualSlices(u8, &identity, &try packIdentity(io, &boot.pack, &boot.cache));
    try t.expectEqual(@import("core").exl3_layout.Codebook.mul1, try boot.pack.codebook(io, "head"));
    var expected = try images(&boot.pack);
    defer expected.deinit();
    var loaded: named.Builder = .{ .gpa = a, .io = io, .pack = &boot.pack };
    defer loaded.deinit();
    try t.expect(try boot.cache.get(&loaded, "L0", expected.out.items));
    try t.expectEqualSlices(u8, expected.out.items[0].bytes, loaded.out.items[0].bytes);
    try t.expectError(error.FileNotFound, boot.pack.read(io, try boot.pack.need("q.weight"), .{ .offset = 0, .len = 8 }, expected.out.items[0].bytes));
    try t.expectError(error.FileNotFound, @import("config.zig").Config.read(a, io, "missing-checkpoint"));
}

test "prepared-only: zero or multiple keys refuse, explicit key selects and another rank is ignored" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try t.expectError(error.NoPreparedKey, only.open(a, io, root, 0, 1, null));
    var first = try publish(&tmp, root, fixture_key);
    defer first.deinit();
    var other_key = fixture_key;
    other_key.rank = 1;
    other_key.world = 2;
    var other = try Cache.open(a, io, root, first.pack_digest, other_key, true, false);
    defer other.deinit();
    const alone = try only.select(a, io, root, 0, null);
    defer a.free(alone);
    try t.expectEqualStrings(first.root, alone);
    var second_key = fixture_key;
    second_key.blocks = &.{1};
    var second = try Cache.open(a, io, root, first.pack_digest, second_key, true, false);
    defer second.deinit();
    const checkpoint_dir = try tmp.dir.realPathFileAlloc(io, "checkpoint", a);
    defer a.free(checkpoint_dir);
    var p = try pack_mod.Pack.open(a, io, checkpoint_dir);
    defer p.deinit();
    try only.write(&second, &p, second_key);
    try t.expectError(error.AmbiguousPreparedKeys, only.open(a, io, root, 0, 1, null));
    for ([_]*Cache{ &first, &second }) |c| {
        var boot = try only.open(a, io, root, 0, 1, folderHex(c));
        defer boot.deinit();
        try t.expectEqualStrings(c.root, boot.cache.root);
    }
    try t.expectError(error.FileNotFound, only.open(a, io, root, 1, 2, null));
    try t.expectError(error.PreparedSettingsMismatch, only.open(a, io, root, 0, 2, folderHex(&first)));
    const upper = try a.dupe(u8, folderHex(&first));
    defer a.free(upper);
    for (upper) |*ch| ch.* = std.ascii.toUpper(ch.*);
    var boot = try only.open(a, io, root, 0, 1, upper);
    defer boot.deinit();
    try t.expectEqualStrings(first.root, boot.cache.root);
    const long: [65]u8 = @splat('a');
    const invalid: [64]u8 = @splat('g');
    for ([_][]const u8{ "", "..", "../key", "abcd", &invalid, long[0..63], &long }) |bad|
        try t.expectError(error.InvalidPreparedKey, only.open(a, io, root, 0, 1, bad));
}

test "prepared-only: SHA256 is mandatory and missing, truncated or damaged entries never rebuild" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try publish(&tmp, root, fixture_key);
    defer c.deinit();
    var boot = try only.open(a, io, root, 0, 1, null);
    defer boot.deinit();
    var expected = try images(&boot.pack);
    defer expected.deinit();
    const path = try std.fs.path.join(a, &.{ c.root, "L0.bin" });
    defer a.free(path);
    for (0..3) |fault| {
        try c.put(&expected, "L0");
        if (fault == 2) {
            try Io.Dir.cwd().deleteFile(io, path);
        } else {
            const f = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
            defer f.close(io);
            if (fault == 0) try f.writePositionalAll(io, "X", 4096) else try f.setLength(io, 10);
        }
        var loaded: named.Builder = .{ .gpa = a, .io = io, .pack = &boot.pack };
        defer loaded.deinit();
        boot.cache.verify = false;
        try t.expectError(error.PreparedEntryVerificationFailed, boot.cache.get(&loaded, "L0", expected.out.items));
        try t.expectEqual(@as(usize, 0), loaded.out.items.len);
        try t.expectEqual(@as(u32, 0), boot.cache.stats.misses);
        var normal: named.Builder = .{ .gpa = a, .io = io, .pack = &boot.pack };
        defer normal.deinit();
        c.verify = true;
        try t.expect(!try c.get(&normal, "L0", expected.out.items));
    }
}

fn rewriteManifest(c: *const Cache, sources: bool) !void {
    const path = try std.fs.path.join(a, &.{ c.root, "manifest.json" });
    defer a.free(path);
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(bytes);
    var parsed = try std.json.parseFromSlice(only.Manifest, a, bytes, .{});
    defer parsed.deinit();
    if (sources) parsed.value.sources[0] ^= 1 else parsed.value.pack_digest[0] ^= 1;
    const changed = try std.json.Stringify.valueAlloc(a, parsed.value, .{});
    defer a.free(changed);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = changed });
}

test "prepared-only: changed builder digest or manifest identity fails closed" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var c = try publish(&tmp, root, fixture_key);
    defer c.deinit();
    try rewriteManifest(&c, true);
    try t.expectError(error.PreparedSourcesMismatch, only.open(a, io, root, 0, 1, null));
    try rewriteManifest(&c, true);
    try rewriteManifest(&c, false);
    try t.expectError(error.PreparedKeyMismatch, only.open(a, io, root, 0, 1, null));
}

test "prepared-only: actual environment defaults off and explicit zero ignores the selector and directory" {
    defer _ = env.unsetenv("TF_DSV41_PREPARED_ONLY");
    defer _ = env.unsetenv("TF_DSV41_PREPARED_KEY");
    defer _ = env.unsetenv("TF_DSV41_PREPARED");
    _ = env.unsetenv("TF_DSV41_PREPARED_ONLY");
    try t.expect(!try only.enabled());
    _ = env.setenv("TF_DSV41_PREPARED", "missing-prepared", 1);
    _ = env.setenv("TF_DSV41_PREPARED_KEY", "invalid", 1);
    try t.expect(try only.fromEnv(a, io, 0, 1, false) == null);
    _ = env.setenv("TF_DSV41_PREPARED_ONLY", "0", 1);
    try t.expect(try only.fromEnv(a, io, 0, 1, true) == null);
    _ = env.setenv("TF_DSV41_PREPARED_ONLY", "2", 1);
    try t.expectError(error.InvalidEnvironment, only.enabled());
}

test "prepared-only: actual write and boot environment works after source deletion with VERIFY zero" {
    defer _ = env.unsetenv("TF_DSV41_PREPARED_ONLY");
    defer _ = env.unsetenv("TF_DSV41_PREPARED_KEY");
    defer _ = env.unsetenv("TF_DSV41_PREPARED");
    defer _ = env.unsetenv("TF_DSV41_PREPARED_WRITE");
    defer _ = env.unsetenv("TF_DSV41_PREPARED_VERIFY");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const sentinel = try a.dupeSentinel(u8, root, 0);
    defer a.free(sentinel);
    _ = env.setenv("TF_DSV41_PREPARED", sentinel, 1);
    _ = env.setenv("TF_DSV41_PREPARED_WRITE", "1", 1);
    _ = env.setenv("TF_DSV41_PREPARED_VERIFY", "0", 1);
    const dir = try checkpoint(&tmp);
    defer a.free(dir);
    var p = try pack_mod.Pack.open(a, io, dir);
    defer p.deinit();
    var cache = (try Cache.fromEnv(a, io, &p, fixture_key)).?;
    defer cache.deinit();
    var expected = try images(&p);
    defer expected.deinit();
    try cache.put(&expected, "L0");
    try cache.put(&expected, "top");
    const hex = try a.dupeSentinel(u8, folderHex(&cache), 0);
    defer a.free(hex);
    try tmp.dir.deleteTree(io, "checkpoint");
    _ = env.setenv("TF_DSV41_PREPARED_ONLY", "1", 1);
    _ = env.setenv("TF_DSV41_PREPARED_KEY", hex, 1);
    var boot = (try only.fromEnv(a, io, 0, 1, false)).?;
    defer boot.deinit();
    try t.expectEqualSlices(u8, &cache.pack_digest, &try packIdentity(io, &boot.pack, &boot.cache));
    var loaded: named.Builder = .{ .gpa = a, .io = io, .pack = &boot.pack };
    defer loaded.deinit();
    try t.expect(try boot.cache.get(&loaded, "top", expected.out.items));
    try t.expectError(error.PreparedStageUnsupported, only.fromEnv(a, io, 0, 1, true));
    _ = env.unsetenv("TF_DSV41_PREPARED");
    try t.expectError(error.PreparedDirectoryRequired, only.fromEnv(a, io, 0, 1, false));
    var changed = fixture_key;
    changed.blocks = &.{1};
    try t.expectError(error.PreparedSettingsMismatch, boot.check(changed));
}

fn allocationBoot(gpa: std.mem.Allocator, root: []const u8) !void {
    var boot = try only.open(gpa, io, root, 0, 1, null);
    defer boot.deinit();
}

test "prepared-only: allocation failures leave no partially owned boot" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var cache = try publish(&tmp, root, fixture_key);
    defer cache.deinit();
    const descriptors = try descriptorCount();
    // Refusing resizes keeps ArenaAllocator growth counts deterministic across SafeAllocator buckets.
    var growth = t.FailingAllocator.init(a, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(growth.allocator(), allocationBoot, .{root});
    try t.expectEqual(descriptors, try descriptorCount());
}

test "prepared-only: missing manifest and every incompatible key setting refuse" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var cache = try publish(&tmp, root, fixture_key);
    defer cache.deinit();
    var boot = try only.open(a, io, root, 0, 1, null);
    defer boot.deinit();
    for (0..6) |which| {
        var changed = fixture_key;
        switch (which) {
            0 => changed.rank = 1,
            1 => changed.world = 2,
            2 => changed.o_groups = 4,
            3 => changed.dspark = true,
            4 => changed.format = .release_fp8,
            5 => changed.blocks = &.{ 0, 1 },
            else => unreachable,
        }
        try t.expectError(error.PreparedSettingsMismatch, boot.check(changed));
    }
    const path = try std.fs.path.join(a, &.{ cache.root, "manifest.json" });
    defer a.free(path);
    try Io.Dir.cwd().deleteFile(io, path);
    try t.expectError(error.FileNotFound, only.open(a, io, root, 0, 1, null));
}

test {
    _ = @import("prepared_safety_test.zig");
    _ = @import("prepared_json.zig");
}
