//! Building an image and reading it back, on every chip the fixture has something for and on some it does not.
const std = @import("std");
const tfimage = @import("root.zig");
const merkle = @import("merkle.zig");
const fixture = @import("test_fixture.zig");

fn expectHex(want: []const u8, digest: [32]u8) !void {
    try std.testing.expectEqualStrings(want, &std.fmt.bytesToHex(digest, .lower));
}

fn sha256(bytes: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(bytes);
    return h.finalResult();
}

test "tfimage: the same parts in any order build the pinned bytes" {
    const gpa = std.testing.allocator;
    const key = try fixture.keyPair(0x42);
    const signed = try fixture.build(gpa, fixture.signedBy(key));
    defer gpa.free(signed);
    // a separate Python implementation of the format wrote the same file
    try std.testing.expectEqual(@as(usize, 131104), signed.len);
    try expectHex("56461af26e7f2cf04b39febcedbbb0240dc253e200ffb1f137ff940efa39a69e", signed[32..64].*);
    try expectHex("588b1c711da23c8285a3a1417eac768e597cac4c1595181a67c9533516091f36", sha256(signed));

    var reversed = fixture.parts;
    std.mem.reverse(tfimage.Part, &reversed);
    var input = fixture.signedBy(key);
    input.parts = &reversed;
    const again = try fixture.build(gpa, input);
    defer gpa.free(again);
    try std.testing.expectEqualSlices(u8, signed, again);

    // signing fills the 128 signature bytes and leaves the ID and everything else as it was
    const plain = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(plain);
    try expectHex("d0a4bad4a34c94f7acc0766e683f8697a46d427cc6c9e4aa5e0536a90d3013f2", sha256(plain));
    try std.testing.expectEqualSlices(u8, signed[0..64], plain[0..64]);
    try std.testing.expectEqualSlices(u8, signed[192..], plain[192..]);
}

test "tfimage: every part reads back unchanged" {
    const gpa = std.testing.allocator;
    const bytes = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(bytes);
    const image = try tfimage.Image.open(gpa, bytes, .anyone);
    defer image.deinit(gpa);
    try image.verifyAll();
    try std.testing.expectEqual(@as(?[32]u8, null), image.signer);
    try std.testing.expectEqual(fixture.parts.len + 1, image.sections.len);
    for (fixture.parts) |part| {
        const found = for (image.group(part.kind, part.target)) |s| {
            if (std.mem.eql(u8, s.name, part.name)) break s;
        } else return error.PartMissing;
        try std.testing.expectEqualStrings(part.source.bytes, try found.read());
    }
    const manifest = image.manifest.value;
    try std.testing.expectEqualStrings("0.0.0-test", manifest.engine);
    try std.testing.expectEqualStrings("example/tiny", manifest.model.name);
    const chips = [_][]const u8{ "apple-m5", "cuda-sm80", "cuda-sm86", "cuda-sm121" };
    try std.testing.expectEqual(chips.len, manifest.targets.len);
    for (chips, manifest.targets) |want, got| try std.testing.expectEqualStrings(want, got);
    const shards = image.group(.weights, .any);
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", shards[0].name);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", shards[1].name);
}

test "tfimage: a host gets the kernels for its chip or a refusal" {
    const gpa = std.testing.allocator;
    const bytes = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(bytes);
    const image = try tfimage.Image.open(gpa, bytes, .anyone);
    defer image.deinit(gpa);
    const served = [_]struct { []const u8, []const u8 }{
        .{ "apple-m5", "m5 metallib" },
        .{ "cuda-sm121", "sm121 fatbin" },
        .{ "cuda-sm80", "sm80 fatbin" },
        .{ "cuda-sm86", "sm86 fatbin" },
        // CUDA 8.x runs an older minor's code, and the newest one that fits is picked
        .{ "cuda-sm85", "sm80 fatbin" },
        .{ "cuda-sm89", "sm86 fatbin" },
    };
    for (served) |case| {
        const kernels = try image.kernels(try tfimage.ChipTarget.parse(case[0]));
        try std.testing.expectEqual(@as(usize, 1), kernels.len);
        try std.testing.expectEqualStrings(case[1], try kernels[0].read());
    }
    for ([_][]const u8{ "apple-m4", "apple-m6", "cuda-sm75", "cuda-sm90", "cuda-sm120", "cpu-arm64" }) |name| {
        try std.testing.expectError(error.NoKernelsForChip, image.kernels(try tfimage.ChipTarget.parse(name)));
    }
}

test "tfimage: a schedule and a golden suite serve only the chip they were made on" {
    const gpa = std.testing.allocator;
    const bytes = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(bytes);
    const image = try tfimage.Image.open(gpa, bytes, .anyone);
    defer image.deinit(gpa);
    const m4 = try tfimage.ChipTarget.parse("apple-m4");
    try std.testing.expectEqualStrings("tuned for one chip", try image.group(.schedule, fixture.m5)[0].read());
    try std.testing.expectEqual(@as(usize, 0), image.group(.schedule, m4).len);
    const suite = (try image.golden(gpa, fixture.m5)).?;
    defer suite.deinit();
    try suite.value.cases[0].check(&.{ 1, 23, 456, 0xffffffff });
    try std.testing.expectError(error.GoldenMismatch, suite.value.cases[0].check(&.{ 1, 23, 456, 7 }));
    try std.testing.expect((try image.golden(gpa, m4)) == null);
}

test "tfimage: a mapped shard is page-aligned, exact, and checked one leaf at a time" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const leaf = merkle.leaf_size;
    const shard = try gpa.alloc(u8, 2 * leaf + 1);
    defer gpa.free(shard);
    var prng = std.Random.DefaultPrng.init(47);
    prng.random().bytes(shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "shard", .data = shard });
    const parts = [_]tfimage.Part{.{ .kind = .weights, .name = "shard", .source = .{ .file = .{ .dir = tmp.dir, .path = "shard" } } }};
    var input = fixture.unsigned;
    input.parts = &parts;
    const id = try tfimage.build(gpa, io, tmp.dir, "model.tfimage", input);

    var mapped = try tfimage.Mapped.open(gpa, io, tmp.dir, "model.tfimage", .anyone);
    defer mapped.close(gpa, io);
    try std.testing.expectEqual(id, mapped.image.id);
    const weights = mapped.image.group(.weights, .any)[0];
    try std.testing.expect(std.mem.isAligned(@intFromPtr(weights.unverified.ptr), std.heap.pageSize()));
    try std.testing.expectEqual(@as(usize, 3), weights.leaves.len);
    try std.testing.expectEqualSlices(u8, shard, try weights.read());
    try std.testing.expectEqualSlices(u8, shard[leaf - 3 ..][0..6], try weights.readRange(leaf - 3, 6));
    try std.testing.expectEqual(@as(usize, 0), (try weights.readRange(shard.len, 0)).len);
    try std.testing.expectError(error.OutOfRange, weights.readRange(shard.len, 1));
    try std.testing.expectError(error.OutOfRange, weights.readRange(1, std.math.maxInt(usize)));

    // the same leaves over a copy with one wrong bit in the middle one
    shard[leaf + 5] ^= 1;
    var damaged = weights;
    damaged.unverified = shard;
    _ = try damaged.readRange(0, leaf);
    _ = try damaged.readRange(2 * leaf, 1);
    try std.testing.expectError(error.PayloadTampered, damaged.readRange(leaf - 1, 2));
    try std.testing.expectError(error.PayloadTampered, damaged.read());
}

test "tfimage: the builder refuses what the reader would" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { tfimage.Part, anyerror }{
        .{ .{ .kind = .manifest, .name = "manifest.json", .source = .{ .bytes = "{}" } }, error.ManifestIsDerived },
        .{ .{ .kind = .kernel, .name = "a.metallib", .source = .{ .bytes = "x" } }, error.BadSection },
        .{ .{ .kind = .weights, .target = fixture.m5, .name = "a", .source = .{ .bytes = "x" } }, error.BadSection },
        .{ .{ .kind = .weights, .name = "../a", .source = .{ .bytes = "x" } }, error.BadSection },
        .{ .{ .kind = .weights, .name = "a", .source = .{ .bytes = "" } }, error.EmptySection },
        .{ .{ .kind = .golden, .target = fixture.cuda(86), .name = "golden.json", .source = .{ .bytes = "{}" } }, error.BadGolden },
        .{ fixture.parts[0], error.DuplicateSection },
    };
    var parts: [fixture.parts.len + 1]tfimage.Part = undefined;
    @memcpy(parts[1..], &fixture.parts);
    var input = fixture.unsigned;
    input.parts = &parts;
    for (cases) |case| {
        parts[0] = case[0];
        try std.testing.expectError(case[1], fixture.build(gpa, input));
    }
    input = fixture.unsigned;
    input.engine = "";
    try std.testing.expectError(error.BadManifest, fixture.build(gpa, input));
}

test "tfimage: a build that fails leaves the old image and no partial file" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const id = try tfimage.build(gpa, io, tmp.dir, "model.tfimage", fixture.unsigned);
    // a key pair whose halves do not match fails at signing, once every payload is on disk
    var key = try fixture.keyPair(0x42);
    key.public_key = (try fixture.keyPair(0x99)).public_key;
    var input = fixture.signedBy(key);
    input.engine = "0.0.1-test";
    if (tfimage.build(gpa, io, tmp.dir, "model.tfimage", input)) |_| return error.BuiltWithBadKey else |_| {}

    var mapped = try tfimage.Mapped.open(gpa, io, tmp.dir, "model.tfimage", .anyone);
    defer mapped.close(gpa, io);
    try std.testing.expectEqual(id, mapped.image.id);
    var files: usize = 0;
    var it = tmp.dir.iterate();
    while (try it.next(io)) |_| files += 1;
    try std.testing.expectEqual(@as(usize, 1), files);
}
