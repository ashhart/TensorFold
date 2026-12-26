//! Packs end to end: what each part of a checkpoint becomes, and a rebuilt folder that equals the target.
const std = @import("std");
const builtin = @import("builtin");
const codec = @import("codec.zig");
const fixture = @import("fixture.zig");
const format = @import("format.zig");
const manifest = @import("manifest.zig");
const diffFolders = @import("diff.zig").diff;
const Fixture = fixture.Fixture;
const t = std.testing;
const io = t.io;

test "a release rebuilds byte for byte, each tensor by its cheapest op" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    var pack = try f.expectExact();
    defer pack.close(io);
    const wants = [_]struct { []const u8, format.Kind }{
        .{ "embed", .copy_exact },
        .{ "expert.0", .xor_rle_patch },
        .{ "expert.1", .copy_exact },
        .{ "final_norm", .copy_exact },
        .{ "lm_head", .xor_rle_patch },
        .{ "extra", .add_tensor },
        .{ "norm", .drop_tensor },
        .{ "old_bias", .drop_tensor },
    };
    for (wants) |want| {
        errdefer std.debug.print("tensor: {s}\n", .{want[0]});
        try t.expectEqual(want[1], (try fixture.opNamed(pack, want[0])).kind);
    }
    // Two flipped bits cost one short body; a grown tensor costs its new rows and little more.
    try t.expectEqual(13, (try fixture.opNamed(pack, "expert.0")).payload.?.len);
    try t.expectEqual(141, (try fixture.opNamed(pack, "lm_head")).payload.?.len);
}

test "version 1 packs keep their bytes: a second implementation gives the same id" {
    var f = try Fixture.init();
    defer f.deinit();
    try f.release();
    const first = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, "one.tfdelta");
    const again = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, "two.tfdelta");
    try t.expectEqualSlices(u8, &first.id, &again.id);
    try t.expectEqual(2337, first.pack_bytes);
    const id = std.fmt.bytesToHex(first.id, .lower);
    try t.expectEqualStrings("2c2499b71dd82e2e5a1432227c1495e0941afc188fed9344b05e247a6d287b8f", &id);
}

test "an unchanged checkpoint needs no payload" {
    var f = try Fixture.init();
    defer f.deinit();
    const weights = fixture.noise(256, 1);
    for ([_]std.Io.Dir{ f.old, f.new }) |dir| {
        try fixture.putTensors(dir, "model.safetensors", &.{.{ .name = "w", .shape = &.{256}, .bytes = &weights }});
        try fixture.put(dir, "config.json", "{}");
        try fixture.put(dir, "empty.txt", "");
    }
    var pack = try f.expectExact();
    defer pack.close(io);
    try t.expectEqual(0, pack.header.payload_bytes);
    try t.expectEqual(2, pack.contents.ops.len);
    try t.expectEqual(2, pack.tally(.copy_exact).ops);
}

test "a tensor longer than a block pays only for the blocks that changed" {
    var f = try Fixture.init();
    defer f.deinit();
    const size = 2 * codec.block_bytes + 12;
    const weights = try t.allocator.alloc(u8, size);
    defer t.allocator.free(weights);
    for (weights, 0..) |*byte, i| byte.* = @truncate((i *% 31) ^ (i >> 9));
    try fixture.putTensors(f.old, "model.safetensors", &.{.{ .name = "experts", .dtype = "F32", .shape = &.{size / 4}, .bytes = weights }});
    weights[7] ^= 0x10;
    weights[size - 1] ^= 1;
    try fixture.putTensors(f.new, "model.safetensors", &.{.{ .name = "experts", .dtype = "F32", .shape = &.{size / 4}, .bytes = weights }});
    var pack = try f.expectExact();
    defer pack.close(io);
    const op = try fixture.opNamed(pack, "experts");
    try t.expectEqual(format.Kind.xor_rle_patch, op.kind);
    // Three frames: nine bytes for one change in a full block, none for an equal block, three for the short one.
    try t.expectEqual(3 * codec.frame_bytes + 9 + 3, op.payload.?.len);
}

test "shrunk, retyped and unrelated tensors still rebuild exactly" {
    var f = try Fixture.init();
    defer f.deinit();
    const a = fixture.noise(512, 1);
    const b = fixture.noise(512, 77);
    try fixture.putTensors(f.old, "model.safetensors", &.{
        .{ .name = "shrunk", .dtype = "BF16", .shape = &.{256}, .bytes = &a },
        .{ .name = "retyped", .dtype = "BF16", .shape = &.{64}, .bytes = a[100..228] },
        .{ .name = "empty", .shape = &.{0}, .bytes = "" },
    });
    try fixture.putTensors(f.new, "model.safetensors", &.{
        .{ .name = "shrunk", .dtype = "BF16", .shape = &.{100}, .bytes = a[0..200] },
        .{ .name = "retyped", .dtype = "F32", .shape = &.{32}, .bytes = b[0..128] },
        .{ .name = "zeros", .dtype = "F64", .shape = &.{8}, .bytes = &@as([64]u8, @splat(0)) },
    });
    var pack = try f.expectExact();
    defer pack.close(io);
    const shrunk = try fixture.opNamed(pack, "shrunk");
    try t.expectEqual(format.Kind.xor_rle_patch, shrunk.kind);
    try t.expectEqual(200, shrunk.source.?.len);
    try t.expectEqual(codec.frame_bytes, shrunk.payload.?.len);
    // Another element width lines up with nothing, so the tensor is stored whole.
    try t.expectEqual(format.Kind.add_tensor, (try fixture.opNamed(pack, "retyped")).kind);
    try t.expectEqual(codec.frame_bytes, (try fixture.opNamed(pack, "zeros")).payload.?.len);
}

test "bytes no tensor claims are carried too" {
    var f = try Fixture.init();
    defer f.deinit();
    const w = fixture.noise(16, 3);
    // A dtype this reader does not know, a hole between tensors, and bytes after the last one.
    const table = "{\"w\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[4,20]}," ++
        "\"odd\":{\"dtype\":\"F4_X\",\"shape\":[4],\"data_offsets\":[20,22]}}   ";
    for ([_]std.Io.Dir{ f.old, f.new }, [_][]const u8{ "tail", "TAIL" }) |dir, tail| {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(t.allocator);
        var length: [8]u8 = undefined;
        std.mem.writeInt(u64, &length, table.len, .little);
        for ([_][]const u8{ &length, table, "hole", &w, "xx", tail }) |piece| try bytes.appendSlice(t.allocator, piece);
        try fixture.put(dir, "model.safetensors", bytes.items);
    }
    var pack = try f.expectExact();
    defer pack.close(io);
    const roles = [_]format.Role{ .header, .gap, .tensor, .gap };
    try t.expectEqual(roles.len, pack.contents.ops.len);
    for (roles, pack.contents.ops) |role, op| try t.expectEqual(role, op.role);
    try t.expectEqual(6, pack.tally(.add_tensor).bytes);
}

test "a weight file without a readable table is packed whole and counted" {
    var f = try Fixture.init();
    defer f.deinit();
    try fixture.put(f.old, "model.safetensors", "not a tensor table, first try");
    try fixture.put(f.new, "model.safetensors", "not a tensor table, other try");
    try fixture.put(f.new, "tiny.gguf", "GG");
    const summary = try diffFolders(t.allocator, io, f.old, f.new, f.tmp.dir, "counted.tfdelta");
    try t.expectEqual(3, summary.unreadable);
    var pack = try f.expectExact();
    defer pack.close(io);
    for (pack.contents.ops) |op| try t.expectEqual(format.Role.file, op.role);
}

const Weights = struct { name: []const u8, kind: u32, values: u64, bytes: []const u8 };

/// A GGUF v3 file without metadata, its tensors padded to the default 32 bytes.
fn putGguf(dir: std.Io.Dir, path: []const u8, tensors: []const Weights) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    const a = t.allocator;
    try out.appendSlice(a, "GGUF");
    try int(&out, u32, 3);
    try int(&out, u64, tensors.len);
    try int(&out, u64, 0);
    var offset: u64 = 0;
    for (tensors) |tensor| {
        try int(&out, u64, tensor.name.len);
        try out.appendSlice(a, tensor.name);
        try int(&out, u32, 1);
        try int(&out, u64, tensor.values);
        try int(&out, u32, tensor.kind);
        try int(&out, u64, offset);
        offset += std.mem.alignForward(u64, tensor.bytes.len, 32);
    }
    for (tensors) |tensor| {
        while (out.items.len % 32 != 0) try out.append(a, 0);
        try out.appendSlice(a, tensor.bytes);
    }
    try fixture.put(dir, path, out.items);
}

fn int(out: *std.ArrayList(u8), comptime T: type, value: T) !void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, value, .little);
    try out.appendSlice(t.allocator, &raw);
}

test "GGUF tensors are patched one by one, quantized blocks as bytes" {
    var f = try Fixture.init();
    defer f.deinit();
    const plain = fixture.noise(256, 1);
    const kept = fixture.noise(64, 2);
    const blocks = fixture.noise(4 * 34, 3);
    var plain_next = plain;
    plain_next[20] ^= 4;
    var blocks_next = blocks;
    blocks_next[70] ^= 0x40;
    try putGguf(f.old, "model.gguf", &.{
        .{ .name = "blk.0.ffn", .kind = 8, .values = 128, .bytes = &blocks },
        .{ .name = "norm", .kind = 0, .values = 64, .bytes = &plain },
        .{ .name = "bias", .kind = 30, .values = 32, .bytes = &kept },
    });
    try putGguf(f.new, "model.gguf", &.{
        .{ .name = "blk.0.ffn", .kind = 8, .values = 128, .bytes = &blocks_next },
        .{ .name = "norm", .kind = 0, .values = 64, .bytes = &plain_next },
        .{ .name = "bias", .kind = 30, .values = 32, .bytes = &kept },
    });
    var pack = try f.expectExact();
    defer pack.close(io);
    const wants = [_]struct { []const u8, format.Kind, u8 }{
        .{ "blk.0.ffn", .xor_rle_patch, 1 },
        .{ "norm", .xor_rle_patch, 4 },
        .{ "bias", .copy_exact, 0 },
    };
    for (wants) |want| {
        const op = try fixture.opNamed(pack, want[0]);
        try t.expectEqual(want[1], op.kind);
        try t.expectEqual(want[2], op.stride);
    }
}

test "a hub snapshot's linked files are read through, and hidden files left out" {
    var f = try Fixture.init();
    defer f.deinit();
    // Windows lets only some accounts create links.
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    try fixture.put(f.tmp.dir, "blobs/abc", "{\"revision\":1}");
    try f.old.symLink(io, "../blobs/abc", "config.json", .{});
    try fixture.put(f.old, ".gitattributes", "*.safetensors filter=lfs\n");
    try fixture.put(f.new, "config.json", "{\"revision\":2}");
    var pack = try f.expectExact();
    defer pack.close(io);
    try t.expectEqual(1, pack.contents.source.files.len);
    // A linked folder could loop or leave the checkpoint.
    try f.old.symLink(io, "../new", "linked", .{ .is_directory = true });
    try t.expectError(error.UnsupportedEntry, manifest.digestOf(t.allocator, io, f.old));
    try expectBlamed(f.old, error.UnsupportedEntry, "linked");
}

/// Listing `dir` gives `want` and names the path it is about.
fn expectBlamed(dir: std.Io.Dir, want: anyerror, path: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var wrong: []const u8 = "";
    try t.expectError(want, manifest.paths(arena.allocator(), io, dir, &wrong));
    try t.expectEqualStrings(path, wrong);
}

test "a manifest digest is the SHA-256 of what sha256sum prints" {
    var f = try Fixture.init();
    defer f.deinit();
    try fixture.put(f.new, "b", "");
    try fixture.put(f.new, "a/z", "abc");
    const listing =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  a/z\n" ++
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  b\n";
    var want: manifest.Digest = undefined;
    std.crypto.hash.sha2.Sha256.hash(listing, &want, .{});
    const got = try manifest.digestOf(t.allocator, io, f.new);
    try t.expectEqualSlices(u8, &want, &got);
}

test "folders that are no checkpoint are refused" {
    var f = try Fixture.init();
    defer f.deinit();
    try fixture.put(f.old, "config.json", "{}");
    const out = f.tmp.dir;
    try t.expectError(error.EmptyCheckpoint, diffFolders(t.allocator, io, f.old, f.new, out, "p.tfdelta"));
    try fixture.put(f.new, "sub/config.json.tensorfold-rollback", "{}");
    try t.expectError(error.UnsupportedPath, diffFolders(t.allocator, io, f.old, f.new, out, "p.tfdelta"));
    try expectBlamed(f.new, error.UnsupportedPath, "sub/config.json.tensorfold-rollback");
    try f.new.deleteFile(io, "sub/config.json.tensorfold-rollback");
    try fixture.put(f.new, "config.json", "{}");
    for ([_][]const u8{ "", "..", ".hidden", "sub/p.tfdelta" }) |name| {
        try t.expectError(error.UnsupportedPath, diffFolders(t.allocator, io, f.old, f.new, out, name));
    }
    try fixture.put(out, "p.tfdelta", "kept");
    try t.expectError(error.DestinationExists, diffFolders(t.allocator, io, f.old, f.new, out, "p.tfdelta"));
    const kept = try f.read("p.tfdelta");
    defer t.allocator.free(kept);
    try t.expectEqualStrings("kept", kept);
}
