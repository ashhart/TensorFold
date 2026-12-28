//! End-to-end live server admission and byte-exact `.tfimage` staging mount tests without a GPU.
const std = @import("std");
const builtin = @import("builtin");
const tfimage = @import("tfimage");
const checkpoint_config = @import("checkpoint_config");
const hub = @import("hub.zig");
const loader = @import("tfimage_loader.zig");
const t = std.testing;

const cfg_bytes = "{\"model_type\":\"qwen3\",\"hidden_size\":128}\n";
const tok_bytes = "{\"version\":\"1.0\",\"vocab\":{}}\n";
const idx_bytes = "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"model-00002-of-00002.safetensors\"}}\n";
const w1_bytes = "EXACT-WEIGHT-SHARD-1-BYTES-0123456789";
const w2_bytes = "EXACT-WEIGHT-SHARD-2-BYTES-9876543210";

fn buildTestImage(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    rel: []const u8,
    key: ?tfimage.signature.Ed25519.KeyPair,
) ![32]u8 {
    const parts = [_]tfimage.Part{
        .{ .kind = .config, .name = "config.json", .source = .{ .bytes = cfg_bytes } },
        .{ .kind = .config, .name = "model.safetensors.index.json", .source = .{ .bytes = idx_bytes } },
        .{ .kind = .tokenizer, .name = "tokenizer.json", .source = .{ .bytes = tok_bytes } },
        .{ .kind = .weights, .name = "model-00001-of-00002.safetensors", .source = .{ .bytes = w1_bytes } },
        .{ .kind = .weights, .name = "model-00002-of-00002.safetensors", .source = .{ .bytes = w2_bytes } },
    };
    return try tfimage.build(gpa, io, dir, rel, .{
        .engine = "1.5.0",
        .model = .{ .name = "Org/Qwen3-Tiny", .revision = "", .family = "qwen3" },
        .parts = &parts,
        .key = key,
    });
}

fn flipWeightByte(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, rel: []const u8) !void {
    var mapped = try tfimage.Mapped.open(gpa, io, dir, rel, .anyone);
    const offset = blk: {
        for (mapped.image.sections) |s| {
            if (s.kind == .weights) {
                const base = @intFromPtr(mapped.map.memory.ptr);
                break :blk @intFromPtr(s.unverified.ptr) - base + 4;
            }
        }
        return error.NoWeights;
    };
    mapped.close(gpa, io);
    var file = try dir.openFile(io, rel, .{ .mode = .read_write });
    defer file.close(io);
    var byte: [1]u8 = undefined;
    _ = try file.readPositionalAll(io, &byte, offset);
    byte[0] ^= 0xff;
    try file.writePositionalAll(io, &byte, offset);
}

fn countEntries(io: std.Io, path: []const u8) !usize {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |_| count += 1;
    return count;
}

test "tfimage serve loader: hub.resolve admits intact .tfimage and refuses tampered or incomplete images" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    _ = try buildTestImage(t.allocator, io, tmp.dir, "good.tfimage", null);
    const good_path = try std.fs.path.join(a, &.{ root, "good.tfimage" });
    var problem: []const u8 = "";
    const resolved = try hub.resolve(a, io, null, good_path, &problem);
    try t.expect(resolved != null);
    try t.expectEqualStrings(good_path, resolved.?);
    try t.expectEqualStrings("", problem);
    try t.expectEqualStrings("qwen3", (try loader.modelType(a, io, good_path, &problem)).?);

    // Tampered weight byte in .tfimage MUST be rejected by hub.resolve!
    try flipWeightByte(t.allocator, io, tmp.dir, "good.tfimage");
    problem = "";
    try t.expect(try hub.resolve(a, io, null, good_path, &problem) == null);
    try t.expect(std.mem.indexOf(u8, problem, "integrity") != null);

    // Image without weights MUST be rejected by hub.resolve!
    _ = try tfimage.build(t.allocator, io, tmp.dir, "noweights.tfimage", .{
        .engine = "1.5.0",
        .model = .{ .name = "Org/NoWeights", .revision = "", .family = "qwen3" },
        .parts = &.{
            .{ .kind = .config, .name = "config.json", .source = .{ .bytes = cfg_bytes } },
            .{ .kind = .tokenizer, .name = "tokenizer.json", .source = .{ .bytes = tok_bytes } },
        },
    });
    const nw_path = try std.fs.path.join(a, &.{ root, "noweights.tfimage" });
    problem = "";
    try t.expect(try hub.resolve(a, io, null, nw_path, &problem) == null);
    try t.expect(std.mem.indexOf(u8, problem, "no weight") != null);
}

test "tfimage serve loader: Mount.open stages verified checkpoint byte-for-byte and cleans up on deinit" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const stage_root = try std.fs.path.join(a, &.{ root, "stage" });

    const kp = try tfimage.signature.Ed25519.KeyPair.generateDeterministic(@splat(0x33));
    const other = try tfimage.signature.Ed25519.KeyPair.generateDeterministic(@splat(0x77));
    const built_id = try buildTestImage(t.allocator, io, tmp.dir, "signed.tfimage", kp);
    const img_path = try std.fs.path.join(a, &.{ root, "signed.tfimage" });

    const pk_hex = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
    const wrong_hex = std.fmt.bytesToHex(other.public_key.toBytes(), .lower);
    var slot: [1]tfimage.signature.Ed25519.PublicKey = undefined;
    var problem: []const u8 = "";

    // Wrong key fails closed and leaves zero staged directories behind.
    const wrong_trust = (try loader.loadTrust(a, io, &wrong_hex, &slot, &problem)).?;
    try t.expect(try loader.Mount.open(t.allocator, a, io, img_path, wrong_trust, stage_root, &problem) == null);
    try t.expect(std.mem.indexOf(u8, problem, "untrusted") != null);
    try t.expectEqual(@as(usize, 0), try countEntries(io, stage_root));

    // Matching key mounts exact checkpoint bytes readable by checkpoint_config.read.
    problem = "";
    const good_trust = (try loader.loadTrust(a, io, &pk_hex, &slot, &problem)).?;
    var mount = (try loader.Mount.open(t.allocator, a, io, img_path, good_trust, stage_root, &problem)).?;
    const staged_root_copy = try a.dupe(u8, mount.root_dir);
    try t.expect(!mount.is_gguf);
    try t.expectEqual(built_id, mount.image_id);
    try t.expectEqual(kp.public_key.toBytes(), mount.signer.?);
    try t.expectEqualStrings("Org/Qwen3-Tiny", mount.model_name);

    const cfg_read = (try checkpoint_config.read(a, io, mount.serve_path, &problem)).?;
    try t.expectEqualStrings(cfg_bytes, cfg_read);
    const tok_read = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ mount.serve_path, "tokenizer.json" }), a, .limited(4096));
    try t.expectEqualStrings(tok_bytes, tok_read);
    const w1_read = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ mount.serve_path, "model-00001-of-00002.safetensors" }), a, .limited(4096));
    try t.expectEqualStrings(w1_bytes, w1_read);
    const w2_read = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ mount.serve_path, "model-00002-of-00002.safetensors" }), a, .limited(4096));
    try t.expectEqualStrings(w2_bytes, w2_read);
    if (builtin.os.tag != .windows) {
        const dir_stat = try std.Io.Dir.cwd().statFile(io, mount.root_dir, .{});
        try t.expectEqual(@as(std.posix.mode_t, 0o700), dir_stat.permissions.toMode() & 0o777);
        for ([_][]const u8{ "config.json", "tokenizer.json", "model-00001-of-00002.safetensors" }) |name| {
            const file_stat = try std.Io.Dir.cwd().statFile(io, try std.fs.path.join(a, &.{ mount.serve_path, name }), .{});
            try t.expectEqual(@as(std.posix.mode_t, 0o600), file_stat.permissions.toMode() & 0o777);
        }
    }

    mount.deinit(io);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, staged_root_copy, .{}));

    // Signed image with a flipped weight byte MUST fail closed and leave zero staged files behind!
    try flipWeightByte(t.allocator, io, tmp.dir, "signed.tfimage");
    problem = "";
    try t.expect(try loader.Mount.open(t.allocator, a, io, img_path, good_trust, stage_root, &problem) == null);
    try t.expect(std.mem.indexOf(u8, problem, "integrity") != null);
    try t.expectEqual(@as(usize, 0), try countEntries(io, stage_root));
}

test "tfimage serve loader: single GGUF .tfimage mounts to exact .gguf serve_path" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const stage_root = try std.fs.path.join(a, &.{ root, "stage-gguf" });

    const gguf_payload = "GGUF\x03\x00\x00\x00exact-gguf-weight-stream";
    _ = try tfimage.build(t.allocator, io, tmp.dir, "single.tfimage", .{
        .engine = "1.5.0",
        .model = .{ .name = "tiny-gguf", .revision = "", .family = "gguf" },
        .parts = &.{.{ .kind = .weights, .name = "tiny.gguf", .source = .{ .bytes = gguf_payload } }},
    });
    const img_path = try std.fs.path.join(a, &.{ root, "single.tfimage" });

    var problem: []const u8 = "";
    var mount = (try loader.Mount.open(t.allocator, a, io, img_path, .anyone, stage_root, &problem)).?;
    defer mount.deinit(io);
    try t.expect(mount.is_gguf);
    try t.expect(std.mem.endsWith(u8, mount.serve_path, "tiny.gguf"));
    const got = try std.Io.Dir.cwd().readFileAlloc(io, mount.serve_path, a, .limited(4096));
    try t.expectEqualStrings(gguf_payload, got);
}
