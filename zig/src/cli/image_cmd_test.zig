//! End-to-end host tests for `tensorfold image build|inspect|verify` including signing and tamper refusal.
const std = @import("std");
const tfimage = @import("tfimage");
const image_cmd = @import("image_cmd.zig");
const t = std.testing;

const RunOut = struct {
    rc: u8,
    stdout: []u8,
    stderr: []u8,
};

fn runCmd(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, args: []const []const u8) !RunOut {
    var env: std.process.Environ.Map = .init(a);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try image_cmd.run(a, gpa, io, &out.writer, &err_w.writer, &env, args);
    return .{ .rc = rc, .stdout = out.written(), .stderr = err_w.written() };
}

fn writeModelFixture(io: std.Io, dir: std.Io.Dir, sub: []const u8) !void {
    try dir.createDirPath(io, sub);
    var mdir = try dir.openDir(io, sub, .{});
    defer mdir.close(io);
    try mdir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\",\"hidden_size\":64}\n" });
    try mdir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\",\"model\":{}}\n" });
    try mdir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"bos_token\":\"<s>\"}\n" });
    try mdir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"model-00002-of-00002.safetensors\"}}\n" });
    try mdir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = "SHARD-ONE-EXACT-WEIGHT-BYTES-0123456789ABCDEF" });
    try mdir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = "SHARD-TWO-EXACT-WEIGHT-BYTES-FEDCBA9876543210" });
    try mdir.writeFile(io, .{ .sub_path = "README.md", .data = "non-model readme ignored cleanly\n" });
}

fn flipWeightByte(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, rel: []const u8) !void {
    var mapped = try tfimage.Mapped.open(gpa, io, dir, rel, .anyone);
    const offset = blk: {
        for (mapped.image.sections) |s| {
            if (s.kind == .weights) {
                const base = @intFromPtr(mapped.map.memory.ptr);
                break :blk @intFromPtr(s.unverified.ptr) - base + s.unverified.len / 2;
            }
        }
        return error.NoWeights;
    };
    mapped.close(gpa, io);
    var file = try dir.openFile(io, rel, .{ .mode = .read_write });
    defer file.close(io);
    var byte: [1]u8 = undefined;
    _ = try file.readPositionalAll(io, &byte, offset);
    byte[0] ^= 0x5a;
    try file.writePositionalAll(io, &byte, offset);
}

test "image cli: help and usage errors return exit 0 and 2" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    const h1 = try runCmd(a, t.allocator, io, &.{"--help"});
    try t.expectEqual(@as(u8, 0), h1.rc);
    try t.expect(std.mem.indexOf(u8, h1.stdout, "tensorfold image build") != null);

    const h2 = try runCmd(a, t.allocator, io, &.{ "verify", "-h" });
    try t.expectEqual(@as(u8, 0), h2.rc);

    const bad1 = try runCmd(a, t.allocator, io, &.{});
    try t.expectEqual(@as(u8, 2), bad1.rc);

    const bad2 = try runCmd(a, t.allocator, io, &.{"bogus"});
    try t.expectEqual(@as(u8, 2), bad2.rc);

    const bad3 = try runCmd(a, t.allocator, io, &.{ "build", "only_src" });
    try t.expectEqual(@as(u8, 2), bad3.rc);

    const bad4 = try runCmd(a, t.allocator, io, &.{ "inspect", "--unknown" });
    try t.expectEqual(@as(u8, 2), bad4.rc);

    const bad5 = try runCmd(a, t.allocator, io, &.{ "verify", "a.tfimage", "--pubkey" });
    try t.expectEqual(@as(u8, 2), bad5.rc);
}

test "image cli: unsigned build, inspect, verify, and corrupt payload byte refusal" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    try writeModelFixture(io, tmp.dir, "qwen3-mini");

    const model_dir = try std.fs.path.join(a, &.{ root, "qwen3-mini" });
    const out_img = try std.fs.path.join(a, &.{ root, "out", "qwen3-mini.tfimage" });

    const built = try runCmd(a, t.allocator, io, &.{ "build", model_dir, "-o", out_img, "--json" });
    try t.expectEqual(@as(u8, 0), built.rc);
    const built_doc = try std.json.parseFromSliceLeaky(std.json.Value, a, built.stdout, .{});
    try t.expect(built_doc.object.get("ok").?.bool);
    try t.expect(built_doc.object.get("verified_payloads").?.bool);
    try t.expect(!built_doc.object.get("signed").?.bool);
    try t.expectEqualStrings("qwen3-mini", built_doc.object.get("model").?.object.get("name").?.string);
    try t.expectEqualStrings("qwen3", built_doc.object.get("model").?.object.get("family").?.string);
    const built_id = built_doc.object.get("image_id").?.string;
    try t.expectEqual(@as(usize, 64), built_id.len);

    const insp_text = try runCmd(a, t.allocator, io, &.{ "inspect", out_img });
    try t.expectEqual(@as(u8, 0), insp_text.rc);
    try t.expect(std.mem.indexOf(u8, insp_text.stdout, built_id) != null);
    try t.expect(std.mem.indexOf(u8, insp_text.stdout, "model-00001-of-00002.safetensors") != null);

    const insp_json = try runCmd(a, t.allocator, io, &.{ "inspect", out_img, "--json" });
    try t.expectEqual(@as(u8, 0), insp_json.rc);
    const insp_doc = try std.json.parseFromSliceLeaky(std.json.Value, a, insp_json.stdout, .{});
    try t.expectEqualStrings(built_id, insp_doc.object.get("image_id").?.string);

    const ver = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--json" });
    try t.expectEqual(@as(u8, 0), ver.rc);
    const ver_doc = try std.json.parseFromSliceLeaky(std.json.Value, a, ver.stdout, .{});
    try t.expect(ver_doc.object.get("ok").?.bool);
    try t.expect(ver_doc.object.get("verified_payloads").?.bool);

    // Unsigned image must fail closed when --pubkey is supplied.
    const kp = try tfimage.signature.Ed25519.KeyPair.generateDeterministic(@splat(0x11));
    const pk_hex = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
    const ver_unsigned_with_pk = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--pubkey", &pk_hex });
    try t.expectEqual(@as(u8, 1), ver_unsigned_with_pk.rc);
    try t.expect(std.mem.indexOf(u8, ver_unsigned_with_pk.stderr, "unsigned") != null);

    // Flipping a single weight byte must fail `image verify` with exit 1.
    try flipWeightByte(t.allocator, io, tmp.dir, "out/qwen3-mini.tfimage");
    const ver_tampered = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--json" });
    try t.expectEqual(@as(u8, 1), ver_tampered.rc);
    const tamper_doc = try std.json.parseFromSliceLeaky(std.json.Value, a, ver_tampered.stdout, .{});
    try t.expect(!tamper_doc.object.get("ok").?.bool);
    try t.expect(std.mem.indexOf(u8, ver_tampered.stderr, "Merkle") != null);
}

test "image cli: signed build, pubkey verify (hex and file), wrong key, and signed weight tamper refusal" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    try writeModelFixture(io, tmp.dir, "signed-model");

    const seed: [32]u8 = @splat(0x42);
    const kp = try tfimage.signature.Ed25519.KeyPair.generateDeterministic(seed);
    const other = try tfimage.signature.Ed25519.KeyPair.generateDeterministic(@splat(0x99));
    const seed_hex = std.fmt.bytesToHex(seed, .lower);
    const pk_hex = std.fmt.bytesToHex(kp.public_key.toBytes(), .lower);
    const other_hex = std.fmt.bytesToHex(other.public_key.toBytes(), .lower);

    try tmp.dir.writeFile(io, .{ .sub_path = "sign.key", .data = &seed_hex });
    try tmp.dir.writeFile(io, .{ .sub_path = "pub.key", .data = &kp.public_key.toBytes() });

    const model_dir = try std.fs.path.join(a, &.{ root, "signed-model" });
    const key_file = try std.fs.path.join(a, &.{ root, "sign.key" });
    const pub_file = try std.fs.path.join(a, &.{ root, "pub.key" });
    const out_img = try std.fs.path.join(a, &.{ root, "signed.tfimage" });

    const built = try runCmd(a, t.allocator, io, &.{
        "build", model_dir, "-o", out_img, "--sign-key", key_file, "--name", "Org/Signed", "--json",
    });
    try t.expectEqual(@as(u8, 0), built.rc);
    const built_doc = try std.json.parseFromSliceLeaky(std.json.Value, a, built.stdout, .{});
    try t.expect(built_doc.object.get("signed").?.bool);
    try t.expectEqualStrings(&pk_hex, built_doc.object.get("signer").?.string);
    try t.expectEqualStrings("Org/Signed", built_doc.object.get("model").?.object.get("name").?.string);

    const ok_hex = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--pubkey", &pk_hex });
    try t.expectEqual(@as(u8, 0), ok_hex.rc);
    try t.expect(std.mem.indexOf(u8, ok_hex.stdout, &pk_hex) != null);

    const ok_file = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--pubkey", pub_file });
    try t.expectEqual(@as(u8, 0), ok_file.rc);

    const wrong_pk = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--pubkey", &other_hex });
    try t.expectEqual(@as(u8, 1), wrong_pk.rc);
    try t.expect(std.mem.indexOf(u8, wrong_pk.stderr, "untrusted") != null);

    // Flipping a weight byte inside a validly signed image MUST still fail verify with exit 1!
    try flipWeightByte(t.allocator, io, tmp.dir, "signed.tfimage");
    const tampered = try runCmd(a, t.allocator, io, &.{ "verify", out_img, "--pubkey", &pk_hex });
    try t.expectEqual(@as(u8, 1), tampered.rc);
    try t.expect(std.mem.indexOf(u8, tampered.stderr, "Merkle") != null);
}

test "image cli: single gguf build/verify and fail-closed checks on incomplete checkpoints and bad images" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    // Single GGUF file packs and verifies cleanly.
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = "GGUF\x03\x00\x00\x00tiny-gguf-payload" });
    const gguf_in = try std.fs.path.join(a, &.{ root, "tiny.gguf" });
    const gguf_out = try std.fs.path.join(a, &.{ root, "tiny.tfimage" });
    const gguf_built = try runCmd(a, t.allocator, io, &.{ "build", gguf_in, "--out", gguf_out, "--family", "qwen3" });
    try t.expectEqual(@as(u8, 0), gguf_built.rc);
    const gguf_ver = try runCmd(a, t.allocator, io, &.{ "verify", gguf_out });
    try t.expectEqual(@as(u8, 0), gguf_ver.rc);

    // Incomplete checkpoint (index references missing shard) fails closed and writes no output file.
    try tmp.dir.createDirPath(io, "broken");
    try tmp.dir.writeFile(io, .{ .sub_path = "broken/config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "broken/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "broken/model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"missing.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "broken/present.safetensors", .data = "bytes" });
    const broken_dir = try std.fs.path.join(a, &.{ root, "broken" });
    const broken_out = try std.fs.path.join(a, &.{ root, "broken.tfimage" });
    const broken_res = try runCmd(a, t.allocator, io, &.{ "build", broken_dir, "-o", broken_out });
    try t.expectEqual(@as(u8, 1), broken_res.rc);
    try t.expect(std.mem.indexOf(u8, broken_res.stderr, "missing weight shard") != null);
    try t.expectError(error.FileNotFound, tmp.dir.statFile(io, "broken.tfimage", .{}));

    // Corrupt non-image bytes fail both inspect and verify.
    try tmp.dir.writeFile(io, .{ .sub_path = "garbage.tfimage", .data = "not a tfimage file at all" });
    const bad_img = try std.fs.path.join(a, &.{ root, "garbage.tfimage" });
    try t.expectEqual(@as(u8, 1), (try runCmd(a, t.allocator, io, &.{ "inspect", bad_img })).rc);
    try t.expectEqual(@as(u8, 1), (try runCmd(a, t.allocator, io, &.{ "verify", bad_img })).rc);
}
