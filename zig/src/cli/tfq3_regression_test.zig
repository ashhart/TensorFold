//! TFQ3 regression tests: revision routing, safe native encoding, complete inspection and exact serialization.
const std = @import("std");
const tfq3 = @import("tfq3.zig");
const encode = @import("tfq3_encode.zig");
const stg = @import("tfq3_encode_output.zig");
const output_guard = @import("tfq3_cli_output.zig");
const st = @import("tfq3_encode_safetensors.zig");
const fixture = @import("tfq3_test.zig");

fn run(a: std.mem.Allocator, root: []const u8, cap: *fixture.Capture, argv: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    defer env.deinit();
    const ctx = fixture.makeCtx(a, &env, root, cap, out, err);
    return tfq3.runWith(&ctx, argv);
}

fn convert(a: std.mem.Allocator, io: std.Io, opt: encode.EncodeOptions) !u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    return encode.convertDir(a, io, &out.writer, &err.writer, opt);
}

fn absent(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch return true;
    dir.close(io);
    return false;
}

fn writeRaw(a: std.mem.Allocator, io: std.Io, dir: []const u8, header: []const u8, data_len: usize) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "config.json" }), .data = "{\"model_type\":\"llama\"}" });
    const data = try a.alloc(u8, 8 + header.len + data_len);
    std.mem.writeInt(u64, data[0..8], header.len, .little);
    @memcpy(data[8 .. 8 + header.len], header);
    const body = data[8 + header.len ..];
    @memset(body, 0);
    if (body.len >= 2) for (0..body.len / 2) |i| std.mem.writeInt(u16, body[i * 2 ..][0..2], 0x3f80, .little);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" }), .data = data });
}

fn expectNativeRefusal(a: std.mem.Allocator, io: std.Io, root: []const u8, src: []const u8, name: []const u8, extra: []const []const u8) !void {
    const out_path = try std.fmt.allocPrint(a, "{s}/refused-{d}", .{ root, std.Io.Clock.awake.now(io).toNanoseconds() });
    const argv = try std.mem.concat(a, []const u8, &.{ &.{ src, "--out", out_path, "--native" }, extra });
    var cap: fixture.Capture = .{ .converter = null };
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, root, &cap, argv, &out.writer, &err.writer));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), name) != null);
    try std.testing.expect(absent(io, out_path));
}

test "tfq3 regression: owner/name@rev selects that cached revision before and after pull" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const main_rev = "0123456789abcdef0123456789abcdef01234567";
    const asked_rev = "abcdef0123456789abcdef0123456789abcdef01";
    const pulled_rev = "fedcba9876543210fedcba9876543210fedcba98";
    const repo = try std.fs.path.join(a, &.{ root, "models--Org--Name" });
    for ([_][]const u8{ main_rev, asked_rev }) |rev| {
        const snap = try std.fs.path.join(a, &.{ repo, "snapshots", rev });
        try std.Io.Dir.cwd().createDirPath(io, snap);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ snap, "config.json" }), .data = "{\"model_type\":\"llama\"}" });
    }
    try std.Io.Dir.cwd().createDirPath(io, try std.fs.path.join(a, &.{ repo, "refs" }));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ repo, "refs", "main" }), .data = main_rev });
    var cap: fixture.Capture = .{};
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const spec = try std.fmt.allocPrint(a, "Org/Name@{s}", .{asked_rev});
    try std.testing.expectEqual(@as(u8, 0), try run(a, root, &cap, &.{ spec, "--no-pull" }, &out.writer, &err.writer));
    try std.testing.expect(cap.pulled == null);
    try std.testing.expect(std.mem.endsWith(u8, cap.argv[2], asked_rev));

    var pulled: fixture.Capture = .{ .pull_creates_snapshot = true, .cache_root = root };
    const pull_spec = try std.fmt.allocPrint(a, "Org/Name@{s}", .{pulled_rev});
    try std.testing.expectEqual(@as(u8, 0), try run(a, root, &pulled, &.{pull_spec}, &out.writer, &err.writer));
    try std.testing.expectEqualStrings(pull_spec, pulled.pulled.?);
    try std.testing.expect(std.mem.endsWith(u8, pulled.argv[2], pulled_rev));
}

test "tfq3 regression: native output cannot alias source, reuse stale output, or survive a failed write" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "src" });
    try fixture.writeSyntheticBf16Ckpt(a, io, src, 128);
    try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = src, .out_dir = src }));

    const occupied = try std.fs.path.join(a, &.{ root, "occupied" });
    try std.Io.Dir.cwd().createDirPath(io, occupied);
    const stale = try std.fs.path.join(a, &.{ occupied, "stale.tffpw" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = stale, .data = "do not mix" });
    try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = src, .out_dir = occupied }));
    try std.testing.expectEqualStrings("do not mix", std.Io.Dir.cwd().readFileAlloc(io, stale, a, .limited(32)) catch "");

    const malformed = try std.fs.path.join(a, &.{ root, "malformed" });
    const header = "{\"model.norm.weight\":{\"dtype\":3,\"shape\":[128],\"data_offsets\":[0,256]}}";
    try writeRaw(a, io, malformed, header, 256);
    const failed_out = try std.fs.path.join(a, &.{ root, "failed-output" });
    try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = malformed, .out_dir = failed_out }));
    try std.testing.expect(absent(io, failed_out));
}

test "tfq3 regression: malformed Safetensors shapes and offsets are rejected before output" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cases = [_][]const u8{
        "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[0,2]}}",
        "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[256,0]}}",
        "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[-1,256]}}",
        "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128]}}",
    };
    for (cases, 0..) |header, i| {
        const src = try std.fmt.allocPrint(a, "{s}/bad-{d}", .{ root, i });
        const out_path = try std.fmt.allocPrint(a, "{s}/out-{d}", .{ root, i });
        try writeRaw(a, io, src, header, 256);
        try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = src, .out_dir = out_path }));
        try std.testing.expect(absent(io, out_path));
    }
}

test "tfq3 regression: native encoding streams compressed tensors within a bounded live allocation" {
    var fixture_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer fixture_arena.deinit();
    const fa = fixture_arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(fa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(fa, &.{ root, "many" });
    const out_path = try std.fs.path.join(fa, &.{ root, "out" });
    var header: std.Io.Writer.Allocating = .init(fa);
    try header.writer.writeByte('{');
    const tensor_bytes = 128 * 8192 * 2;
    for (0..8) |i| {
        if (i != 0) try header.writer.writeByte(',');
        try header.writer.print("\"model.layers.{d}.weight\":{{\"dtype\":\"BF16\",\"shape\":[128,8192],\"data_offsets\":[{d},{d}]}}", .{ i, i * tensor_bytes, (i + 1) * tensor_bytes });
    }
    try header.writer.writeByte('}');
    try writeRaw(fa, io, src, header.written(), 8 * tensor_bytes);

    var limited: std.heap.DebugAllocator(.{ .enable_memory_limit = true, .thread_safe = false }) = .init;
    limited.requested_memory_limit = 12 << 20;
    var out: std.Io.Writer.Allocating = .init(limited.allocator());
    var err: std.Io.Writer.Allocating = .init(limited.allocator());
    try std.testing.expectEqual(@as(u8, 0), try encode.convertDir(limited.allocator(), io, &out.writer, &err.writer, .{ .src_dir = src, .out_dir = out_path, .bits = 4 }));
    const shard = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(fa, &.{ out_path, "tfq3-00001-of-00001.tffpw" }), fa, .limited(32 << 20));
    try std.testing.expectEqual(@as(u32, 8), std.mem.readInt(u32, shard[8..12], .little));
}

test "tfq3 regression: unsupported native options fail by name before writing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "src" });
    try fixture.writeSyntheticBf16Ckpt(a, io, src, 128);
    try expectNativeRefusal(a, io, root, src, "--profile", &.{ "--profile", "3.5b" });
    try expectNativeRefusal(a, io, root, src, "--residual", &.{ "--residual", "q8" });
    try expectNativeRefusal(a, io, root, src, "--ple-bits", &.{ "--ple-bits", "3" });
    try expectNativeRefusal(a, io, root, src, "--trace", &.{ "--trace", "trace.txt" });
    try expectNativeRefusal(a, io, root, src, "--nonmoe-model", &.{ "--nonmoe-model", "other" });
    try expectNativeRefusal(a, io, root, src, "--skip-existing", &.{"--skip-existing"});
    try expectNativeRefusal(a, io, root, src, "--family", &.{ "--family", "glm" });

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ src, "config.json" }), .data = "{\"model_type\":\"qwen3_5\"}" });
    try expectNativeRefusal(a, io, root, src, "qwen27", &.{});
}

test "tfq3 regression: inspect rejects corrupt tensor ranges and table values behind valid headers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/inspect", .{tmp.sub_path});
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const table = try a.alloc(u8, 16384);
    @memset(table, 0);
    std.mem.writeInt(u32, table[0..4], 0x33565750, .little);
    std.mem.writeInt(u32, table[4..8], 3, .little);
    const table_path = try std.fs.path.join(a, &.{ dir, "pw_v3_tables.bin" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = table_path, .data = table });
    try fixture.writeValidDenseShard(a, io, dir);
    const dense_path = try std.fs.path.join(a, &.{ dir, "nonmoe.tffpw" });
    const bad = try std.Io.Dir.cwd().readFileAlloc(io, dense_path, a, .limited(64 << 10));
    std.mem.writeInt(u64, bad[128 + 96 ..][0..8], 2048, .little);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dense_path, .data = bad });
    var cap: fixture.Capture = .{ .converter = null };
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, dir, &cap, &.{ "inspect", dir }, &out.writer, &err.writer));

    try fixture.writeValidDenseShard(a, io, dir);
    std.mem.writeInt(u32, table[8..12], 0x7fc00000, .little);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = table_path, .data = table });
    try std.testing.expectEqual(@as(u8, 1), try run(a, dir, &cap, &.{ "inspect", dir }, &out.writer, &err.writer));
}

test "tfq3 regression: distinct tensor names sharing their last 79 bytes cannot collide" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "collision" });
    const out_path = try std.fs.path.join(a, &.{ root, "out" });
    const suffix = try a.alloc(u8, 80);
    @memset(suffix, 'z');
    @memcpy(suffix[73..], ".weight");
    const first = try std.mem.concat(a, u8, &.{ "model.layers.a.", suffix });
    const second = try std.mem.concat(a, u8, &.{ "model.layers.b.", suffix });
    const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[0,32768]}},\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[32768,65536]}}}}", .{ first, second });
    try writeRaw(a, io, src, header, 65536);
    try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = src, .out_dir = out_path }));
    try std.testing.expect(absent(io, out_path));
}

test "tfq3 regression: residual tensor names and dtypes are valid JSON strings" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "json" });
    const out_path = try std.fs.path.join(a, &.{ root, "out" });
    const header = "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[0,32768]},\"model.norm.\\\"quoted\\\\.weight\":{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[32768,33024]}}";
    try writeRaw(a, io, src, header, 33024);
    try std.testing.expectEqual(@as(u8, 0), try convert(a, io, .{ .src_dir = src, .out_dir = out_path, .bits = 4 }));
    const residual = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ out_path, "residual.safetensors" }), a, .limited(64 << 10));
    const header_len = std.mem.readInt(u64, residual[0..8], .little);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, residual[8 .. 8 + @as(usize, @intCast(header_len))], .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("model.norm.\"quoted\\.weight") != null);
}

test "tfq3 regression: unaligned native matrices refuse; aligned output passes inspection" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "padded" });
    const out_path = try std.fs.path.join(a, &.{ root, "out" });
    try fixture.writeSyntheticBf16Ckpt(a, io, src, 192);
    try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = src, .out_dir = out_path, .bits = 4 }));
    try std.testing.expect(absent(io, out_path));

    const aligned = try std.fs.path.join(a, &.{ root, "aligned" });
    try fixture.writeSyntheticBf16Ckpt(a, io, aligned, 128);
    const aligned_out = try std.fs.path.join(a, &.{ root, "aligned-out" });
    try std.testing.expectEqual(@as(u8, 0), try convert(a, io, .{ .src_dir = aligned, .out_dir = aligned_out, .bits = 4 }));
}

test "tfq3 regression: impossible and huge budgets refuse; an ordinary exact budget succeeds" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "budget" });
    try fixture.writeSyntheticBf16Ckpt(a, io, src, 128);
    const tiny_out = try std.fs.path.join(a, &.{ root, "tiny" });
    try std.testing.expectEqual(@as(u8, 1), try convert(a, io, .{ .src_dir = src, .out_dir = tiny_out, .target_gib = 0.00000001 }));
    try std.testing.expect(absent(io, tiny_out));
    const out_path = try std.fs.path.join(a, &.{ root, "fit" });
    try std.testing.expectEqual(@as(u8, 0), try convert(a, io, .{ .src_dir = src, .out_dir = out_path, .bits = 5, .target_gib = 0.001 }));
    const shard = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ out_path, "tfq3-00001-of-00001.tffpw" }), a, .limited(4 << 20));
    try std.testing.expectEqual(@as(u32, 5), std.mem.bytesToValue(encode.TfpnTensorMeta, shard[64..192]).b_bits);
}

test "tfq3 regression: drafter quantization follows tensor role, not a global metadata flag" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "drafter" });
    const header = "{\"model.layers.0.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[0,32768]},\"mtp.drafter.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[32768,65536]},\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[65536,65792]}}";
    try writeRaw(a, io, src, header, 65792);
    const plain = try std.fs.path.join(a, &.{ root, "plain" });
    try std.testing.expectEqual(@as(u8, 0), try convert(a, io, .{ .src_dir = src, .out_dir = plain, .bits = 4 }));
    const plain_shard = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ plain, "tfq3-00001-of-00001.tffpw" }), a, .limited(4 << 20));
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, plain_shard[8..12], .little));
    const residual = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ plain, "residual.safetensors" }), a, .limited(128 << 10));
    try std.testing.expect(std.mem.indexOf(u8, residual, "mtp.drafter.weight") != null);

    const enabled = try std.fs.path.join(a, &.{ root, "enabled" });
    try std.testing.expectEqual(@as(u8, 0), try convert(a, io, .{ .src_dir = src, .out_dir = enabled, .bits = 4, .quantize_drafter = true }));
    const shard = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ enabled, "tfq3-00001-of-00001.tffpw" }), a, .limited(4 << 20));
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, shard[8..12], .little));
    const ordinary = std.mem.bytesToValue(encode.TfpnTensorMeta, shard[64..192]);
    const drafter = std.mem.bytesToValue(encode.TfpnTensorMeta, shard[192..320]);
    try std.testing.expect((ordinary.pad[2] & encode.flag_drafter) == 0);
    try std.testing.expect((drafter.pad[2] & encode.flag_drafter) != 0);
}

test "tfq3 regression: an explicit bare converter uses PATH and never a CWD decoy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "src" });
    try fixture.writeSyntheticBf16Ckpt(a, io, src, 128);
    const converter_name = "tfq3-converter-cwd-must-not-win";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = converter_name, .data = "cwd decoy" });
    defer std.Io.Dir.cwd().deleteFile(io, converter_name) catch {};
    const bin = try std.fs.path.join(a, &.{ root, "bin" });
    try std.Io.Dir.cwd().createDirPath(io, bin);
    const selected = try std.fs.path.join(a, &.{ bin, converter_name });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = selected, .data = "PATH selection" });

    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    defer env.deinit();
    try env.put("PATH", bin);
    var cap: fixture.Capture = .{};
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const ctx: tfq3.Context = .{
        .a = a,
        .io = io,
        .out = &out.writer,
        .err = &err.writer,
        .env = &env,
        .cache_override = root,
        .test_ctx = &cap,
        .hooks = .{ .pull_fn = fixture.Capture.pullHook, .spawn_fn = fixture.Capture.spawnHook },
    };
    try std.testing.expectEqual(@as(u8, 0), try tfq3.runWith(&ctx, &.{ src, "--converter", converter_name, "--out", try std.fs.path.join(a, &.{ root, "out" }) }));
    try std.testing.expectEqual(@as(usize, 1), cap.spawns);
    try std.testing.expectEqualStrings(selected, cap.argv[0]);
}

test "tfq3 regression: generic native CLI conversion refuses a layout no engine loads" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "src" });
    const out_path = try std.fs.path.join(a, &.{ root, "out" });
    try fixture.writeSyntheticBf16Ckpt(a, io, src, 128);
    var cap: fixture.Capture = .{ .converter = null };
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, root, &cap, &.{ src, "--out", out_path, "--native", "--bits", "4" }, &out.writer, &err.writer));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "production loader") != null);
    try std.testing.expect(absent(io, out_path));
}

test "tfq3 regression: overlapping Safetensors tensors with distinct names are refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "src" });
    const header = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[0,32768]},\"b\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[1,32769]}}";
    try writeRaw(a, io, src, header, 32769);
    var tensors: std.ArrayList(st.Tensor) = .empty;
    try std.testing.expectError(error.InvalidSafetensors, st.parseFile(a, io, src, "model.safetensors", &tensors));
}

test "tfq3 regression: staging rejects nested and symlinked source/output containment" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const src = try std.fs.path.join(a, &.{ root, "src" });
    try std.Io.Dir.cwd().createDirPath(io, src);
    const nested = try std.fs.path.join(a, &.{ src, "new", "output" });
    try std.testing.expectError(error.SourceOutputAlias, stg.Stage.init(a, io, src, nested));
    tmp.dir.symLink(io, "src", "link", .{ .is_directory = true }) catch |e| return if (e == error.PermissionDenied and @import("builtin").os.tag == .windows) error.SkipZigTest else e;
    const linked = try std.fs.path.join(a, &.{ root, "link", "output" });
    try std.testing.expectError(error.SourceOutputAlias, stg.Stage.init(a, io, src, linked));
    try std.testing.expectError(error.SourceOutputAlias, stg.Stage.init(a, io, src, root));
    const model = try std.fs.path.join(a, &.{ root, "model" });
    try std.Io.Dir.cwd().createDirPath(io, try std.fs.path.join(a, &.{ model, "sub" }));
    try std.Io.Dir.cwd().createDirPath(io, try std.fs.path.join(a, &.{ root, "links" }));
    tmp.dir.symLink(io, "../model/sub", "links/link", .{ .is_directory = true }) catch |e| return if (e == error.PermissionDenied and @import("builtin").os.tag == .windows) error.SkipZigTest else e;
    const dotdot = try std.fs.path.join(a, &.{ root, "links", "link", ".." });
    var cli_err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try output_guard.check(a, io, &cli_err.writer, model, dotdot, true));
    if (@import("builtin").os.tag != .windows) {
        const sibling = try std.fmt.allocPrint(a, "{s}/model\\out", .{root});
        try std.Io.Dir.cwd().createDirPath(io, sibling);
        var stage = try stg.Stage.init(a, io, model, sibling);
        defer stage.cleanup(io);
    }
}

test "tfq3 regression: inspect refuses a missing explicitly named converter" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/inspect", .{tmp.sub_path});
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const table = try a.alloc(u8, 16384);
    @memset(table, 0);
    std.mem.writeInt(u32, table[0..4], 0x33565750, .little);
    std.mem.writeInt(u32, table[4..8], 3, .little);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "pw_v3_tables.bin" }), .data = table });
    try fixture.writeValidDenseShard(a, io, dir);
    var cap: fixture.Capture = .{ .converter = null };
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, dir, &cap, &.{ "inspect", "--converter", "/missing/tfq3", dir }, &out.writer, &err.writer));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "/missing/tfq3") != null);
    try std.testing.expectEqual(@as(usize, 0), cap.spawns);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "OK") == null);
}

test "TFQ3 row signs: encoder writes ABSOLUTE at the shared wire offsets" {
    const enc = @import("tfq3_encode.zig");
    const table = enc.generateTables();
    const bytes = std.mem.asBytes(&table);
    try std.testing.expectEqual(@as(u32, 0x31535254), std.mem.readInt(u32, bytes[32..36], .little));
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, bytes[36..40], .little));
    try std.testing.expectEqual(@as(usize, 16384), bytes.len);
}

test "TFQ3 row signs: generic inspect reports declaration without rejecting unmarked large records" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var tbl = encode.generateTables();
    const table_bytes = std.mem.asBytes(&tbl);
    @memset(table_bytes[32..40], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v3_tables.bin", .data = table_bytes });
    // Retain the valid, section-aligned 8320-row inspection control from the earlier declaration tests.
    const rows = 8320;
    const words = rows * 128 / 8;
    const bytes = try a.alloc(u8, std.mem.alignForward(usize, 32768 + words * 4, 16384));
    defer a.free(bytes);
    @memset(bytes, 0);
    const f = @import("glm_tfq3_check").tfq3_check;
    const h: f.NonMoeHeader = .{ .magic = f.magic_nonmoe, .version = 3, .num_tensors = 1, .pad0 = 0, .off_meta = 128, .off_scales = 16384, .off_weights = 32768, .total_scale_halfs = rows / 128, .total_weight_words = words, .pad1 = 0 };
    var m = std.mem.zeroes(f.NonMoeTensorMeta);
    @memcpy(m.name[0..7], "lm_head");
    m.R = rows;
    m.C = 128;
    m.b_bits = 4;
    m.word_count = words;
    @memcpy(bytes[0..64], std.mem.asBytes(&h));
    @memcpy(bytes[128..256], std.mem.asBytes(&m));
    try tmp.dir.writeFile(io, .{ .sub_path = "nonmoe.tffpw", .data = bytes });
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    defer err.deinit();
    const inspect = @import("tfq3_cli_inspect.zig");
    try std.testing.expectEqual(@as(u8, 0), try inspect.run(a, io, &out.writer, &err.writer, dir));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "row_signs=unmarked") != null);
    try std.testing.expectEqual(@as(usize, 0), err.written().len);
    std.mem.writeInt(u32, table_bytes[32..36], 0x31535254, .little);
    std.mem.writeInt(u32, table_bytes[36..40], 1, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v3_tables.bin", .data = table_bytes });
    try std.testing.expectEqual(@as(u8, 0), try inspect.run(a, io, &out.writer, &err.writer, dir));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "row_signs=absolute") != null);
}
