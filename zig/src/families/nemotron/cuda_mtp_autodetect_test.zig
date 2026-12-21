//! Host unit tests for Nemotron CUDA MTP head auto-detection when checkpoints omit MTP weights.
const std = @import("std");
const core = @import("core");
const native = @import("cuda_native.zig");
const weights = @import("cuda_weights.zig");
const load = @import("cuda_load.zig");
const Config = @import("config.zig").Config;

test "nemotron cuda mtp autodetect: headEnabled requires drafts, non-bolt, and loaded mtp weights" {
    try std.testing.expect(native.headEnabled(true, false, true));
    try std.testing.expect(!native.headEnabled(true, false, false));
    try std.testing.expect(!native.headEnabled(true, true, true));
    try std.testing.expect(!native.headEnabled(false, false, true));
    try std.testing.expect(!native.headEnabled(false, true, false));
}

test "nemotron cuda mtp autodetect: loadMtp disables MTP when mtp-4bit.safetensors is absent and fails closed when corrupt" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);

    var w: weights.Weights = .{ .gpa = std.testing.allocator, .config = undefined };
    var L: weights.Loader = undefined;
    L.w = &w;
    var main_ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = std.testing.io };
    defer core.checkpoint.cache.close(&main_ck);
    const c: Config = undefined;

    // Missing mtp-4bit.safetensors disables MTP cleanly instead of failing with FileNotFound.
    try weights.loadMtp(std.testing.allocator, std.testing.io, &L, &main_ck, dir, c);
    try std.testing.expect(w.mtp == null);

    // A present but corrupt mtp-4bit.safetensors must still fail closed.
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = weights.mtp_file, .data = "not a safetensors file" });
    try std.testing.expectError(error.BadSafetensors, weights.loadMtp(std.testing.allocator, std.testing.io, &L, &main_ck, dir, c));
}

test "nemotron cuda mtp autodetect: hasModeloptMtp detects presence across standard and llm prefixes" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);

    const writeSafetensors = struct {
        fn call(d: std.Io.Dir, name: []const u8, header_json: []const u8, payload: []const u8) !void {
            var buf: [512]u8 = undefined;
            std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
            @memcpy(buf[8 .. 8 + header_json.len], header_json);
            @memcpy(buf[8 + header_json.len .. 8 + header_json.len + payload.len], payload);
            try d.writeFile(std.testing.io, .{ .sub_path = name, .data = buf[0 .. 8 + header_json.len + payload.len] });
        }
    }.call;

    const zeros = [_]u8{ 0, 0, 0, 0 };
    try writeSafetensors(tmp.dir, "plain.safetensors", "{\"backbone.norm_f.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &zeros);
    var plain_ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = std.testing.io };
    defer core.checkpoint.cache.close(&plain_ck);
    try plain_ck.add(dir, "plain.safetensors");
    try std.testing.expect(!load.hasModeloptMtp(&plain_ck, "mtp."));
    try std.testing.expect(!load.hasModeloptMtp(&plain_ck, "llm.mtp."));

    try writeSafetensors(tmp.dir, "with_mtp.safetensors", "{\"mtp.layers.0.enorm.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &zeros);
    var mtp_ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = std.testing.io };
    defer core.checkpoint.cache.close(&mtp_ck);
    try mtp_ck.add(dir, "with_mtp.safetensors");
    try std.testing.expect(load.hasModeloptMtp(&mtp_ck, "mtp."));
    try std.testing.expect(!load.hasModeloptMtp(&mtp_ck, "llm.mtp."));

    try writeSafetensors(tmp.dir, "with_llm_mtp.safetensors", "{\"llm.mtp.layers.0.enorm.weight\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", &zeros);
    var llm_ck: core.Checkpoint = .{ .gpa = std.testing.allocator, .io = std.testing.io };
    defer core.checkpoint.cache.close(&llm_ck);
    try llm_ck.add(dir, "with_llm_mtp.safetensors");
    try std.testing.expect(!load.hasModeloptMtp(&llm_ck, "mtp."));
    try std.testing.expect(load.hasModeloptMtp(&llm_ck, "llm.mtp."));
}
