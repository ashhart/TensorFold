//! Single-stream Qwen4 DSpark-16 ABI. Only an explicitly configured GB10 product links these symbols.
const options = @import("dspark_options");
pub const enabled = @hasDecl(options, "dspark16") and options.dspark16;

/// The caller retains the current CUDA context and stream until close. A null handle means load failed.
pub extern fn ds16_open(dir: [*:0]const u8, stream: ?*anyopaque) ?*anyopaque;
pub extern fn ds16_reset(handle: *anyopaque, next: c_int) c_int;
/// Device BF16 rows [n,10240] and [n,8192] remain live on the caller's stream through the async read.
pub extern fn ds16_absorb(handle: *anyopaque, start: c_int, n: c_int, taps: *const anyopaque, hc4: *const anyopaque) c_int;
/// Five host ids ending in the pending anchor, two 2048-element BF16 device embeddings and block-1 host ids.
pub extern fn ds16_propose(handle: *anyopaque, anchor: c_int, block: c_int, hist: [*]const u32, embedding: *const anyopaque, mask: *const anyopaque, out: [*]u32) c_int;
pub extern fn ds16_close(handle: *anyopaque) void;
pub extern fn ds16_error() [*:0]const u8;
/// Independent workspace, KV and position. Weights and caller-owned CUDA stream are shared.
pub extern fn ds16_fork(handle: *anyopaque) ?*anyopaque;
pub const weights_bytes: usize = 2894383616;
pub const workspace_bytes: usize = 56305280;

const std = @import("std");
const File = struct { name: []const u8, size: u64, sha256: *const [64]u8 };
const expected = [_]File{
    .{ .name = "config.json", .size = 4896, .sha256 = "7dcf2e39e8abcff109932a1d69e8e0e8387354cecae5a6c6bc862d9015c0ab95" },
    .{ .name = "vocab_q4_dspark_32768.bin", .size = 131072, .sha256 = "2189d2ccdd337d1bfe8d2bc9b00e51fd6bdf1e8f4a61f9186396329965cc0b40" },
    .{ .name = "q4_dspark16_markov_int8.bin", .size = 8519704, .sha256 = "01666d97aa5fa977ced75509918b87e1f74bcd4d209cc780eaf22f9c6598e706" },
    .{ .name = "q4_dspark16_3bit_had32.bin", .size = 138447520, .sha256 = "dc0fd7c26d0f35e9dae189ecc3d124a873093f1b05ca399353c59afb100f0d0c" },
    .{ .name = "model.safetensors", .size = 2996204552, .sha256 = "865b8643d279de019218256211f4989cad3ce0a12e6d0578a8394f63059eeed1" },
};

/// Verify the complete pinned v3 Q3 payload before allocating GPU resources. HF snapshot symlinks are allowed.
pub fn verify(io: std.Io, path: []const u8) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    try verifyDirectory(io, dir, &expected);
}

fn verifyDirectory(io: std.Io, dir: std.Io.Dir, files: []const File) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, "model.safetensors.index.json")) return error.DSparkShardIndex;
        if (std.mem.endsWith(u8, entry.name, ".safetensors") and !std.mem.eql(u8, entry.name, "model.safetensors")) return error.DSparkUnexpectedShard;
    }
    for (files) |row| {
        const file = try dir.openFile(io, row.name, .{});
        defer file.close(io);
        const info = try file.stat(io);
        if (info.kind != .file or info.size != row.size) return error.DSparkFileSize;
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        var buf: [65536]u8 = undefined;
        var offset: u64 = 0;
        while (offset < row.size) {
            const slice = buf[0..@min(row.size - offset, buf.len)];
            if (try file.readPositionalAll(io, slice, offset) != slice.len) return error.DSparkTruncated;
            hash.update(slice);
            offset += slice.len;
        }
        const actual = std.fmt.bytesToHex(hash.finalResult(), .lower);
        if (!std.mem.eql(u8, &actual, row.sha256)) return error.DSparkDigestMismatch;
    }
}

test "DSpark-16 refuses truncated, changed and redirected payloads before CUDA" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const io = t.io;
    const files = [_]File{.{ .name = "config.json", .size = 3, .sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" }};
    try t.expectError(error.FileNotFound, verifyDirectory(io, tmp.dir, &files));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "ab" });
    try t.expectError(error.DSparkFileSize, verifyDirectory(io, tmp.dir, &files));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "abb" });
    try t.expectError(error.DSparkDigestMismatch, verifyDirectory(io, tmp.dir, &files));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "abc" });
    try verifyDirectory(io, tmp.dir, &files);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
    try t.expectError(error.DSparkShardIndex, verifyDirectory(io, tmp.dir, &files));
    try tmp.dir.deleteFile(io, "model.safetensors.index.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "other.safetensors", .data = "" });
    try t.expectError(error.DSparkUnexpectedShard, verifyDirectory(io, tmp.dir, &files));
}

test "DSpark-16 links the static ABI and rejects bad inputs without a device" {
    if (!enabled) return error.SkipZigTest;
    try std.testing.expect(ds16_open("", null) == null);
    try std.testing.expect(std.mem.span(ds16_error()).len > 0);
    std.mem.doNotOptimizeAway(&ds16_absorb);
    std.mem.doNotOptimizeAway(&ds16_propose);
    std.mem.doNotOptimizeAway(&ds16_fork);
    std.mem.doNotOptimizeAway(&ds16_reset);
    std.mem.doNotOptimizeAway(&ds16_close);
}
