//! Native expert values are checked in HF orientation for gate/up and down at small and Qwen4 hidden widths.
const std = @import("std");
const ex = @import("exlr8_experts.zig");
const meta = @import("exlr8_metadata.zig");
const xxh = @import("xxhash64.zig");
const a = std.testing.allocator;

test "EXLR8 native: MXFP4 and FP8B32 units preserve orientation, scale indexing and checksums" {
    if (comptime @hasDecl(ex, "Native")) try native() else return error.MissingExlr8NativeStores;
}
fn native() !void {
    for ([_]usize{ 128, 2048 }) |hidden| for ([_]bool{ false, true }) |down| {
        for ([_]meta.Store{ .mxfp4, .fp8b32 }) |store| {
            const rows = if (down) hidden else 128;
            const cols = if (down) 128 else hidden;
            const bytes = try a.alloc(u8, try store.unitBytes(hidden));
            defer a.free(bytes);
            const codes = if (store == .mxfp4) rows * cols / 2 else rows * cols;
            for (bytes[0..codes], 0..) |*byte, i| byte.* = if (store == .mxfp4) @truncate(i * 17 + 3) else @as(u8, @intCast(i % 120)) | (if (i & 1 == 0) @as(u8, 0) else 128);
            for (bytes[codes..], 0..) |*byte, i| byte.* = @intCast(125 + i % 5);
            const n: ex.Native = .{ .store = store, .hidden = hidden, .down = down, .bytes = bytes, .checksum = xxh.hash(0, bytes) };
            try std.testing.expect(n.verify());
            const out = try a.alloc(f32, rows * cols);
            defer a.free(out);
            try n.decode(out);
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(out), &digest, .{});
            const hex = std.fmt.bytesToHex(digest, .lower);
            inline for (@import("exlr8_native_vectors.zig").cases) |case| {
                if (hidden == case[0] and down == case[1] and std.mem.eql(u8, @tagName(store), case[2]))
                    try std.testing.expectEqualStrings(case[3], &hex);
            }
            var p = @import("exlr8_pack.zig").Pack.init(a);
            defer p.deinit();
            const native_rows = try p.native(n);
            const job = p.dense_jobs.items[native_rows.job];
            const actual = try a.alloc(f32, out.len);
            defer a.free(actual);
            tf_exlr8_v4_host_dense(p.bytes.items.ptr, job.format, job.outs, job.ins, job.w, job.s, job.pad0, actual.ptr);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out), std.mem.sliceAsBytes(actual));
            bytes[0] ^= 1;
            try std.testing.expect(!n.verify());
            var invalid = n;
            invalid.bytes = bytes[0 .. bytes.len - 1];
            try std.testing.expectError(error.BadExlr8NativeUnit, invalid.decode(out));
        }
    };
}

test "EXLR8 half: dynamic hidden width and mixed codebook id participate in its exact checksum" {
    const bytes: [16 * 16 * 16]u8 = @splat(3);
    const channels: [128]f16 = @splat(1);
    const blocks: [16]f16 = @splat(1);
    const signs: [2048]i8 = @splat(1);
    var hash = xxh.Hasher.init(0);
    hash.update(&bytes);
    hash.update(std.mem.sliceAsBytes(&channels));
    hash.update(std.mem.sliceAsBytes(&blocks));
    hash.update(&.{1});
    const h: ex.Half = .{ .k = 1, .half_width = 3, .book = .pmul1x_f16, .dims = 2048, .proj = .gate, .trellis = &bytes, .chan = &channels, .block = &blocks, .signs = &signs, .checksum = hash.final(), .codebook_id = 1 };
    try std.testing.expectEqual(@as(usize, 2048), h.rows());
    try std.testing.expectEqual(@as(usize, 128), h.cols());
    try std.testing.expectEqual(@as(u8, 3), (try h.spec()).halves);
    try std.testing.expect(h.verify());
    var wrong = h;
    wrong.codebook_id = 0;
    try std.testing.expect(!wrong.verify());
}

extern fn tf_exlr8_v4_host_dense(bytes: [*]const u8, format: c_uint, outs: c_uint, ins: c_uint, w: u64, s: u64, tag: c_uint, out: [*]f32) void;

test "EXLR8 native: extreme powers scale the value without overflowing an intermediate or zero times infinity" {
    for ([_]meta.Store{ .mxfp4, .fp8b32 }) |store| {
        const bytes = try a.alloc(u8, try store.unitBytes(128));
        defer a.free(bytes);
        @memset(bytes, 0);
        const codes = if (store == .mxfp4) @as(usize, 8192) else 16384;
        @memset(bytes[codes..], 127);
        bytes[codes] = 255;
        bytes[0] = if (store == .mxfp4) 0x91 else 0x30;
        if (store == .fp8b32) bytes[1] = 0xb0;
        const n: ex.Native = .{ .store = store, .hidden = 128, .down = false, .bytes = bytes, .checksum = xxh.hash(0, bytes) };
        const out = try a.alloc(f32, 16384);
        defer a.free(out);
        try n.decode(out);
        try std.testing.expectEqual(@as(f32, 0x1p127), out[0]);
        try std.testing.expectEqual(@as(f32, -0x1p127), out[1]);
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(out[2])));
        var p = @import("exlr8_pack.zig").Pack.init(a);
        defer p.deinit();
        const rows = try p.native(n);
        const j = p.dense_jobs.items[rows.job];
        const actual = try a.alloc(f32, out.len);
        defer a.free(actual);
        tf_exlr8_v4_host_dense(p.bytes.items.ptr, j.format, j.outs, j.ins, j.w, j.s, j.pad0, actual.ptr);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out), std.mem.sliceAsBytes(actual));
    }
}
