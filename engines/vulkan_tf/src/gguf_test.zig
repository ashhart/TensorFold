//! GGUF test helpers and block dequant/packing unit tests.
const std = @import("std");
const builtin = @import("builtin");
const owner = @import("gguf.zig");
const io = @import("gguf_io.zig");
const deq = @import("gguf_dequant.zig");
const pack = @import("gguf_pack.zig");
const is_windows = owner.is_windows;
const win = io.win;
const posix = io.posix;
const QK4_256_TILE_ELEMS = owner.QK4_256_TILE_ELEMS;
const QK4_256_TILE_BYTES = owner.QK4_256_TILE_BYTES;
const QK4_256_HEADER_BYTES = owner.QK4_256_HEADER_BYTES;
const QK4_128_TILE_ELEMS = owner.QK4_128_TILE_ELEMS;
const QK4_128_TILE_BYTES = owner.QK4_128_TILE_BYTES;
const QK4_128_HEADER_BYTES = owner.QK4_128_HEADER_BYTES;
const QK3_128_TILE_ELEMS = owner.QK3_128_TILE_ELEMS;
const QK3_128_TILE_BYTES = owner.QK3_128_TILE_BYTES;
const QK3_128_SUBBLOCK_BYTES = owner.QK3_128_SUBBLOCK_BYTES;
const MAX_STREAM_CHUNK = owner.MAX_STREAM_CHUNK;
const FORMAT_QK4_128 = owner.FORMAT_QK4_128;
const FORMAT_QK3_128 = owner.FORMAT_QK3_128;
const isGgufPath = owner.isGgufPath;
const qk4_256ByteSize = owner.qk4_256ByteSize;
const qk4_128ByteSize = owner.qk4_128ByteSize;
const f32ToF16Bits = deq.f32ToF16Bits;
const readF16AsF32 = deq.readF16AsF32;
const dequantQ4_0Block = deq.dequantQ4_0Block;
const dequantQ4_1Block = deq.dequantQ4_1Block;
const dequantQ5_0Block = deq.dequantQ5_0Block;
const dequantQ5_1Block = deq.dequantQ5_1Block;
const dequantQ8_0Block = deq.dequantQ8_0Block;
const dequantQ4_KBlock = deq.dequantQ4_KBlock;
const dequantQ5_KBlock = deq.dequantQ5_KBlock;
const dequantQ6_KBlock = deq.dequantQ6_KBlock;
const packQk4_256Tile = pack.packQk4_256Tile;
const packQk4_128Tile = pack.packQk4_128Tile;

pub fn dequantQk3_128TileForTest(tile: *const [QK3_128_TILE_BYTES]u8, out: *[128]f32) void {
    var v4s: [4][4]u32 = undefined;
    for (0..4) |c| {
        const chunk_off = (c >> 1) * QK3_128_SUBBLOCK_BYTES + (c & 1) * 12;
        for (0..4) |wi| {
            v4s[c][wi] = std.mem.readInt(u32, tile[chunk_off + wi * 4 ..][0..4], .little);
        }
    }
    for (0..4) |c| {
        const hdr = v4s[c & ~@as(usize, 1)][0];
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        const w0 = v4s[c][1];
        const w1 = v4s[c][2];
        const w2 = v4s[c][3];
        const base = c * 32;
        for (0..10) |i| {
            const sh: u5 = @intCast(3 * i);
            out[base + i] = sc * @as(f32, @floatFromInt((w0 >> sh) & 7)) + bi;
            out[base + 10 + i] = sc * @as(f32, @floatFromInt((w1 >> sh) & 7)) + bi;
            out[base + 20 + i] = sc * @as(f32, @floatFromInt((w2 >> sh) & 7)) + bi;
        }
        const q30: u32 = (w0 >> 30) | ((w2 >> 28) & 4);
        const q31: u32 = (w1 >> 30) | ((w2 >> 29) & 4);
        out[base + 30] = sc * @as(f32, @floatFromInt(q30)) + bi;
        out[base + 31] = sc * @as(f32, @floatFromInt(q31)) + bi;
    }
}

pub fn dequantQk4_256TileForTest(tile: *const [QK4_256_TILE_BYTES]u8, out: *[256]f32) void {
    for (0..4) |sub| {
        const hdr = std.mem.readInt(u32, tile[sub * 4 ..][0..4], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..8) |wi| {
            const word = std.mem.readInt(u32, tile[QK4_256_HEADER_BYTES + (sub * 8 + wi) * 4 ..][0..4], .little);
            for (0..8) |ni| {
                const q: u32 = (word >> @intCast(ni * 4)) & 0xF;
                out[sub * 64 + wi * 8 + ni] = sc * @as(f32, @floatFromInt(q)) + bi;
            }
        }
    }
}

pub fn dequantQk4_128TileForTest(tile: *const [QK4_128_TILE_BYTES]u8, out: *[128]f32) void {
    for (0..2) |sub| {
        const hdr = std.mem.readInt(u32, tile[sub * 4 ..][0..4], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..8) |wi| {
            const word = std.mem.readInt(u32, tile[QK4_128_HEADER_BYTES + (sub * 8 + wi) * 4 ..][0..4], .little);
            for (0..8) |ni| {
                const q: u32 = (word >> @intCast(ni * 4)) & 0xF;
                out[sub * 64 + wi * 8 + ni] = sc * @as(f32, @floatFromInt(q)) + bi;
            }
        }
    }
}

pub const TestWriter = struct {
    a: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *TestWriter) void {
        self.buf.deinit(self.a);
    }

    pub fn writeBytes(self: *TestWriter, bytes: []const u8) !void {
        try self.buf.appendSlice(self.a, bytes);
    }

    pub fn writeInt(self: *TestWriter, comptime T: type, v: T) !void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, v, .little);
        try self.buf.appendSlice(self.a, &tmp);
    }

    pub fn writeStr(self: *TestWriter, s: []const u8) !void {
        try self.writeInt(u64, s.len);
        try self.writeBytes(s);
    }

    pub fn alignTo(self: *TestWriter, al: usize) !void {
        const rem = self.buf.items.len % al;
        if (rem != 0) {
            const pad = al - rem;
            for (0..pad) |_| try self.buf.append(self.a, 0);
        }
    }
};

pub fn testWriteFile(a: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);
    if (comptime is_windows) {
        const w = struct {
            const GENERIC_WRITE: u32 = 0x40000000;
            const CREATE_ALWAYS: u32 = 2;
            extern "kernel32" fn CreateFileA([*:0]const u8, u32, u32, ?*anyopaque, u32, u32, ?win.HANDLE) callconv(.winapi) win.HANDLE;
            extern "kernel32" fn WriteFile(win.HANDLE, [*]const u8, u32, *u32, ?*anyopaque) callconv(.winapi) i32;
        };
        const h = w.CreateFileA(zpath.ptr, w.GENERIC_WRITE, 0, null, w.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.IoFailed;
        defer _ = win.CloseHandle(h);
        var off: usize = 0;
        while (off < bytes.len) {
            const chunk: u32 = @intCast(@min(bytes.len - off, MAX_STREAM_CHUNK));
            var wrote: u32 = 0;
            if (w.WriteFile(h, bytes.ptr + off, chunk, &wrote, null) == 0 or wrote == 0) return error.IoFailed;
            off += wrote;
        }
    } else {
        const p = struct {
            const O_WRONLY: c_int = 1;
            const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
            const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        };
        const fd = posix.open(zpath.ptr, p.O_WRONLY | p.O_CREAT | p.O_TRUNC, @as(c_uint, 0o644));
        if (fd < 0) return error.IoFailed;
        defer _ = posix.close(fd);
        var off: usize = 0;
        while (off < bytes.len) {
            const n = p.write(fd, bytes.ptr + off, bytes.len - off);
            if (n <= 0) return error.IoFailed;
            off += @intCast(n);
        }
    }
}

pub fn testDeleteFile(a: std.mem.Allocator, path: []const u8) void {
    const zpath = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(zpath);
    if (comptime is_windows) {
        const w = struct {
            extern "kernel32" fn DeleteFileA([*:0]const u8) callconv(.winapi) i32;
        };
        _ = w.DeleteFileA(zpath.ptr);
    } else {
        const p = struct {
            extern "c" fn unlink([*:0]const u8) c_int;
        };
        _ = p.unlink(zpath.ptr);
    }
}

test "isGgufPath and QK4 size helpers" {
    try std.testing.expect(isGgufPath("Inkling-2-Mini-Q4_K_M.gguf"));
    try std.testing.expect(isGgufPath("MODEL.GGUF"));
    try std.testing.expect(isGgufPath("/tmp/a.GgUf"));
    try std.testing.expect(!isGgufPath(".ggu"));
    try std.testing.expect(!isGgufPath("model.safetensors"));
    try std.testing.expectEqual(@as(usize, 1), FORMAT_QK4_128);
    try std.testing.expectEqual(@as(usize, 128), QK4_128_TILE_ELEMS);
    try std.testing.expectEqual(@as(usize, 72), QK4_128_TILE_BYTES);
    try std.testing.expectEqual(@as(usize, 2304 * 9 * 72), qk4_128ByteSize(2304, 1152));
    try std.testing.expectEqual(@as(usize, 2304 * 9 * 144), qk4_256ByteSize(2304, 2304));
}

test "GGML exact block dequantizers" {
    // Q4_0: d=0.5, qs[j] has lo=j%16, hi=(15-j)%16.
    var q4_0_blk: [18]u8 = undefined;
    std.mem.writeInt(u16, q4_0_blk[0..2], f32ToF16Bits(0.5), .little);
    for (0..16) |j| {
        q4_0_blk[2 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast(15 - j)) << 4);
    }
    var out32: [32]f32 = undefined;
    dequantQ4_0Block(&q4_0_blk, &out32);
    for (0..16) |j| {
        try std.testing.expectApproxEqAbs((@as(f32, @floatFromInt(@as(i32, @intCast(j)) - 8))) * 0.5, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs((@as(f32, @floatFromInt(@as(i32, @intCast(15 - j)) - 8))) * 0.5, out32[j + 16], 1e-6);
    }

    // Q4_1: d=0.25, m=-1.5.
    var q4_1_blk: [20]u8 = undefined;
    std.mem.writeInt(u16, q4_1_blk[0..2], f32ToF16Bits(0.25), .little);
    std.mem.writeInt(u16, q4_1_blk[2..4], f32ToF16Bits(-1.5), .little);
    for (0..16) |j| q4_1_blk[4 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast((j + 3) & 0xF)) << 4);
    dequantQ4_1Block(&q4_1_blk, &out32);
    for (0..16) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(j)) * 0.25 - 1.5, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt((j + 3) & 0xF)) * 0.25 - 1.5, out32[j + 16], 1e-6);
    }

    // Q5_0: d=0.5, qh toggles high bit on odd lo and even hi.
    var q5_0_blk: [22]u8 = undefined;
    std.mem.writeInt(u16, q5_0_blk[0..2], f32ToF16Bits(0.5), .little);
    const qh5: u32 = 0x5555_AAAA;
    std.mem.writeInt(u32, q5_0_blk[2..6], qh5, .little);
    for (0..16) |j| q5_0_blk[6 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast(15 - j)) << 4);
    dequantQ5_0Block(&q5_0_blk, &out32);
    for (0..16) |j| {
        const q0: i32 = @intCast(j | (((qh5 >> @intCast(j)) & 1) << 4));
        const q1: i32 = @intCast((15 - j) | (((qh5 >> @intCast(j + 16)) & 1) << 4));
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q0 - 16)) * 0.5, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q1 - 16)) * 0.5, out32[j + 16], 1e-6);
    }

    // Q5_1: d=0.25, m=2.0.
    var q5_1_blk: [24]u8 = undefined;
    std.mem.writeInt(u16, q5_1_blk[0..2], f32ToF16Bits(0.25), .little);
    std.mem.writeInt(u16, q5_1_blk[2..4], f32ToF16Bits(2.0), .little);
    std.mem.writeInt(u32, q5_1_blk[4..8], qh5, .little);
    for (0..16) |j| q5_1_blk[8 + j] = @as(u8, @intCast(j)) | (@as(u8, @intCast(15 - j)) << 4);
    dequantQ5_1Block(&q5_1_blk, &out32);
    for (0..16) |j| {
        const q0: u32 = @intCast(j | (((qh5 >> @intCast(j)) & 1) << 4));
        const q1: u32 = @intCast((15 - j) | (((qh5 >> @intCast(j + 16)) & 1) << 4));
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q0)) * 0.25 + 2.0, out32[j], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(q1)) * 0.25 + 2.0, out32[j + 16], 1e-6);
    }

    // Q8_0: d=0.125, signed i8 weights -16..15.
    var q8_0_blk: [34]u8 = undefined;
    std.mem.writeInt(u16, q8_0_blk[0..2], f32ToF16Bits(0.125), .little);
    for (0..32) |j| q8_0_blk[2 + j] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(j)) - 16)));
    dequantQ8_0Block(&q8_0_blk, &out32);
    for (0..32) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(@as(i32, @intCast(j)) - 16)) * 0.125, out32[j], 1e-6);
    }

    // Q4_K: test all 8 sub-scales including 6-bit packed high scales (j=4..7).
    var q4_k_blk: [144]u8 = @splat(0);
    std.mem.writeInt(u16, q4_k_blk[0..2], f32ToF16Bits(0.5), .little);
    std.mem.writeInt(u16, q4_k_blk[2..4], f32ToF16Bits(0.25), .little);
    const sc8 = [8]u8{ 3, 7, 11, 15, 21, 35, 49, 62 };
    const m8 = [8]u8{ 2, 4, 6, 8, 19, 33, 47, 61 };
    for (0..4) |j| {
        q4_k_blk[4 + j] = (sc8[j] & 63) | ((sc8[j + 4] >> 4) << 6);
        q4_k_blk[4 + j + 4] = (m8[j] & 63) | ((m8[j + 4] >> 4) << 6);
        q4_k_blk[4 + j + 8] = (sc8[j + 4] & 0x0F) | ((m8[j + 4] & 0x0F) << 4);
    }
    for (0..128) |i| {
        q4_k_blk[16 + i] = @as(u8, @intCast(i & 0x0F)) | (@as(u8, @intCast((i + 5) & 0x0F)) << 4);
    }
    var out256: [256]f32 = undefined;
    dequantQ4_KBlock(&q4_k_blk, &out256);
    for (0..4) |chunk| {
        const d1 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2]));
        const mm1 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2]));
        const d2 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2 + 1]));
        const mm2 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2 + 1]));
        for (0..32) |l| {
            const idx = chunk * 32 + l;
            const lo = idx & 0x0F;
            const hi = (idx + 5) & 0x0F;
            try std.testing.expectApproxEqAbs(d1 * @as(f32, @floatFromInt(lo)) - mm1, out256[chunk * 64 + l], 1e-5);
            try std.testing.expectApproxEqAbs(d2 * @as(f32, @floatFromInt(hi)) - mm2, out256[chunk * 64 + 32 + l], 1e-5);
        }
    }

    // Q5_K: reuse exact scale packing and verify 5th high bit from qh.
    var q5_k_blk: [176]u8 = @splat(0);
    std.mem.writeInt(u16, q5_k_blk[0..2], f32ToF16Bits(0.5), .little);
    std.mem.writeInt(u16, q5_k_blk[2..4], f32ToF16Bits(0.25), .little);
    @memcpy(q5_k_blk[4..16], q4_k_blk[4..16]);
    for (0..32) |l| q5_k_blk[16 + l] = @truncate(l * 37 + 11);
    @memcpy(q5_k_blk[48..176], q4_k_blk[16..144]);
    dequantQ5_KBlock(&q5_k_blk, &out256);
    for (0..4) |chunk| {
        const d1 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2]));
        const mm1 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2]));
        const d2 = 0.5 * @as(f32, @floatFromInt(sc8[chunk * 2 + 1]));
        const mm2 = 0.25 * @as(f32, @floatFromInt(m8[chunk * 2 + 1]));
        const mask_lo: u8 = @as(u8, 1) << @intCast(chunk * 2);
        const mask_hi: u8 = @as(u8, 2) << @intCast(chunk * 2);
        for (0..32) |l| {
            const idx = chunk * 32 + l;
            const lo = (idx & 0x0F) + (if ((q5_k_blk[16 + l] & mask_lo) != 0) @as(usize, 16) else 0);
            const hi = ((idx + 5) & 0x0F) + (if ((q5_k_blk[16 + l] & mask_hi) != 0) @as(usize, 16) else 0);
            try std.testing.expectApproxEqAbs(d1 * @as(f32, @floatFromInt(lo)) - mm1, out256[chunk * 64 + l], 1e-5);
            try std.testing.expectApproxEqAbs(d2 * @as(f32, @floatFromInt(hi)) - mm2, out256[chunk * 64 + 32 + l], 1e-5);
        }
    }

    // Q6_K: signed i8 scales, 2 halves, 2-bit high bits in qh, d at offset 208.
    var q6_k_blk: [210]u8 = @splat(0);
    for (0..128) |i| q6_k_blk[i] = @truncate((i * 13 + 7) & 0xFF);
    for (0..64) |i| q6_k_blk[128 + i] = @truncate((i * 29 + 3) & 0xFF);
    for (0..16) |i| q6_k_blk[192 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 8)));
    std.mem.writeInt(u16, q6_k_blk[208..210], f32ToF16Bits(0.25), .little);
    dequantQ6_KBlock(&q6_k_blk, &out256);
    for (0..2) |half| {
        const ql_p = q6_k_blk[half * 64 ..][0..64];
        const qh_p = q6_k_blk[128 + half * 32 ..][0..32];
        const sc_p = q6_k_blk[192 + half * 8 ..][0..8];
        for (0..32) |l| {
            const is = l / 16;
            const q1: i32 = @as(i32, @intCast((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4))) - 32;
            const q2: i32 = @as(i32, @intCast((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4))) - 32;
            const q3: i32 = @as(i32, @intCast((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4))) - 32;
            const q4: i32 = @as(i32, @intCast((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4))) - 32;
            const e0 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 0])))) * @as(f32, @floatFromInt(q1));
            const e1 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 2])))) * @as(f32, @floatFromInt(q2));
            const e2 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 4])))) * @as(f32, @floatFromInt(q3));
            const e3 = 0.25 * @as(f32, @floatFromInt(@as(i8, @bitCast(sc_p[is + 6])))) * @as(f32, @floatFromInt(q4));
            try std.testing.expectApproxEqAbs(e0, out256[half * 128 + l + 0], 1e-5);
            try std.testing.expectApproxEqAbs(e1, out256[half * 128 + l + 32], 1e-5);
            try std.testing.expectApproxEqAbs(e2, out256[half * 128 + l + 64], 1e-5);
            try std.testing.expectApproxEqAbs(e3, out256[half * 128 + l + 96], 1e-5);
        }
    }
}

test "QK4_256 and QK4_128 group-64 packing round-trip" {
    var vals256: [256]f32 = undefined;
    // Sub-group 0: constant value to test zero-scale guard.
    for (0..64) |i| vals256[i] = -3.25;
    // Sub-groups 1..3: exact multiples of 0.125 spanning 15 steps so quantization is exact.
    for (0..64) |i| vals256[64 + i] = -2.0 + @as(f32, @floatFromInt(i % 16)) * 0.25;
    for (0..64) |i| vals256[128 + i] = 1.0 + @as(f32, @floatFromInt((i * 3) % 16)) * 0.5;
    for (0..64) |i| vals256[192 + i] = -0.5 + @as(f32, @floatFromInt(15 - (i % 16))) * 0.125;

    var tile256: [QK4_256_TILE_BYTES]u8 = undefined;
    packQk4_256Tile(&vals256, &tile256);
    var rec256: [256]f32 = undefined;
    dequantQk4_256TileForTest(&tile256, &rec256);
    for (0..256) |i| {
        try std.testing.expectApproxEqAbs(vals256[i], rec256[i], 1e-3);
    }

    var tile128: [QK4_128_TILE_BYTES]u8 = undefined;
    packQk4_128Tile(vals256[64..192], &tile128);
    var rec128: [128]f32 = undefined;
    dequantQk4_128TileForTest(&tile128, &rec128);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(vals256[64 + i], rec128[i], 1e-3);
    }
}
