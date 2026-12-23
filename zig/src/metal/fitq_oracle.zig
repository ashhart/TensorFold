//! Independent file-tile and FP32 execution mirror; no calls into the reference decoder or codebook functions.
const std = @import("std");
const fitq = @import("fitq");

fn word(p: []const u8, j: usize) u32 {
    return std.mem.readInt(u32, p[j * 4 ..][0..4], .little);
}

fn window(p: []const u8, words: usize, end: usize, bits: usize) u32 {
    var x: u32 = 0;
    for (0..bits) |i| {
        const b = (end + words * 32 - bits + i) % (words * 32);
        x = (x << 1) | ((word(p, b / 32) >> @as(u5, @intCast(31 - b % 32))) & 1);
    }
    return x;
}

pub fn integer(r: *const fitq.Record, row: usize, col: usize) u8 {
    std.debug.assert(!r.isFitq2());
    if (r.kind == .plain8) return r.parts.u8[row * r.shape[1] + col];
    const c = @backingInt(r.code.?);
    const words = [_]usize{ 16, 20, 24, 28, 32, 40, 48 };
    const steps = [_]usize{ 8, 10, 12, 6, 8, 8, 8 };
    const w = words[c];
    const p = r.parts.streams[((row / 16) * (r.shape[1] / 16) + col / 16) * w * 4 ..][0 .. w * 4];
    const v = (row % 16) * 16 + col % 16;
    const t = v / 4;
    const wc = if (c < 3) w else 2 * steps[c];
    const x = window(p, wc, (t + 1) * steps[c], if (c == 3) 24 else 32);
    var q: u32 = undefined;
    if (c < 3) {
        const sy = [_]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
        const m = x *% sy[t % 4];
        q = (m & 0x87878787) *% 17 +% m;
    } else {
        const k0 = [_]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
        const k1 = [_]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };
        const m = x *% k0[t % 4];
        q = (m & 0x0F0F0F0F) +% ((m >> 4) & 0x0F0F0F0F);
        if (c != 3) q +%= (x *% k1[t % 4]) & 0x0F0F0F0F;
        const fb: usize = if (c < 5) 2 else if (c == 5) 3 else 4;
        const fine = p[wc * 4 ..];
        var f: u32 = 0;
        for (0..4) |b| {
            const raw: u32 = if (fb == 3) blk: {
                const j = 3 * (t / 8);
                const a = (word(fine, j) >> @as(u5, @intCast(8 * b))) & 255;
                const d = (word(fine, j + 1) >> @as(u5, @intCast(8 * b))) & 255;
                const e = (word(fine, j + 2) >> @as(u5, @intCast(8 * b))) & 255;
                break :blk switch (t % 8) {
                    0 => a & 7,
                    1 => (a >> 3) & 7,
                    2 => d & 7,
                    3 => (d >> 3) & 7,
                    4 => e & 7,
                    5 => (e >> 3) & 7,
                    6 => (a >> 6) | ((d >> 4) & 4),
                    else => (d >> 7) | ((e >> 5) & 6),
                };
            } else (word(fine, t / (8 / fb)) >> @as(u5, @intCast(8 * b + fb * (t % (8 / fb))))) &
                ((@as(u32, 1) << @as(u5, @intCast(fb))) - 1);
            f |= raw << @as(u5, @intCast(8 * b));
        }
        const scale: u32 = if (c >= 5) 4 else 1;
        const delta: u32 = if (c == 5) 7 else if (c == 6) 3 else 4;
        q = scale *% q +% delta *% f;
    }
    return @truncate(q >> @as(u5, @intCast(8 * (v % 4))));
}

pub fn weight(r: *const fitq.Record, row: usize, col: usize) f32 {
    @setFloatMode(.strict);
    std.debug.assert(!r.isFitq2());
    const centres = [_]f32{ 126.35546875, 126.35546875, 126.35546875, 21, 28.5, 114.5, 112.5, 128 };
    const c: usize = if (r.kind == .plain8) 7 else @backingInt(r.code.?);
    const q: f32 = @as(f32, @floatFromInt(integer(r, row, col))) - centres[c];
    const u: f32 = if (c == 7) q else q * @as(f32, @floatCast(r.unit));
    const h = std.mem.readInt(u16, r.parts.s_row[2 * row ..][0..2], .little);
    return u * @as(f32, @floatCast(@as(f16, @bitCast(h))));
}

pub fn sign(bits: []const u8, i: usize) u32 {
    return (bits[i / 8] >> @as(u3, @intCast(i % 8))) & 1;
}

pub fn neg(x: f32, s: u32) f32 {
    return @bitCast(@as(u32, @bitCast(x)) ^ (s << 31));
}

pub fn root(b: usize) f32 {
    return switch (b) {
        128 => @bitCast(@as(u32, 0x413504F3)),
        256 => 16,
        512 => @bitCast(@as(u32, 0x41B504F3)),
        else => 1,
    };
}

/// Ascending Sylvester stages, one FP32 add/subtract each, then division by the rounded FP32 root.
pub fn rotate(x: []f32, block: usize, bits: []const u8, after: bool) void {
    @setFloatMode(.strict);
    std.debug.assert(block == 1 or block == 128 or block == 256 or block == 512);
    std.debug.assert(x.len % block == 0);
    if (block == 1) return;
    if (!after) for (x, 0..) |*v, i| {
        v.* = neg(v.*, sign(bits, i));
    };
    var base: usize = 0;
    while (base < x.len) : (base += block) {
        var h: usize = 1;
        while (h < block) : (h *= 2) {
            for (0..block / 2) |p| {
                const j = base + 2 * h * (p / h) + p % h;
                const a = x[j];
                const b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (x, 0..) |*v, i| {
        v.* /= root(block);
        if (after) v.* = neg(v.*, sign(bits, i));
    }
}

pub fn bf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (u & 0x7FFFFFFF > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

/// X and Y are one BF16 row; scratch is K + N floats. Expert routes select records outside this routine.
pub fn gemv(r: *const fitq.Record, si: []const u8, x: []const u16, y: []u16, scratch: []f32) void {
    @setFloatMode(.strict);
    const n = r.shape[0];
    const k = r.shape[1];
    const input = scratch[0..k];
    const output = scratch[k..][0..n];
    for (input, x[0..k]) |*v, b| v.* = @bitCast(@as(u32, b) << 16);
    rotate(input, r.rot_in, si, false);
    for (output, 0..) |*v, row| {
        var sum: f32 = 0;
        for (input, 0..) |a, col| {
            const product: f32 = weight(r, row, col) * a;
            sum = sum + product;
        }
        v.* = sum;
    }
    rotate(output, r.rot_out, r.parts.out_signs, true);
    for (y[0..n], output) |*v, f| v.* = bf16(f);
}

pub fn moe(records: []const fitq.Record, signs_in: []const []const u8, x: []const u16, routes: []const u32, topk: usize, y: []u16, scratch: []f32) void {
    const n = records[0].shape[0];
    const k = records[0].shape[1];
    for (routes, 0..) |expert, slot| {
        const out = y[slot * n ..][0..n];
        if (expert >= records.len) {
            @memset(out, 0);
            continue;
        }
        gemv(&records[expert], signs_in[expert], x[(slot / topk) * k ..][0..k], out, scratch);
    }
}
