//! 8-bit RGB resizes, width first: Keys' cubic (a = -0.5), Pillow's triangle or Lanczos-3 (RGBA too), wider shrinking.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Where the fixed-point weights keep their fraction bits.
pub const Kind = enum {
    pillow, // Pillow's Image.resize(BICUBIC): 22 bits
    torch, // torch's antialiased uint8 bicubic: int16 weights at the most bits (at most 22) the largest allows
};

/// The kernel: Keys' cubic, the triangle of Pillow's BILINEAR (Step3-VL), or Pillow's LANCZOS (MiniMax-H3-Image).
pub const Filter = enum {
    bicubic,
    bilinear,
    lanczos,

    fn support(f: Filter) f64 {
        return switch (f) {
            .bicubic => 2,
            .bilinear => 1,
            .lanczos => 3,
        };
    }

    fn at(f: Filter, x: f64) f64 {
        return switch (f) {
            .bicubic => cubic(x),
            .bilinear => if (@abs(x) < 1) 1 - @abs(x) else 0,
            .lanczos => if (@abs(x) < 3) sinc(x) * sinc(x / 3) else 0,
        };
    }
};

/// sin(pi x) / (pi x), and 1 at 0.
fn sinc(x: f64) f64 {
    if (x == 0) return 1;
    const t = x * std.math.pi;
    return @sin(t) / t;
}

/// Pixel rows `stride` bytes apart, `channels` bytes a pixel (3 RGB, or 4 RGBA with each channel alike).
pub const View = struct {
    pixels: []const u8,
    width: usize,
    height: usize,
    stride: usize,
    channels: usize = 3,

    pub fn of(pixels: []const u8, width: usize, height: usize) View {
        return .{ .pixels = pixels, .width = width, .height = height, .stride = width * 3 };
    }

    /// Packed rows of `channels` bytes a pixel.
    pub fn ofChannels(pixels: []const u8, width: usize, height: usize, channels: usize) View {
        return .{ .pixels = pixels, .width = width, .height = height, .stride = width * channels, .channels = channels };
    }
};

/// `src` resized to `w` x `h` (bicubic) in a new buffer the caller frees.
pub fn resize(a: Allocator, kind: Kind, src: View, w: usize, h: usize) Allocator.Error![]u8 {
    return resizeWith(a, kind, .bicubic, src, w, h);
}

/// `resize` with `filter`'s kernel.
pub fn resizeWith(a: Allocator, kind: Kind, filter: Filter, src: View, w: usize, h: usize) Allocator.Error![]u8 {
    const out = try a.alloc(u8, w * h * src.channels);
    errdefer a.free(out);
    try intoWith(a, kind, filter, src, w, h, out);
    return out;
}

/// `src` resized to `w` x `h` (bicubic) into `out` (packed rows); a pass keeping its size is skipped: equal sizes copy.
pub fn into(a: Allocator, kind: Kind, src: View, w: usize, h: usize, out: []u8) Allocator.Error!void {
    return intoWith(a, kind, .bicubic, src, w, h, out);
}

/// Global worker slot budget so parallel multi-image prepares never oversubscribe CPU cores.
var worker_slots: std.atomic.Value(usize) = .init(0);
const max_workers: usize = 8;

fn acquireWorkers(work_items: usize, min_per_worker: usize) usize {
    if (work_items < min_per_worker * 2) return 1;
    const want = @min(max_workers, work_items / min_per_worker);
    if (want <= 1) return 1;
    var cur = worker_slots.load(.monotonic);
    while (cur < max_workers) {
        const avail = max_workers - cur;
        const extra = @min(want - 1, avail);
        if (extra == 0) return 1;
        if (worker_slots.cmpxchgWeak(cur, cur + extra, .acquire, .monotonic)) |now| {
            cur = now;
        } else {
            return 1 + extra;
        }
    }
    return 1;
}

fn releaseWorkers(n: usize) void {
    if (n > 1) _ = worker_slots.fetchSub(n - 1, .release);
}

fn horizRows(src: View, dst: []u8, w: usize, t: *const Taps, y0: usize, y1: usize) void {
    const ch = src.channels;
    const use_i32 = t.bits <= 15;
    if (ch == 3 and use_i32) {
        const half32: i32 = @intCast(t.half());
        const sh: u5 = t.bits;
        for (y0..y1) |y| {
            const row = src.pixels[y * src.stride ..][0 .. src.width * 3];
            const to = dst[y * w * 3 ..][0 .. w * 3];
            for (0..w) |x| {
                const first, const k = t.at(x);
                var a0: i32 = half32;
                var a1: i32 = half32;
                var a2: i32 = half32;
                var src_i = first * 3;
                for (k) |kv| {
                    a0 += @as(i32, row[src_i]) * kv;
                    a1 += @as(i32, row[src_i + 1]) * kv;
                    a2 += @as(i32, row[src_i + 2]) * kv;
                    src_i += 3;
                }
                to[x * 3] = @intCast(std.math.clamp(a0 >> sh, 0, 255));
                to[x * 3 + 1] = @intCast(std.math.clamp(a1 >> sh, 0, 255));
                to[x * 3 + 2] = @intCast(std.math.clamp(a2 >> sh, 0, 255));
            }
        }
        return;
    }
    for (y0..y1) |y| {
        const row = src.pixels[y * src.stride ..][0 .. src.width * ch];
        const to = dst[y * w * ch ..][0 .. w * ch];
        for (0..w) |x| {
            const first, const k = t.at(x);
            for (0..ch) |c| {
                var acc = t.half();
                for (k, 0..) |kv, j| acc += @as(i64, row[(first + j) * ch + c]) * kv;
                to[x * ch + c] = t.round(acc);
            }
        }
    }
}

fn vertRows(mid: View, out: []u8, row_bytes: usize, t: *const Taps, y0: usize, y1: usize) void {
    const use_i32 = t.bits <= 15;
    if (use_i32) {
        const half_v: @Vector(16, i32) = @splat(@as(i32, @intCast(t.half())));
        const zero_v: @Vector(16, i32) = @splat(0);
        const max_v: @Vector(16, i32) = @splat(255);
        const sh_v: @Vector(16, u5) = @splat(t.bits);
        const half32: i32 = @intCast(t.half());
        const sh: u5 = t.bits;
        for (y0..y1) |y| {
            const first, const k = t.at(y);
            const to = out[y * row_bytes ..][0..row_bytes];
            var i: usize = 0;
            while (i + 16 <= row_bytes) : (i += 16) {
                var acc = half_v;
                for (k, 0..) |kv, j| {
                    const p: @Vector(16, u8) = mid.pixels[(first + j) * mid.stride + i ..][0..16].*;
                    const pv: @Vector(16, i32) = p;
                    const kv_v: @Vector(16, i32) = @splat(kv);
                    acc += pv * kv_v;
                }
                const shifted = std.math.clamp(acc >> sh_v, zero_v, max_v);
                const res: @Vector(16, u8) = @intCast(shifted);
                to[i..][0..16].* = res;
            }
            while (i < row_bytes) : (i += 1) {
                var acc: i32 = half32;
                for (k, 0..) |kv, j| acc += @as(i32, mid.pixels[(first + j) * mid.stride + i]) * kv;
                to[i] = @intCast(std.math.clamp(acc >> sh, 0, 255));
            }
        }
        return;
    }
    const half_v: @Vector(8, i64) = @splat(t.half());
    const zero_v: @Vector(8, i64) = @splat(0);
    const max_v: @Vector(8, i64) = @splat(255);
    const sh_v: @Vector(8, u6) = @splat(t.bits);
    for (y0..y1) |y| {
        const first, const k = t.at(y);
        const to = out[y * row_bytes ..][0..row_bytes];
        var i: usize = 0;
        while (i + 8 <= row_bytes) : (i += 8) {
            var acc = half_v;
            for (k, 0..) |kv, j| {
                const p: @Vector(8, u8) = mid.pixels[(first + j) * mid.stride + i ..][0..8].*;
                const pv: @Vector(8, i64) = p;
                const kv_v: @Vector(8, i64) = @splat(kv);
                acc += pv * kv_v;
            }
            const shifted = std.math.clamp(acc >> sh_v, zero_v, max_v);
            const res: @Vector(8, u8) = @intCast(shifted);
            to[i..][0..8].* = res;
        }
        while (i < row_bytes) : (i += 1) {
            var acc = t.half();
            for (k, 0..) |kv, j| acc += @as(i64, mid.pixels[(first + j) * mid.stride + i]) * kv;
            to[i] = t.round(acc);
        }
    }
}

/// `into` with `filter`'s kernel.
pub fn intoWith(a: Allocator, kind: Kind, filter: Filter, src: View, w: usize, h: usize, out: []u8) Allocator.Error!void {
    const ch = src.channels;
    std.debug.assert(out.len == w * h * ch);
    var mid = src;
    var wide: ?[]u8 = null;
    defer if (wide) |p| a.free(p);
    if (w != src.width) {
        const dst = if (h == src.height) out else blk: {
            wide = try a.alloc(u8, w * src.height * ch);
            break :blk wide.?;
        };
        var t = try Taps.init(a, kind, filter, src.width, w);
        defer t.deinit(a);
        const nw = if (src.height * w >= 262144) acquireWorkers(src.height, 64) else 1;
        defer releaseWorkers(nw);
        if (nw == 1) {
            horizRows(src, dst, w, &t, 0, src.height);
        } else {
            var threads: [max_workers - 1]?std.Thread = @splat(null);
            const chunk = (src.height + nw - 1) / nw;
            for (1..nw) |wi| {
                const y0 = wi * chunk;
                const y1 = @min(src.height, y0 + chunk);
                if (y0 >= y1) continue;
                threads[wi - 1] = std.Thread.spawn(.{}, horizRows, .{ src, dst, w, &t, y0, y1 }) catch blk: {
                    horizRows(src, dst, w, &t, y0, y1);
                    break :blk null;
                };
            }
            horizRows(src, dst, w, &t, 0, @min(src.height, chunk));
            for (threads) |th| if (th) |x| x.join();
        }
        mid = View.ofChannels(dst, w, src.height, ch);
    }
    if (h != src.height) {
        var t = try Taps.init(a, kind, filter, src.height, h);
        defer t.deinit(a);
        const row_bytes = w * ch;
        const nw = if (h * w >= 262144) acquireWorkers(h, 64) else 1;
        defer releaseWorkers(nw);
        if (nw == 1) {
            vertRows(mid, out, row_bytes, &t, 0, h);
        } else {
            var threads: [max_workers - 1]?std.Thread = @splat(null);
            const chunk = (h + nw - 1) / nw;
            for (1..nw) |wi| {
                const y0 = wi * chunk;
                const y1 = @min(h, y0 + chunk);
                if (y0 >= y1) continue;
                threads[wi - 1] = std.Thread.spawn(.{}, vertRows, .{ mid, out, row_bytes, &t, y0, y1 }) catch blk: {
                    vertRows(mid, out, row_bytes, &t, y0, y1);
                    break :blk null;
                };
            }
            vertRows(mid, out, row_bytes, &t, 0, @min(h, chunk));
            for (threads) |th| if (th) |x| x.join();
        }
    } else if (w == src.width) {
        for (0..h) |y| @memcpy(out[y * w * ch ..][0 .. w * ch], src.pixels[y * src.stride ..][0 .. w * ch]);
    }
}

/// Keys' cubic convolution kernel at a = -0.5, by Horner's rule (the one value both libraries compute).
fn cubic(x0: f64) f64 {
    const a = -0.5;
    const x = @abs(x0);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
    return 0;
}

/// Each destination index's first source index and its normalized weights, before any rounding to fixed point.
pub const Weights = struct {
    first: []usize,
    count: []usize,
    real: []f64, // `size` slots a destination index, the first `count` in use
    size: usize,

    /// One axis's weights from its sizes: torch's antialiased float resize reads them as they are.
    pub fn init(a: Allocator, filter: Filter, in: usize, out: usize) Allocator.Error!Weights {
        const scale = @as(f64, @floatFromInt(in)) / @as(f64, @floatFromInt(out));
        const stretch = @max(scale, 1.0); // shrinking widens the kernel by the factor: the antialiased form
        const support = filter.support() * stretch;
        const inv = 1 / stretch; // both libraries scale by the reciprocal
        const size = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;
        const first = try a.alloc(usize, out);
        errdefer a.free(first);
        const count = try a.alloc(usize, out);
        errdefer a.free(count);
        const real = try a.alloc(f64, out * size);
        @memset(real, 0);
        for (0..out) |i| {
            const center = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
            const lo: usize = @intFromFloat(@max(center - support + 0.5, 0));
            const hi = @min(@as(usize, @intFromFloat(center + support + 0.5)), in);
            first[i] = lo;
            count[i] = @min(hi -| lo, size);
            const k = real[i * size ..][0..count[i]];
            var total: f64 = 0;
            for (k, 0..) |*v, j| {
                v.* = filter.at((@as(f64, @floatFromInt(lo + j)) - center + 0.5) * inv);
                total += v.*;
            }
            if (total != 0) for (k) |*v| {
                v.* /= total;
            };
        }
        return .{ .first = first, .count = count, .real = real, .size = size };
    }

    pub fn deinit(w: *Weights, a: Allocator) void {
        a.free(w.first);
        a.free(w.count);
        a.free(w.real);
    }

    pub fn at(w: *const Weights, i: usize) struct { usize, []const f64 } {
        return .{ w.first[i], w.real[i * w.size ..][0..w.count[i]] };
    }
};

/// Each destination index's first source index and fixed-point weights, from one axis's sizes.
pub const Taps = struct {
    first: []usize,
    count: []usize,
    weights: []i32, // `size` slots a destination index, the first `count` in use
    size: usize,
    bits: u5,

    pub fn init(a: Allocator, kind: Kind, filter: Filter, in: usize, out: usize) Allocator.Error!Taps {
        const f = try Weights.init(a, filter, in, out);
        errdefer a.free(f.first);
        errdefer a.free(f.count);
        defer a.free(f.real);
        const first = f.first;
        const count = f.count;
        const real = f.real;
        const size = f.size;
        var most: f64 = 0;
        for (real) |v| most = @max(most, @abs(v));
        const bits: u5 = switch (kind) {
            .pillow => 22,
            .torch => blk: {
                var b: u5 = 0;
                while (b < 22 and @as(i64, @intFromFloat(0.5 + most * @as(f64, @floatFromInt(@as(u32, 2) << b)))) < 1 << 15) b += 1;
                break :blk b;
            },
        };
        const weights = try a.alloc(i32, out * size);
        const one: f64 = @floatFromInt(@as(u32, 1) << bits);
        for (weights, real) |*q, v| q.* = @intFromFloat(if (v < 0) -0.5 + v * one else 0.5 + v * one);
        return .{ .first = first, .count = count, .weights = weights, .size = size, .bits = bits };
    }

    pub fn deinit(t: *Taps, a: Allocator) void {
        a.free(t.first);
        a.free(t.count);
        a.free(t.weights);
    }

    fn at(t: *const Taps, i: usize) struct { usize, []const i32 } {
        return .{ t.first[i], t.weights[i * t.size ..][0..t.count[i]] };
    }

    fn half(t: *const Taps) i64 {
        return if (t.bits == 0) 0 else @as(i64, 1) << (t.bits - 1);
    }

    fn round(t: *const Taps, acc: i64) u8 {
        return @intCast(std.math.clamp(acc >> t.bits, 0, 255));
    }
};

/// torch's antialiased bicubic on float samples, sums fused as its arm64 build fuses them: RGB to f32 [3][h][w].
pub fn bicubicPlanes(a: Allocator, src: View, w: usize, h: usize, out: []f32) Allocator.Error!void {
    std.debug.assert(src.channels == 3 and out.len == 3 * w * h);
    const mid = if (h == src.height) out else try a.alloc(f32, 3 * src.height * w);
    defer if (h != src.height) a.free(mid);
    if (w != src.width) {
        var t = try FloatTaps.init(a, src.width, w);
        defer t.deinit(a);
        for (0..src.height) |y| {
            const row = src.pixels[y * src.stride ..][0 .. src.width * 3];
            for (0..w) |x| {
                const first, const k = t.at(x);
                for (0..3) |c| {
                    var acc = sample(row[first * 3 + c]) * k[0]; // a window always holds a sample
                    for (k[1..], first + 1..) |kv, i| acc = @mulAdd(f32, sample(row[i * 3 + c]), kv, acc);
                    mid[(c * src.height + y) * w + x] = acc;
                }
            }
        }
    } else for (0..src.height) |y| for (0..w) |x| for (0..3) |c| {
        mid[(c * src.height + y) * w + x] = sample(src.pixels[y * src.stride + x * 3 + c]);
    };
    if (h == src.height) return;
    var t = try FloatTaps.init(a, src.height, h);
    defer t.deinit(a);
    for (0..3) |c| for (0..h) |y| {
        const first, const k = t.at(y);
        const plane = mid[c * src.height * w ..][0 .. src.height * w];
        for (out[(c * h + y) * w ..][0..w], 0..) |*o, x| {
            var acc = plane[first * w + x] * k[0];
            for (k[1..], first + 1..) |kv, i| acc = @mulAdd(f32, plane[i * w + x], kv, acc);
            o.* = acc;
        }
    };
}

fn sample(v: u8) f32 {
    return @floatFromInt(v);
}

/// Keys' kernel at a = -0.5 in float32 with fused multiply-adds, as the float path's arm64 build weighs a tap.
fn cubic32(x0: f32) f32 {
    const a: f32 = -0.5;
    const x = @abs(x0);
    if (x < 1) return @mulAdd(f32, @mulAdd(f32, a + 2, x, -(a + 3)) * x, x, 1);
    if (x < 2) return @mulAdd(f32, @mulAdd(f32, @mulAdd(f32, a, x, -5 * a), x, 8 * a), x, -4 * a);
    return 0;
}

/// One axis's float taps: a window widened by the shrink factor, centre and offsets in float32, weights summing to one.
const FloatTaps = struct {
    first: []usize,
    count: []usize,
    weights: []f32,
    size: usize,

    fn init(a: Allocator, in: usize, out: usize) Allocator.Error!FloatTaps {
        const scale = @as(f32, @floatFromInt(in)) / @as(f32, @floatFromInt(out));
        const support: f32 = if (scale >= 1) 2 * scale else 2;
        const inv: f32 = if (scale >= 1) @floatCast(1 / @as(f64, scale)) else 1;
        const size = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;
        const first = try a.alloc(usize, out);
        errdefer a.free(first);
        const count = try a.alloc(usize, out);
        errdefer a.free(count);
        const weights = try a.alloc(f32, out * size);
        @memset(weights, 0);
        for (0..out) |i| {
            const center: f32 = @floatCast(@as(f64, scale) * (@as(f64, @floatFromInt(i)) + 0.5));
            const lo_at = @as(f64, center - support) + 0.5;
            const lo: usize = if (lo_at > 0) @intFromFloat(lo_at) else 0;
            const hi = @min(@as(usize, @intFromFloat(@as(f64, center + support) + 0.5)), in);
            first[i] = lo;
            count[i] = @min(hi -| lo, size);
            const k = weights[i * size ..][0..count[i]];
            var total: f32 = 0;
            for (k, 0..) |*v, j| {
                const d = @as(f32, @floatFromInt(lo + j)) - center;
                v.* = cubic32(@floatCast((@as(f64, d) + 0.5) * inv));
                total += v.*;
            }
            if (total != 0) for (k) |*v| {
                v.* /= total;
            };
        }
        return .{ .first = first, .count = count, .weights = weights, .size = size };
    }

    fn deinit(t: *FloatTaps, a: Allocator) void {
        a.free(t.first);
        a.free(t.count);
        a.free(t.weights);
    }

    fn at(t: *const FloatTaps, i: usize) struct { usize, []const f32 } {
        return .{ t.first[i], t.weights[i * t.size ..][0..t.count[i]] };
    }
};

test "a flat picture stays flat at every size, both kinds" {
    const a = std.testing.allocator;
    const px = try a.alloc(u8, 7 * 5 * 3);
    defer a.free(px);
    @memset(px, 200);
    for ([_]Kind{ .pillow, .torch }) |kind| for ([_][2]usize{ .{ 13, 3 }, .{ 2, 9 }, .{ 7, 5 }, .{ 1, 1 } }) |s| {
        const out = try resize(a, kind, View.of(px, 7, 5), s[0], s[1]);
        defer a.free(out);
        for (out) |v| try std.testing.expectEqual(@as(u8, 200), v);
    };
}

test "a kept size copies, and strided rows read only their pixels" {
    const a = std.testing.allocator;
    var px: [2 * 8 * 3]u8 = undefined;
    for (&px, 0..) |*v, i| v.* = @intCast(i);
    const view: View = .{ .pixels = &px, .width = 2, .height = 2, .stride = 8 * 3 };
    const same = try resize(a, .pillow, view, 2, 2);
    defer a.free(same);
    try std.testing.expectEqualSlices(u8, px[0..6], same[0..6]);
    try std.testing.expectEqualSlices(u8, px[24..30], same[6..12]);
}

test "torch's weights keep the largest under 2^15 at the most fraction bits" {
    const a = std.testing.allocator;
    for ([_][2]usize{ .{ 10, 3 }, .{ 3, 10 }, .{ 1280, 512 }, .{ 900, 32 } }) |s| {
        var t = try Taps.init(a, .torch, .bicubic, s[0], s[1]);
        defer t.deinit(a);
        var most: i32 = 0;
        for (t.weights) |w| most = @max(most, @as(i32, @intCast(@abs(w))));
        try std.testing.expect(most < 1 << 15 and t.bits <= 22);
        if (t.bits < 22) try std.testing.expect(most >= 1 << 14);
    }
}

test "bilinear matches Pillow 12.3's Image.resize(BILINEAR), shrinking and enlarging" {
    const a = std.testing.allocator;
    var px: [7 * 5 * 3]u8 = undefined;
    for (&px, 0..) |*p, i| p.* = @intCast((i * 37 + 11) % 256);
    const small = try resizeWith(a, .pillow, .bilinear, .of(&px, 7, 5), 3, 2);
    defer a.free(small);
    try std.testing.expectEqualSlices(u8, &.{ 113, 97, 134, 154, 131, 111, 134, 169, 128, 93, 115, 152, 131, 108, 129, 152, 149, 83 }, small);
    const big = try resizeWith(a, .pillow, .bilinear, .of(px[0 .. 4 * 2 * 3], 4, 2), 6, 3);
    defer a.free(big);
    try std.testing.expectEqualSlices(u8, &.{
        11,  48,  85, 67,  104, 141, 141, 135, 172, 214, 38,  75,  161, 70,  107, 88, 125, 162,
        105, 142, 51, 97,  134, 107, 107, 123, 160, 180, 111, 148, 127, 100, 137, 54, 91,  128,
        199, 236, 17, 127, 164, 73,  73,  110, 147, 146, 183, 220, 93,  130, 167, 20, 57,  94,
    }, big);
}

test "lanczos: sinc(x) sinc(x / 3) within 3, normalized taps, flat stays flat, ringing clamped" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(f64, 1), Filter.lanczos.at(0));
    for ([_]f64{ 1, 2, -1, -2 }) |x| try std.testing.expectApproxEqAbs(@as(f64, 0), Filter.lanczos.at(x), 1e-16);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0) / (std.math.pi * std.math.pi), Filter.lanczos.at(0.5), 1e-15);
    try std.testing.expectEqual(@as(f64, 0), Filter.lanczos.at(3));
    try std.testing.expect(Filter.lanczos.at(1.5) < 0);
    for ([_][2]usize{ .{ 2720, 1280 }, .{ 1536, 720 }, .{ 7, 13 } }) |s| {
        var w = try Weights.init(a, .lanczos, s[0], s[1]);
        defer w.deinit(a);
        for (0..s[1]) |i| {
            var total: f64 = 0;
            for (w.at(i)[1]) |v| total += v;
            try std.testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
        }
    }
    const px = try a.alloc(u8, 9 * 4 * 3);
    defer a.free(px);
    @memset(px, 77);
    for ([_][2]usize{ .{ 4, 2 }, .{ 20, 9 }, .{ 9, 4 } }) |s| {
        const out = try resizeWith(a, .pillow, .lanczos, View.of(px, 9, 4), s[0], s[1]);
        defer a.free(out);
        for (out) |v| try std.testing.expectEqual(@as(u8, 77), v);
    }
    // a hard edge enlarged rings past 0 and 255, and both passes clamp
    var edge: [4 * 1 * 3]u8 = .{ 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255 };
    const up = try resizeWith(a, .pillow, .lanczos, View.of(&edge, 4, 1), 16, 1);
    defer a.free(up);
    for (0..16) |i| try std.testing.expectEqual(@as(usize, 255), @as(usize, up[3 * i]) + up[3 * (15 - i)]);
    try std.testing.expectEqual(@as(u8, 0), std.mem.min(u8, up[3 * 2 .. 3 * 6]));
    try std.testing.expectEqual(@as(u8, 255), std.mem.max(u8, up[3 * 10 .. 3 * 14]));
    try std.testing.expect(up[3 * 1] > 0 and up[3 * 14] < 255);
}

test "lanczos matches Pillow 13's Image.resize(LANCZOS): shrinking, enlarging, both at once, and a canvas's ratio" {
    const a = std.testing.allocator;
    var px: [7 * 5 * 3]u8 = undefined;
    for (&px, 0..) |*p, i| p.* = @intCast((i * 37 + 11) % 256);
    const small = try resizeWith(a, .pillow, .lanczos, .of(&px, 7, 5), 3, 2);
    defer a.free(small);
    try std.testing.expectEqualSlices(u8, &.{ 109, 85, 138, 172, 134, 98, 125, 180, 133, 84, 120, 157, 134, 96, 131, 160, 155, 75 }, small);
    const big = try resizeWith(a, .pillow, .lanczos, .of(px[0 .. 4 * 2 * 3], 4, 2), 6, 3);
    defer a.free(big);
    try std.testing.expectEqualSlices(u8, &.{
        0,   7,   79, 38,  110, 164, 167, 153, 187, 249, 5,   40,  170, 48,  86,  79, 151, 188,
        110, 144, 41, 83,  136, 103, 107, 122, 173, 200, 112, 154, 131, 98,  132, 37, 90,  127,
        242, 255, 2,  128, 161, 41,  47,  90,  158, 150, 218, 255, 92,  147, 177, 0,  28,  65,
    }, big);
    const both = try resizeWith(a, .pillow, .lanczos, .of(&px, 7, 5), 4, 9);
    defer a.free(both);
    try std.testing.expectEqualSlices(u8, &.{
        67,  94,  129, 182, 75,  120, 128, 173, 67,  119, 154, 176, 70,  97,  132, 183, 78,  123,
        131, 174, 68,  122, 157, 194, 76,  103, 138, 188, 84,  129, 137, 179, 74,  128, 163, 198,
        83,  109, 144, 212, 89,  132, 142, 203, 89,  134, 170, 133, 86,  113, 148, 201, 94,  134,
        147, 192, 103, 138, 173, 59,  85,  116, 152, 125, 103, 138, 156, 116, 109, 141, 172, 48,
        86,  121, 158, 59,  113, 144, 166, 50,  113, 146, 173, 72,  91,  127, 164, 63,  119, 150,
        172, 54,  119, 152, 178, 77,  95,  130, 167, 81,  120, 153, 173, 72,  122, 155, 182, 78,
    }, both);
    // 1280 x 720 drawn on 2720 x 1536 scales by 0.4706 and 0.4688: here 170 x 96 to 80 x 45, its bytes' FNV-1a
    const w = 170;
    const h = 96;
    const pic = try a.alloc(u8, w * h * 3);
    defer a.free(pic);
    for (0..h) |y| for (0..w) |x| for (0..3) |c| {
        pic[(y * w + x) * 3 + c] = @intCast((x * 13 + y * 7 + c * 91 + (x * y) % 29) % 256);
    };
    const out = try resizeWith(a, .pillow, .lanczos, .of(pic, w, h), 80, 45);
    defer a.free(out);
    var f: u64 = 0xcbf29ce484222325;
    for (out) |b| f = (f ^ b) *% 0x100000001b3;
    try std.testing.expectEqual(@as(u64, 0x06d024b99dfb8c23), f);
}
