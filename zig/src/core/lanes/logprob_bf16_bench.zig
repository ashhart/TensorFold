//! Matched benchmark driver for `lanes.logprob.bf16Row` across realistic, sparse and adversarial BF16 vocab rows.
const std = @import("std");
const logprob = @import("logprob.zig");

const Kind = enum { realistic, grammar_masked, wide_range, uniform_bits, adversarial_tiny };

const BenchSpec = struct {
    name: []const u8,
    width: usize,
    iters: usize,
    kind: Kind,
    seed: u32,
};

const specs = [_]BenchSpec{
    .{ .name = "realistic_128k", .width = 128896, .iters = 60, .kind = .realistic, .seed = 0x11223344 },
    .{ .name = "realistic_150k", .width = 150144, .iters = 60, .kind = .realistic, .seed = 0x22334455 },
    .{ .name = "realistic_200k", .width = 200064, .iters = 50, .kind = .realistic, .seed = 0x33445566 },
    .{ .name = "grammar_masked_150k", .width = 150144, .iters = 80, .kind = .grammar_masked, .seed = 0x44556677 },
    .{ .name = "wide_range_150k", .width = 150144, .iters = 60, .kind = .wide_range, .seed = 0x55667788 },
    .{ .name = "uniform_bits_150k", .width = 150144, .iters = 60, .kind = .uniform_bits, .seed = 0x66778899 },
    .{ .name = "adversarial_tiny_150k", .width = 150144, .iters = 60, .kind = .adversarial_tiny, .seed = 0x778899aa },
    .{ .name = "small_64", .width = 64, .iters = 80000, .kind = .realistic, .seed = 0x8899aabb },
};

fn nextU32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn f32ToBf16(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(v)) >> 16);
}

fn fill(buf: []u16, kind: Kind, seed_in: u32) void {
    var seed = seed_in;
    switch (kind) {
        .realistic => {
            for (buf) |*w| {
                var acc: i32 = 0;
                for (0..6) |_| acc += @as(i32, @intCast(nextU32(&seed) & 0xffff)) - 32768;
                w.* = f32ToBf16(@as(f32, @floatFromInt(acc)) * (3.5 / 65536.0) - 2.0);
            }
            buf[buf.len / 7] = f32ToBf16(18.5);
            if (buf.len > 100) buf[buf.len / 3] = f32ToBf16(17.25);
        },
        .grammar_masked => {
            @memset(buf, 0xff80);
            const legal: usize = @min(256, buf.len);
            for (0..legal) |k| {
                const idx = (k * 577 + 13) % buf.len;
                buf[idx] = f32ToBf16(@as(f32, @floatFromInt(k)) * 0.05 - 4.0);
            }
        },
        .wide_range => {
            for (buf) |*w| {
                const u = @as(f32, @floatFromInt(nextU32(&seed) & 0xffffff)) / @as(f32, 0x1000000);
                w.* = f32ToBf16(u * 130.0 - 100.0);
            }
        },
        .uniform_bits => {
            for (buf) |*w| {
                const sign: u16 = @intCast(nextU32(&seed) & 0x8000);
                const exp: u16 = @intCast(nextU32(&seed) % 255);
                const man: u16 = @intCast(nextU32(&seed) & 0x7f);
                w.* = sign | (exp << 7) | man;
            }
        },
        .adversarial_tiny => {
            for (buf) |*w| {
                const exp: u16 = @intCast(nextU32(&seed) % 127);
                const man: u16 = @intCast(nextU32(&seed) & 0x7f);
                w.* = 0x8000 | (exp << 7) | man;
            }
        },
    }
}

fn clockNs(clock: std.c.CLOCK) !u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(clock, &ts) != 0) return error.ClockFailed;
    return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
}

fn hashRow(h: *std.hash.Wyhash, r: logprob.Row, n: usize) void {
    const head = [_]u32{ r.token, @bitCast(r.logprob), r.count, r.rank };
    h.update(std.mem.asBytes(&head));
    const top = @min(n, logprob.max_top);
    for (0..top) |i| {
        const pair = [_]u32{ r.ids[i], @bitCast(r.logprobs[i]) };
        h.update(std.mem.asBytes(&pair));
    }
}

pub fn main() !void {
    const gpa = std.heap.page_allocator;
    const buf = try gpa.alloc(u16, 200064);
    defer gpa.free(buf);
    for (specs) |sp| {
        const row = buf[0..sp.width];
        fill(row, sp.kind, sp.seed);
        var h = std.hash.Wyhash.init(0);
        for ([_]u8{ 0, 1, 5, 20 }, 0..) |cnt, k| {
            const pick: u32 = @intCast((sp.width / 5 + k * 7) % sp.width);
            hashRow(&h, logprob.bf16Row(row, pick, cnt), sp.width);
        }
        const digest = h.final();
        const warm = @max(@as(usize, 4), sp.iters / 10);
        for (0..warm) |i| {
            const pick: u32 = @intCast(i % sp.width);
            std.mem.doNotOptimizeAway(logprob.bf16Row(row, pick, 20));
        }
        const cpu0 = try clockNs(std.c.CLOCK.THREAD_CPUTIME_ID);
        const wall0 = try clockNs(std.c.CLOCK.MONOTONIC);
        for (0..sp.iters) |i| {
            const pick: u32 = @intCast(i % sp.width);
            std.mem.doNotOptimizeAway(logprob.bf16Row(row, pick, 20));
        }
        const wall1 = try clockNs(std.c.CLOCK.MONOTONIC);
        const cpu1 = try clockNs(std.c.CLOCK.THREAD_CPUTIME_ID);
        std.debug.print("{s} {d} {d} {d} {d} {x:0>16}\n", .{
            sp.name,
            sp.width,
            sp.iters,
            cpu1 - cpu0,
            wall1 - wall0,
            digest,
        });
    }
}
