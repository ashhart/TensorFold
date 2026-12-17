//! Opt-in per-128-group E4M3 FP8 quantization for Drama 3 CUDA dense and audio-tower projections.
const std = @import("std");
const core = @import("core");
const sys = @import("sys");
const fp8 = core.quant.fp8;

pub const DenseFp8Mode = enum {
    off,
    tower,
    all,
};

pub fn denseFp8FromEnv() !DenseFp8Mode {
    return switch (try sys.environment.read(u32, "TF_DRAMA_DENSE_FP8", 0)) {
        0 => .off,
        1 => .tower,
        2 => .all,
        else => unreachable,
    };
}

/// Round finite f32 to IEEE E4M3fn bit pattern (clamped to +/-448.0, ties to even).
pub fn encodeE4m3(val: f32) u8 {
    const sign: u8 = if (std.math.signbit(val)) 0x80 else 0;
    const a: f32 = @min(@abs(val), 448.0);
    if (a == 0.0) return sign;
    if (a < 0.015625) {
        const scaled: f64 = @as(f64, a) * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        const fl_i: u8 = @intFromFloat(fl);
        const q: u8 = if (frac > 0.5 or (frac == 0.5 and (fl_i & 1) == 1)) fl_i + 1 else fl_i;
        return sign | q;
    }
    const bits: u32 = @bitCast(a);
    var e: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 120;
    var m: u32 = (bits >> 20) & 7;
    const rem: u32 = bits & 0xFFFFF;
    if (rem > 0x80000 or (rem == 0x80000 and (m & 1) == 1)) {
        m += 1;
        if (m == 8) {
            m = 0;
            e += 1;
        }
    }
    if (e > 15 or (e == 15 and m > 6)) return sign | 0x7E;
    return sign | (@as(u8, @intCast(e)) << 3) | @as(u8, @intCast(m));
}

const QuantJob = struct {
    src: []const u8,
    n: usize,
    k: usize,
    first: usize,
    stride: usize,
    q_out: []u8,
    s_out: []f32,

    fn run(j: *QuantJob) void {
        const ng = j.k / 128;
        var r = j.first;
        while (r < j.n) : (r += j.stride) {
            const row_bf = j.src[r * j.k * 2 ..][0 .. j.k * 2];
            const row_q = j.q_out[r * j.k ..][0..j.k];
            const row_s = j.s_out[r * ng ..][0..ng];
            for (0..ng) |g| {
                var vals: [128]f32 = undefined;
                var amax: f32 = 0.0;
                const base = g * 128;
                for (0..128) |i| {
                    const u = std.mem.readInt(u16, row_bf[(base + i) * 2 ..][0..2], .little);
                    const v: f32 = @bitCast(@as(u32, u) << 16);
                    vals[i] = v;
                    if (std.math.isFinite(v)) amax = @max(amax, @abs(v));
                }
                const sc: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
                const inv_sc: f32 = 1.0 / sc;
                row_s[g] = sc;
                for (0..128) |i| row_q[base + i] = encodeE4m3(vals[i] * inv_sc);
            }
        }
    }
};

pub fn quantizeBf16RowsFp8(src: []const u8, n: usize, k: usize, q_out: []u8, s_out: []f32, threads: usize) !void {
    const nw = @max(1, @min(threads, 16, n));
    if (nw == 1) {
        var j: QuantJob = .{ .src = src, .n = n, .k = k, .first = 0, .stride = 1, .q_out = q_out, .s_out = s_out };
        j.run();
        return;
    }
    var jobs: [16]QuantJob = undefined;
    var handles: [16]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (handles[0..spawned]) |t| t.join();
    for (0..nw) |i| {
        jobs[i] = .{ .src = src, .n = n, .k = k, .first = i, .stride = nw, .q_out = q_out, .s_out = s_out };
        handles[i] = try std.Thread.spawn(.{}, QuantJob.run, .{&jobs[i]});
        spawned += 1;
    }
    for (handles[0..spawned]) |t| t.join();
    spawned = 0;
}

test "drama dense fp8: encodeE4m3 matches core.quant.fp8 across all 65536 bf16 bit patterns" {
    for (0..65536) |u| {
        const b: u16 = @intCast(u);
        const f: f32 = @bitCast(@as(u32, b) << 16);
        if (!std.math.isFinite(f)) continue;
        const code = encodeE4m3(f);
        try std.testing.expect((code & 0x7f) != 0x7f);
        const expected = fp8.toE4m3(@floatCast(f));
        const got = fp8.e4m3(code);
        try std.testing.expectEqual(expected, got);
    }
}

test "drama dense fp8: TF_DRAMA_DENSE_FP8 defaults off, accepts modes case-insensitively and refuses bad values" {
    const prev = sys.c.getenv("TF_DRAMA_DENSE_FP8");
    const saved = if (prev) |p| blk: {
        const s = std.mem.span(p);
        const buf = try std.testing.allocator.allocSentinel(u8, s.len, 0);
        @memcpy(buf, s);
        break :blk buf;
    } else null;
    defer {
        if (saved) |s| {
            _ = sys.env.setenv("TF_DRAMA_DENSE_FP8", s.ptr, 1);
            std.testing.allocator.free(s);
        } else {
            _ = sys.env.unsetenv("TF_DRAMA_DENSE_FP8");
        }
    }
    _ = sys.env.unsetenv("TF_DRAMA_DENSE_FP8");
    try std.testing.expectEqual(DenseFp8Mode.off, try denseFp8FromEnv());
    for ([_][:0]const u8{ "", "0", "off", "OFF", "false" }) |v| {
        _ = sys.env.setenv("TF_DRAMA_DENSE_FP8", v.ptr, 1);
        try std.testing.expectEqual(DenseFp8Mode.off, try denseFp8FromEnv());
    }
    for ([_][:0]const u8{ "tower", "TOWER" }) |v| {
        _ = sys.env.setenv("TF_DRAMA_DENSE_FP8", v.ptr, 1);
        try std.testing.expectEqual(DenseFp8Mode.tower, try denseFp8FromEnv());
    }
    for ([_][:0]const u8{ "all", "ALL", "1" }) |v| {
        _ = sys.env.setenv("TF_DRAMA_DENSE_FP8", v.ptr, 1);
        try std.testing.expectEqual(DenseFp8Mode.all, try denseFp8FromEnv());
    }
    _ = sys.env.setenv("TF_DRAMA_DENSE_FP8", "bogus", 1);
    try std.testing.expectError(error.InvalidEnvironment, denseFp8FromEnv());
}

/// Reusable quantization staging buffers with transactional OOM-safe growth.
pub const Scratch = struct {
    bf: []u8 = &.{},
    q: []u8 = &.{},
    s: []f32 = &.{},

    pub fn deinit(sc: *Scratch, gpa: std.mem.Allocator) void {
        if (sc.bf.len > 0) {
            gpa.free(sc.bf);
            sc.bf = &.{};
        }
        if (sc.q.len > 0) {
            gpa.free(sc.q);
            sc.q = &.{};
        }
        if (sc.s.len > 0) {
            gpa.free(sc.s);
            sc.s = &.{};
        }
    }

    pub fn ensureQuant(sc: *Scratch, gpa: std.mem.Allocator, elems: usize) !void {
        const next_q: ?[]u8 = if (sc.q.len < elems) try gpa.alloc(u8, elems) else null;
        errdefer if (next_q) |q| gpa.free(q);
        const n_scales = elems / 128;
        const next_s: ?[]f32 = if (sc.s.len < n_scales) try gpa.alloc(f32, n_scales) else null;
        if (next_q) |q| {
            if (sc.q.len > 0) gpa.free(sc.q);
            sc.q = q;
        }
        if (next_s) |s| {
            if (sc.s.len > 0) gpa.free(sc.s);
            sc.s = s;
        }
    }

    pub fn ensureBf(sc: *Scratch, gpa: std.mem.Allocator, bytes: usize) !void {
        if (sc.bf.len < bytes) {
            const next_bf = try gpa.alloc(u8, bytes);
            if (sc.bf.len > 0) gpa.free(sc.bf);
            sc.bf = next_bf;
        }
    }
};

test "drama3 dense_fp8 scratch: sequential growth OOM never double-frees or leaks" {
    const t = std.testing;
    var fail_at: usize = 0;
    while (fail_at < 10) : (fail_at += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at });
        const gpa = failing.allocator();
        var sc: Scratch = .{};
        defer sc.deinit(gpa);

        const shapes = [_]usize{ 256 * 128, 1024 * 128, 3072 * 128 };
        for (shapes) |elems| {
            sc.ensureBf(gpa, elems * 2) catch |e| {
                try t.expectEqual(error.OutOfMemory, e);
                break;
            };
            sc.ensureQuant(gpa, elems) catch |e| {
                try t.expectEqual(error.OutOfMemory, e);
                break;
            };
        }
        sc.deinit(gpa);
        sc.deinit(gpa);
    }
}
