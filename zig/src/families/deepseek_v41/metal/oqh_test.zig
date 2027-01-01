//! TensorFold oQh v2 projection tests against the FP64 format specification.
const std = @import("std");
const mtl = @import("metal");
const oqh = @import("oqh.zig");
const ref = @import("oqh_reference_test.zig");

const Ref = struct {
    buf: mtl.Buffer,
    off: usize,

    pub fn ptr(b: Ref, comptime T: type) [*]T {
        return @ptrCast(@alignCast(b.buf.contents() + b.off));
    }
};

const Matrix = struct { words: Ref, rscale: Ref, isign: Ref, osign: Ref, k: u32, n: u32, w: u32, rot: u32, shared_isign: bool };
fn bits(b: Ref, len: usize) void {
    for (b.ptr(u32)[0..len], 0..) |*v, i| v.* = @as(u32, @intCast(i)) *% 2654435761 +% 1234567;
}
fn matrix(buf: mtl.Buffer, start: usize, n: u32, k: u32, w: u32, experts: u32, shared: bool) Matrix {
    const meta = start + @as(usize, experts) * n * k * w / 64;
    const m: Matrix = .{ .words = .{ .buf = buf, .off = start }, .rscale = .{ .buf = buf, .off = meta }, .isign = .{ .buf = buf, .off = meta + 10000 }, .osign = .{ .buf = buf, .off = meta + 20000 }, .k = k, .n = n, .rot = @min(k & (0 -% k), 4096), .w = w, .shared_isign = shared };
    bits(m.words, experts * n * k * w / 256);
    bits(m.isign, experts * k / 32);
    bits(m.osign, experts * n / 32);
    for (m.rscale.ptr(f32)[0 .. experts * n], 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7 + 1)) / 4096;
    return m;
}
fn denseRef(m: Matrix, in: Ref, out: Ref) !void {
    var control_red = false;
    for (0..2) |row| {
        var x: [8192]f64 = undefined;
        var want: [128]f64 = undefined;
        for (x[0..m.k], in.ptr(u16)[row * m.k ..][0..m.k]) |*v, bits_| v.* = ref.bf(bits_);
        ref.project(m, x[0..m.k], 0, &want, false);
        for (want, out.ptr(u16)[row * m.n ..][0..128]) |v, got| try std.testing.expect(ref.close(ref.bf(got), v, true));
        ref.project(m, x[0..m.k], 0, &want, true);
        for (want, out.ptr(u16)[row * m.n ..][0..128]) |v, got| control_red = control_red or !ref.close(ref.bf(got), v, true);
    }
    try std.testing.expect(control_red);
}

fn routedRef(mats: [2]Matrix, in: Ref, ids: Ref, scores: Ref, act: Ref, tmp: Ref, out: Ref) !void {
    var unclipped = false;
    var unweighted = false;
    var missing_slot = false;
    for (0..4) |pair| {
        const expert = ids.ptr(u32)[pair];
        var x: [512]f64 = undefined;
        var y: [512]f64 = undefined;
        for (&x, in.ptr(u16)[512 * (pair / 2) ..][0..512]) |*v, bits_| v.* = ref.bf(bits_);
        ref.project(mats[0], &x, expert, &y, false);
        for (0..256) |i| {
            const got = act.ptr(f32)[pair * 256 + i];
            try std.testing.expect(ref.close(got, ref.activation(y[i], y[256 + i], 1), false));
            unclipped = unclipped or !ref.close(got, ref.activation(y[i], y[256 + i], 1e9), false);
            x[i] = got;
        }
        ref.project(mats[1], x[0..256], expert, &y, false);
        for (y, tmp.ptr(u16)[512 * pair ..][0..512]) |v, bits_| {
            const got = ref.bf(bits_);
            try std.testing.expect(ref.close(got, v * scores.ptr(f32)[pair], true));
            unweighted = unweighted or !ref.close(got, v, true);
        }
    }
    for (0..2) |row| for (0..512) |i| {
        const a = ref.bf(tmp.ptr(u16)[1024 * row + i]);
        const b = ref.bf(tmp.ptr(u16)[1024 * row + 512 + i]);
        const got = out.ptr(f32)[512 * row + i];
        try std.testing.expectEqual(@as(f32, @floatCast(a + b)), got);
        missing_slot = missing_slot or got != a;
    };
    try std.testing.expect(unclipped and unweighted and missing_slot);
}

test "oQh dense pairs match singleton projections bitwise including odd tails" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    try std.testing.expect(@hasField(oqh.Pipelines, "paired"));
    const buf = try d.buffer(1200000, 0);
    defer buf.deinit();
    const input: Ref = .{ .buf = buf, .off = 900000 };
    const paired: Ref = .{ .buf = buf, .off = 810000 };
    const single: Ref = .{ .buf = buf, .off = 840000 };
    for (input.ptr(u16)[0..40960], 0..) |*v, i| {
        const x: f32 = (@as(f32, @floatFromInt(i % 29)) - 13) / 32;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    for ([_]u32{ 16, 20, 24, 48 }) |width| {
        for ([_]u32{ 768, 8192 }) |k| {
            const mat = matrix(buf, 64, 128, k, width, 1, true);
            for ([_]bool{ false, true }) |fp32| {
                const bytes: usize = if (fp32) 4 else 2;
                for (2..6) |count| {
                    const len = count * mat.n * bytes;
                    @memset(paired.ptr(u8)[0 .. len + 128], 0xaa);
                    const cmd = q.commandBuffer();
                    const enc = cmd.compute(.concurrent);
                    try oqh.dense(p, enc, mat, input, paired, @intCast(count), fp32);
                    for (0..count) |i| {
                        const x: Ref = .{ .buf = buf, .off = input.off + i * k * 2 };
                        const y: Ref = .{ .buf = buf, .off = single.off + i * mat.n * bytes };
                        try oqh.dense(p, enc, mat, x, y, 1, fp32);
                    }
                    enc.end();
                    cmd.commit();
                    try cmd.waitWithin(15000);
                    try std.testing.expect(cmd.status() == .completed);
                    try std.testing.expectEqualSlices(u8, single.ptr(u8)[0..len], paired.ptr(u8)[0..len]);
                    for (paired.ptr(u8)[len .. len + 128]) |b| try std.testing.expectEqual(@as(u8, 0xaa), b);
                }
            }
        }
    }
}
test "oQh shared input rotation matches two independent output groups" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    if (!p.share_rotation) return error.SkipZigTest;
    var reference = p;
    reference.share_rotation = false;
    const buf = try d.buffer(1200000, 0);
    defer buf.deinit();
    const input: Ref = .{ .buf = buf, .off = 900000 };
    const paired: Ref = .{ .buf = buf, .off = 810000 };
    const single: Ref = .{ .buf = buf, .off = 840000 };
    for (input.ptr(u16)[0..24576], 0..) |*v, i| {
        const x: f32 = (@as(f32, @floatFromInt(i % 29)) - 13) / 32;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    for ([_]u32{ 16, 20, 24, 48 }) |width| {
        for ([_]u32{ 768, 4096 }) |k| {
            const mat = matrix(buf, 64, 256, k, width, 1, true);
            for ([_]bool{ false, true }) |fp32| {
                const bytes: usize = if (fp32) 4 else 2;
                const len = 3 * mat.n * bytes;
                @memset(paired.ptr(u8)[0 .. len + 128], 0xaa);
                const cmd = q.commandBuffer();
                const enc = cmd.compute(.concurrent);
                try oqh.dense(p, enc, mat, input, paired, 3, fp32);
                const wide: Ref = .{ .buf = buf, .off = 870000 };
                try oqh.dense(p, enc, mat, input, wide, 1, fp32);
                for (0..3) |i| {
                    const x: Ref = .{ .buf = buf, .off = input.off + i * k * 2 };
                    const y: Ref = .{ .buf = buf, .off = single.off + i * mat.n * bytes };
                    try oqh.dense(reference, enc, mat, x, y, 1, fp32);
                }
                enc.end();
                cmd.commit();
                try cmd.waitWithin(15000);
                try std.testing.expect(cmd.status() == .completed);
                try std.testing.expectEqualSlices(u8, single.ptr(u8)[0..len], paired.ptr(u8)[0..len]);
                try std.testing.expectEqualSlices(u8, single.ptr(u8)[0 .. mat.n * bytes], wide.ptr(u8)[0 .. mat.n * bytes]);
                for (paired.ptr(u8)[len .. len + 128]) |b| try std.testing.expectEqual(@as(u8, 0xaa), b);
            }
        }
    }
}

test "oQh routed decode uses a smaller group without changing dense or prefill" {
    try std.testing.expectEqual(@as(u32, 128), oqh.groupThreads(4608, 6, 6, true));
    try std.testing.expectEqual(@as(u32, 128), oqh.groupThreads(5120, 6, 6, true));
    try std.testing.expectEqual(@as(u32, 256), oqh.groupThreads(4608, 12, 6, true));
    try std.testing.expectEqual(@as(u32, 256), oqh.groupThreads(5120, 1, 0, true));
    try std.testing.expectEqual(@as(u32, 128), oqh.groupThreads(384, 2, 0, true));
    try std.testing.expectEqual(@as(u32, 128), oqh.groupThreads(5120, 1, 0, false));
}
test "oQh dense exact output" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const queue = try d.queue();
    defer queue.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(120000000, 0);
    defer buf.deinit();
    const input: Ref = .{ .buf = buf, .off = 42000000 };
    const a: Ref = .{ .buf = buf, .off = 46000000 };
    const b: Ref = .{ .buf = buf, .off = 82000000 };
    var rng: u32 = 753901;
    for (input.ptr(u16)[0 .. 256 * 5120]) |*v| {
        rng = rng *% 1664525 +% 1013904223;
        v.* = @truncate(((rng >> 16) & 0x83ff) + 0x3c00);
    }
    for ([_][3]u32{ .{ 4608, 5120, 16 }, .{ 4608, 5120, 20 }, .{ 4608, 5120, 24 }, .{ 4608, 5120, 48 }, .{ 32768, 1280, 48 }, .{ 5120, 2304, 48 } }) |shape| {
        const n = shape[0];
        const k = shape[1];
        const wide = n != 4608;
        const width = shape[2];
        var mat = matrix(buf, 256, n, k, width, 1, true);
        mat.isign.off += 180000;
        mat.osign.off += 180000;
        bits(mat.isign, k / 32);
        bits(mat.osign, n / 32);
        const cases: []const u32 = if (wide) &.{ 127, 128, 129, 255 } else &.{ 4, 5, 6, 7, 8, 12, 16, 24, 32, 64, 127 };
        for (cases) |rows| {
            const fp = wide and rows % 2 == 1;
            const count = rows * n * @as(u32, if (fp) 2 else 1);
            for (0..2) |iter| {
                const fast = iter % 2 == 1;
                p.quad_min = if (fast or wide) 4 else std.math.maxInt(u32);
                p.dense16_min = if (wide and fast) 64 else std.math.maxInt(u32);
                if (iter < 2) @memset((if (fast) b else a).ptr(u16)[0..count], if (fast) 0x7fc1 else 0x7fc2);
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                try oqh.dense(p, e, mat, input, if (fast) b else a, rows, fp);
                e.end();
                cb.commit();
                try cb.waitWithin(15000);
                try std.testing.expect(cb.status() == .completed);
                if (fast and iter == 1) {
                    if (wide and !fp) try denseRef(mat, input, b);
                    var diff: usize = 0;
                    for (a.ptr(u16)[0..count], b.ptr(u16)[0..count]) |av, bv| diff += @intFromBool(av != bv);
                    try std.testing.expectEqual(0, diff);
                }
            }
        }
    }
}
test "oQh shared rotations and tiled routed projections" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const queue = try d.queue();
    defer queue.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(150000000, 0);
    defer buf.deinit();
    const input: Ref = .{ .buf = buf, .off = 100000000 };
    const ids: Ref = .{ .buf = buf, .off = 102000000 };
    const scores: Ref = .{ .buf = buf, .off = 103000000 };
    const act: Ref = .{ .buf = buf, .off = 104000000 };
    const tmp: Ref = .{ .buf = buf, .off = 114000000 };
    const a: Ref = .{ .buf = buf, .off = 131000000 };
    const b: Ref = .{ .buf = buf, .off = 136000000 };
    for (input.ptr(u16)[0 .. 128 * 5120], 0..) |*v, i| v.* = @truncate((((@as(u32, @intCast(i)) *% 2654435769) >> 16) & 0x83ff) + 0x3c00);
    for (0..768) |i| {
        ids.ptr(u32)[i] = @intCast((i * 11 + i / 7) % 6);
        scores.ptr(f32)[i] = @as(f32, @floatFromInt(1 + i % 7)) / 32;
    }
    for ([_]u32{ 16, 20, 24 }) |width| {
        var mats = [2]Matrix{ matrix(buf, 256, 4608, 5120, width, 6, true), matrix(buf, 62000000, 5120, 2304, width, 6, false) };
        for (&mats) |*mat| {
            mat.isign.off += 140000;
            mat.osign.off += 140000;
            bits(mat.isign, 6 * mat.k / 32);
            bits(mat.osign, 960);
        }
        for ([_]u32{ 1, 7, 63, 64, 127 }) |rows| {
            for (0..3) |iter| {
                const group = iter % 4 != 0;
                p.tile_width = if (iter % 4 >= 2) 16 else 4;
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                p.rotate_on = group;
                p.tile_min = if (group) 1 else std.math.maxInt(u32);
                try oqh.routed(p, e, mats, input, ids, scores, act, tmp, if (group) b else a, rows, 6, 5120, 2304, 1, 6);
                e.end();
                cb.commit();
                try cb.waitWithin(15000);
                try std.testing.expect(cb.status() == .completed);
                if (group) try std.testing.expectEqualSlices(u32, a.ptr(u32)[0 .. rows * 5120], b.ptr(u32)[0 .. rows * 5120]);
            }
        }
    }
}
test "oQh tile plan covers all routes once" {
    try @import("oqh_tiles_test.zig").check();
}
test "oQh v2 dense widths, short stripe, 4096 rotation and weighted routed experts" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(1200000, 0);
    defer buf.deinit();
    const in: Ref = .{ .buf = buf, .off = 900000 };
    const out: Ref = .{ .buf = buf, .off = 810000 };
    for (in.ptr(u16)[0..16384], 0..) |*v, i| {
        const x: f32 = (@as(f32, @floatFromInt(i % 17)) - 8) / 16;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    for ([_]u32{ 16, 20, 24, 48 }) |width| {
        const mat = matrix(buf, 64, 128, 768, width, 1, true);
        const cmd = q.commandBuffer();
        const e = cmd.compute(.concurrent);
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 1, 0, 31, 128));
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 0, 1, 32, 128));
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 1, 1, 0, 128));
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 1, 1, 32, 0));
        try oqh.dense(p, e, mat, in, out, 2, false);
        e.end();
        cmd.commit();
        try cmd.waitWithin(15000);
        try std.testing.expect(cmd.status() == .completed);
        try denseRef(mat, in, out);
    }
    {
        const mat = matrix(buf, 64, 128, 8192, 48, 1, true);
        const large = q.commandBuffer();
        const enc = large.compute(.concurrent);
        try oqh.dense(p, enc, mat, in, out, 2, false);
        enc.end();
        large.commit();
        try large.waitWithin(15000);
        try std.testing.expect(large.status() == .completed);
        try denseRef(mat, in, out);
    }
    const mats = [2]Matrix{ matrix(buf, 64, 512, 512, 20, 3, true), matrix(buf, 400000, 512, 256, 20, 3, false) };
    const ids: Ref = .{ .buf = buf, .off = 820000 };
    const scores: Ref = .{ .buf = buf, .off = 830000 };
    ids.ptr(u32)[0..4].* = .{ 2, 0, 1, 2 };
    scores.ptr(f32)[0..4].* = .{ 0.75, 0.25, 0.125, 0.875 };
    const cmd = q.commandBuffer();
    const e = cmd.compute(.concurrent);
    try oqh.routed(p, e, mats, in, ids, scores, .{ .buf = buf, .off = 840000 }, .{ .buf = buf, .off = 850000 }, out, 2, 2, 512, 256, 1, 3);
    e.end();
    cmd.commit();
    try cmd.waitWithin(15000);
    try std.testing.expect(cmd.status() == .completed);
    try routedRef(mats, in, ids, scores, .{ .buf = buf, .off = 840000 }, .{ .buf = buf, .off = 850000 }, out);
    const single: Ref = .{ .buf = buf, .off = 870000 };
    const replay = q.commandBuffer();
    const re = replay.compute(.concurrent);
    try oqh.routed(p, re, mats, in, ids, scores, .{ .buf = buf, .off = 840000 }, .{ .buf = buf, .off = 850000 }, single, 1, 2, 512, 256, 1, 3);
    re.end();
    replay.commit();
    try replay.waitWithin(15000);
    try std.testing.expect(replay.status() == .completed);
    try std.testing.expectEqualSlices(f32, out.ptr(f32)[0..512], single.ptr(f32)[0..512]);
}
test "grouped wo_a transposes rows and MXFP8 uses a scale per row per 32 inputs" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(4096, 0);
    defer buf.deinit();
    const x: Ref = .{ .buf = buf, .off = 0 };
    const w: Ref = .{ .buf = buf, .off = 1024 };
    const y: Ref = .{ .buf = buf, .off = 2048 };
    const codes: Ref = .{ .buf = buf, .off = 2304 };
    const scales: Ref = .{ .buf = buf, .off = 2560 };
    const z: Ref = .{ .buf = buf, .off = 3072 };
    for (0..4) |i| @memset(x.ptr(u16)[64 * i ..][0..64], @intCast(0x3f80 + 128 * i));
    @memset(w.ptr(u16)[0..128], 0x3f80);
    @memset(codes.ptr(u8)[0..64], 0x38);
    @memset(codes.ptr(u8)[64..128], 0xb8);
    scales.ptr(u8)[0..4].* = .{ 127, 128, 126, 127 };
    const cmd = q.commandBuffer();
    const e = cmd.compute(.concurrent);
    try oqh.aux(p, e, x, w, w, y, 2, 2, 64, 1);
    try oqh.aux(p, e, x, codes, scales, z, 2, 0, 64, 2);
    var bad: Matrix = .{ .words = w, .rscale = w, .isign = w, .osign = w, .k = 256, .n = 0, .rot = 256, .w = 16, .shared_isign = true };
    try std.testing.expectError(error.BadOqhShape, oqh.dense(p, e, bad, x, y, 1, false));
    bad.n = 128;
    bad.w = 17;
    try std.testing.expectError(error.BadOqhCode, oqh.dense(p, e, bad, x, y, 1, false));
    e.end();
    cmd.commit();
    try cmd.waitWithin(15000);
    try std.testing.expect(cmd.status() == .completed);
    try std.testing.expectEqualSlices(u16, &.{ 0x4280, 0x4380, 0x4300, 0x4400 }, y.ptr(u16)[0..4]);
    try std.testing.expectEqualSlices(u16, &.{ 0x42c0, 0xc240, 0x4340, 0xc2c0 }, z.ptr(u16)[0..4]);
    // Vary mantissas, signs and exponents within each scale block, including subnormals and signed zero.
    for (0..128) |i| {
        const samples = [_]u8{ 0, 1, 7, 0x80, 0x87, 0x39, 0xc3, 0x51, 0x32 };
        codes.ptr(u8)[i] = samples[i % samples.len];
        w.ptr(u16)[i] = if (i % 5 < 2) 0xbf00 else 0x3e80;
    }
    const again = q.commandBuffer();
    const enc = again.compute(.concurrent);
    try oqh.aux(p, enc, x, w, w, y, 2, 2, 64, 1);
    try oqh.aux(p, enc, x, codes, scales, z, 2, 0, 64, 2);
    enc.end();
    again.commit();
    try again.waitWithin(15000);
    try std.testing.expect(again.status() == .completed);
    var wrong_layout = false;
    var wrong_scale = false;
    for (0..2) |token| for (0..2) |row| {
        var grouped: f64 = 0;
        var token_major: f64 = 0;
        var mxfp: f64 = 0;
        var one_scale: f64 = 0;
        for (0..64) |i| {
            const j = row * 64 + i;
            const weight = ref.bf(w.ptr(u16)[j]);
            grouped += ref.bf(x.ptr(u16)[(row * 2 + token) * 64 + i]) * weight;
            token_major += ref.bf(x.ptr(u16)[(token * 2 + row) * 64 + i]) * weight;
            const code = codes.ptr(u8)[j];
            const exp = code >> 3 & 15;
            const frac: f64 = @as(f64, @floatFromInt(code & 7)) / 8;
            const mag = if (exp == 0) frac / 64 else std.math.ldexp(1 + frac, @as(i32, exp) - 7);
            const dot = ref.bf(x.ptr(u16)[token * 64 + i]) * (if (code >= 128) -mag else mag);
            mxfp += std.math.ldexp(dot, @as(i32, scales.ptr(u8)[j / 32]) - 127);
            one_scale += std.math.ldexp(dot, @as(i32, scales.ptr(u8)[row * 2]) - 127);
        }
        const a = ref.bf(y.ptr(u16)[token * 2 + row]);
        const b = ref.bf(z.ptr(u16)[token * 2 + row]);
        try std.testing.expect(ref.close(a, grouped, true) and ref.close(b, mxfp, true));
        wrong_layout = wrong_layout or !ref.close(a, token_major, true);
        wrong_scale = wrong_scale or !ref.close(b, one_scale, true);
    };
    try std.testing.expect(wrong_layout and wrong_scale);
    // Put the special byte in a nonzero SIMD lane of the last block. Row one stays finite.
    const quant = @import("core").contract.quant;
    for ([_][2]u8{ .{ 0x7f, 0x7f }, .{ 0xff, 0x7f }, .{ 0x01, 0xff }, .{ 0x7e, 0x7f } }) |pair| {
        @memset(codes.ptr(u8)[0..128], 0);
        @memset(scales.ptr(u8)[0..4], 127);
        codes.ptr(u8)[63] = pair[0];
        scales.ptr(u8)[1] = pair[1];
        @memset(x.ptr(u16)[0..64], 0x3f80);
        const cb = q.commandBuffer();
        const pass = cb.compute(.concurrent);
        try oqh.aux(p, pass, x, codes, scales, z, 1, 0, 64, 2);
        pass.end();
        cb.commit();
        try cb.waitWithin(15000);
        try std.testing.expect(cb.status() == .completed);
        const want = quant.mxfp8(pair[0], pair[1]).round(quant.bf16);
        try std.testing.expect(quant.bf16.same(want, z.ptr(u16)[0]));
        try std.testing.expectEqual(@as(u16, 0), z.ptr(u16)[1]);
    }
}
