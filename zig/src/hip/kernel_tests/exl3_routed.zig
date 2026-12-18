//! EXL3's routed and plain kernels: each pair's expert decoded as exl3_format does, the dense bits, zeros past.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const base = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const had: f32 = 0.08838834764831845;
const experts = 3;

/// fp32 to bf16, rounded to nearest even as the kernels' store does.
fn bf16Round(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7fc0;
    const u: u32 = @bitCast(v);
    return @intCast((u + ((u >> 16) & 1) + 0x7fff) >> 16);
}

// one-signed tiles an expert, so a one-hot row's zeros enter dot2 with the weights' sign (as exl3.zig's identity test)
test "the routed linear decodes each pair's expert as exl3_format does, bit for bit; a pair past the stack is zeros" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3D4 };
    const k = 256;
    const n = 256;
    const ids = [_]i32{ 2, 0, 1, experts, -1, 1, 2, 0 };
    const pairs = ids.len;
    var dids = try t.upload(&ids);
    defer dids.free();
    const ones = try gpa.alloc(u16, experts * n);
    defer gpa.free(ones);
    @memset(ones, 0x3c00);
    var dsvh = try t.upload(ones);
    defer dsvh.free();
    var dy = try t.alloc(pairs * n * 4);
    defer dy.free();
    const wq = try gpa.alloc(f16, experts * k * n);
    defer gpa.free(wq);
    const xh = try gpa.alloc(u16, pairs * k);
    defer gpa.free(xh);
    for (exl3.widths) |halves| {
        const w = fmt.Width{ .halves = @intCast(halves) };
        const words = w.tileWords() * (k / 16) * (n / 16);
        const stack = try gpa.alloc(i16, experts * words);
        defer gpa.free(stack);
        for (0..experts) |e| {
            const one = try base.signedTrellis(&rng, w, e % 2 == 1, k, n);
            defer gpa.free(one);
            @memcpy(stack[e * words ..][0..words], one);
            fmt.unpack(w, .mul1, one, k / 16, n / 16, wq[e * k * n ..][0 .. k * n]);
        }
        // pair p: a one at row (37 p) % k, its zeros signed as its expert's weights
        for (ids, 0..) |e, p| {
            const neg = e >= 0 and e < experts and @mod(e, 2) == 1;
            @memset(xh[p * k ..][0..k], if (neg) 0x8000 else 0);
            xh[p * k + (37 * p) % k] = 0x3c00;
        }
        var dx = try t.upload(xh);
        defer dx.free();
        var dt = try t.upload(stack);
        defer dt.free();
        const r: exl3.Route = .{ .ids = at(dids), .experts = experts, .pairs = pairs };
        try exl3.linearRouted(&t.on, at(dx), at(dt), halves, at(dsvh), r, at(dy), 0, n, k, n, t.stream.handle);
        try t.stream.synchronize();
        const got = try rig.download(f32, dy);
        defer gpa.free(got);
        for (ids, 0..) |e, p| for (0..n / 128) |b| {
            var v: [128]f32 = @splat(0);
            const live = e >= 0 and e < experts;
            if (live) {
                const row = (37 * p) % k;
                for (&v, 0..) |*x, q| x.* = wq[@as(usize, @intCast(e)) * k * n + row * n + b * 128 + q];
                base.fwht(&v);
            }
            for (v, 0..) |x, q| {
                const want: u32 = if (live) @bitCast(x * had * 1.0) else 0;
                const have: u32 = @bitCast(got[p * n + b * 128 + q]);
                if (want != have) {
                    const where = .{ halves / 2, p, e, b * 128 + q, have, want };
                    std.debug.print("{d}-bit pair {d} (expert {d}) column {d}: {x} where {x}\n", where);
                    return error.TestUnexpectedResult;
                }
            }
        };
    }
}

test "routed rot_in and linear equal the dense kernels on each pair's row and expert, at any stride and with no ids" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3D5 };
    const k = 512;
    const n = 256;
    const rows = 3;
    const slots = 3;
    const pairs = rows * slots;
    const ids = [_]i32{ 0, 2, 1, 1, experts, 0, 2, 2, -1 };
    const w = fmt.Width{ .halves = 8 };
    const words = w.tileWords() * (k / 16) * (n / 16);
    const stack = try base.randomTrellis(&rng, w, k * experts, n);
    defer gpa.free(stack);
    const suh = try base.randomHalves(&rng, experts * k);
    defer gpa.free(suh);
    const svh = try base.randomHalves(&rng, experts * n);
    defer gpa.free(svh);
    const x = try gpa.alloc(u16, rows * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(rng.unit() * 2);
    var dt = try t.upload(stack);
    defer dt.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dx = try t.upload(x);
    defer dx.free();
    var dids = try t.upload(&ids);
    defer dids.free();
    var dxh = try t.alloc(pairs * k * 2);
    defer dxh.free();
    var dy = try t.alloc(pairs * 2 * n * 4);
    defer dy.free();
    var rxh = try t.alloc(k * 2);
    defer rxh.free();
    var ry = try t.alloc(n * 4);
    defer ry.free();
    const s = t.stream.handle;
    // y at a stride of 2 n from column n, as the gate and up share a pair's row
    for ([_]bool{ true, false }) |routed| {
        const r: exl3.Route = .{ .ids = if (routed) at(dids) else 0, .experts = if (routed) experts else 1, .pairs = pairs };
        try exl3.rotInRouted(&t.on, at(dx), 2, slots, at(dsuh), r, at(dxh), k, s);
        try exl3.linearRouted(&t.on, at(dxh), at(dt), w.halves, at(dsvh), r, at(dy) + n * 4, 0, 2 * n, k, n, s);
        try t.stream.synchronize();
        const xh = try rig.download(u16, dxh);
        defer gpa.free(xh);
        const y = try rig.download(f32, dy);
        defer gpa.free(y);
        for (0..pairs) |p| {
            const e: i32 = if (routed) ids[p] else 0;
            const live = e >= 0 and e < experts;
            const eu: usize = if (live) @intCast(e) else 0;
            const xrow = at(dx) + (p / slots) * k * 2;
            try exl3.rotIn(&t.on, xrow, 2, at(dsuh) + eu * k * 2, at(rxh), 1, k, s);
            const tr = exl3.stored(at(dt) + eu * words * 2, w.halves, n);
            try exl3.linear(&t.on, at(rxh), tr, at(dsvh) + eu * n * 2, at(ry), 0, 1, k, n, s);
            try t.stream.synchronize();
            const want_xh = try rig.download(u16, rxh);
            defer gpa.free(want_xh);
            const want_y = try rig.download(f32, ry);
            defer gpa.free(want_y);
            if (!live) @memset(want_xh, 0);
            if (!live) @memset(want_y, 0);
            try std.testing.expectEqualSlices(u16, want_xh, xh[p * k ..][0..k]);
            const have_y = y[p * 2 * n + n ..][0..n];
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_y), std.mem.sliceAsBytes(have_y));
        }
    }
}

test "the fp16 linears' product sums each lane's fp32 chain, then the wave's butterfly, into fp32 and bf16" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3D6 };
    const rows = 5;
    const n = 70;
    const k = 300;
    const x = try gpa.alloc(u16, rows * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(rng.unit() * 2);
    const w = try base.randomHalves(&rng, n * k);
    defer gpa.free(w);
    var dx = try t.upload(x);
    defer dx.free();
    var dw = try t.upload(w);
    defer dw.free();
    var d32 = try t.alloc(rows * n * 4);
    defer d32.free();
    var d16 = try t.alloc(rows * n * 2);
    defer d16.free();
    try exl3.plain(&t.on, at(dx), 2, at(dw), at(d32), 0, rows, n, k, t.stream.handle);
    try exl3.plain(&t.on, at(dx), 2, at(dw), at(d16), 2, rows, n, k, t.stream.handle);
    try t.stream.synchronize();
    const got32 = try rig.download(f32, d32);
    defer gpa.free(got32);
    const got16 = try rig.download(u16, d16);
    defer gpa.free(got16);
    for (0..rows) |r| for (0..n) |c| {
        var lane: [32]f32 = @splat(0);
        for (&lane, 0..) |*acc, j| {
            var i = j;
            while (i < k) : (i += 32) {
                const xv: f32 = @floatCast(rig.bf16Value(x[r * k + i]));
                const wv: f32 = @floatCast(rig.f16Value(w[c * k + i]));
                acc.* = @mulAdd(f32, xv, wv, acc.*);
            }
        }
        var off: usize = 16;
        while (off > 0) : (off /= 2) {
            var next: [32]f32 = undefined;
            for (&next, 0..) |*v, j| v.* = lane[j] + lane[j ^ off];
            lane = next;
        }
        try std.testing.expectEqual(@as(u32, @bitCast(lane[0])), @as(u32, @bitCast(got32[r * n + c])));
        try std.testing.expectEqual(bf16Round(lane[0]), got16[r * n + c]);
    };
}
