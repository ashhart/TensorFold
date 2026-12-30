//! Needs a Metal device: Ling's TFQ6 kernels on tiny files, rows together against rows alone and a host reference.
const std = @import("std");
const mtl = @import("metal");
const format = @import("tfq6").format;
const native = @import("native_tfq6.zig");
const files = @import("native_tfq6_test.zig");
const kernels = @import("native_kernels_tfq6.zig");
const Ref = @import("native_kernels.zig").Ref;

const t = std.testing;

/// The experts run alone here.
const Nothing = struct {
    pub fn step(_: *const Nothing, _: mtl.ComputeEncoder, _: u3) void {}
};

test "Ling TFQ6 dense on a device: rows sharing a launch and the split decoder give the one-row kernel's bits" {
    const a = t.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try kernels.Pipes.load(device);
    defer pipes.deinit();

    // a fixed-rate form with both sign vectors, a padded any-rate matrix, and a tall low-rate one
    const specs = [_]files.Spec{
        .{ .name = "wide", .r = 256, .c = 512, .flags = format.flag_has_su | format.flag_has_sv },
        .{ .name = "padded", .r = 128, .c = 256, .orig_r = 100, .orig_c = 200, .rate = 7, .flags = format.flag_has_sv },
        .{ .name = "tall", .r = 384, .c = 128, .rate = 5, .flags = format.flag_has_su },
    };
    const bytes = try files.build(a, &specs, 11);
    defer a.free(bytes);
    const view = try format.validateTfp6Shard(bytes);
    const shared = mtl.ResourceOptions.shared;
    const max_rows = 16;
    const shard = try device.buffer(bytes.len, shared);
    defer shard.deinit();
    @memcpy(shard.slice(u8, bytes.len), bytes);
    const x = try device.buffer(max_rows * 512 * 2, shared);
    defer x.deinit();
    var prng = std.Random.DefaultPrng.init(5);
    for (x.slice(u16, max_rows * 512)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 4 - 2)) >> 16);
    const rot = try device.buffer(max_rows * 512 * 4, shared);
    defer rot.deinit();
    const sums = try device.buffer(max_rows * 384 * 4, shared);
    defer sums.deinit();
    var out: [3]mtl.Buffer = undefined;
    for (&out) |*b| b.* = try device.buffer(max_rows * 384 * 2, shared);
    defer for (out) |b| b.deinit();

    var why: @import("config.zig").Why = .{};
    for (specs) |spec| {
        const n = if (spec.orig_r != 0) spec.orig_r else spec.r;
        const k = if (spec.orig_c != 0) spec.orig_c else spec.c;
        const m: native.Matrix = .{ .buf = shard, .at = (try native.place(view, spec.name, n, k, &why)).? };
        for ([_]u32{ 1, 2, 3, 5, 8, 9, 16 }) |rows| {
            for (out) |b| @memset(b.slice(u8, max_rows * 384 * 2), 0xa5);
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            pipes.rotateInput(e, &m, .{ .buf = x }, .{ .buf = rot }, rows, k);
            e.barrier();
            for (0..rows) |r| pipes.decode(e, &m, (Ref{ .buf = rot }).at(r * m.at.c * 4), (Ref{ .buf = out[0] }).at(r * n * 2), 1, n);
            pipes.decode(e, &m, .{ .buf = rot }, .{ .buf = out[1] }, rows, n);
            pipes.split(e, &m, .{ .buf = rot }, .{ .buf = sums }, rows);
            e.barrier();
            pipes.splitOut(e, &m, .{ .buf = sums }, .{ .buf = out[2] }, rows, n);
            e.end();
            cb.commit();
            cb.wait();
            const want = out[0].slice(u8, max_rows * 384 * 2);
            // the one-row kernel wrote something, and nothing past the rows asked for
            try t.expect(!std.mem.allEqual(u8, want[0 .. rows * n * 2], 0xa5));
            try t.expect(std.mem.allEqual(u8, want[rows * n * 2 ..], 0xa5));
            try t.expectEqualSlices(u8, want, out[1].slice(u8, want.len));
            try t.expectEqualSlices(u8, want, out[2].slice(u8, want.len));
        }
    }
}

/// `name`'s product with `x` in float64, by core's reference.
fn product(view: format.Tfp6Shard, name: []const u8, x: []const f32, y: []f64) !void {
    const m = view.find(name).?;
    try format.matvecRef(view.tensorWords(m), view.tensorScales(m), m.r, m.c, m.rate_x2, view.tensorSu(m), view.tensorSv(m), x, false, y);
}

/// One expert's output for `x`: silu(gate x) * (up x), through down.
fn expertRef(comptime hidden: usize, comptime inter: usize, view: format.Tfp6Shard, e: usize, x: []const f32, y: []f64) !void {
    var buf: [3][16]u8 = undefined;
    var g: [inter]f64 = undefined;
    var u: [inter]f64 = undefined;
    var act: [inter]f32 = undefined;
    try product(view, try std.fmt.bufPrint(&buf[0], "e{d:0>3}.gate", .{e}), x, &g);
    try product(view, try std.fmt.bufPrint(&buf[1], "e{d:0>3}.up", .{e}), x, &u);
    for (&act, g, u) |*v, a, b| v.* = @floatCast(a / (1 + @exp(-a)) * b);
    try product(view, try std.fmt.bufPrint(&buf[2], "e{d:0>3}.down", .{e}), &act, y[0..hidden]);
}

test "Ling TFQ6 experts on a device: rows together give the bits of rows alone, near the float64 product" {
    const a = t.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try kernels.Pipes.load(device);
    defer pipes.deinit();
    const hidden = 256;
    const inter = 128;
    const topk = 2;
    const count = 3;
    const max_rows = 16;
    const shared = mtl.ResourceOptions.shared;
    // 2.5 bits is the rate Ling's own dispatch adds, 3.5 one the shared dispatch has, 3 one it decodes generically
    inline for (.{ 5, 7, 6 }) |rate| {
        const specs = files.expertSpecs(count, hidden, inter, rate, files.both);
        const bytes = try files.build(a, &specs, rate);
        defer a.free(bytes);
        const view = try format.validateTfp6Shard(bytes);
        const shard = try device.buffer(bytes.len, shared);
        defer shard.deinit();
        @memcpy(shard.slice(u8, bytes.len), bytes);
        const desc = try device.buffer(count * @sizeOf(native.ExpertDesc), shared);
        defer desc.deinit();
        var why: @import("config.zig").Why = .{};
        const h = try native.describeAll(a, bytes, .{ .experts = count, .hidden = hidden, .intermediate = inter }, desc.slice(native.ExpertDesc, count), "tiny", &why);
        const w: native.Experts = .{ .file = undefined, .buf = shard, .desc = desc, .weights = @intCast(h.off_weights), .scales = @intCast(h.off_scales), .signs = @intCast(h.off_su_sv) };

        const x = try device.buffer(max_rows * hidden * 2, shared);
        defer x.deinit();
        const picks = try device.buffer(max_rows * topk * 4, shared);
        defer picks.deinit();
        const weights = try device.buffer(max_rows * topk * 4, shared);
        defer weights.deinit();
        var prng = std.Random.DefaultPrng.init(rate);
        for (x.slice(u16, max_rows * hidden)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) - 0.5)) >> 16);
        const work = try device.buffer(native.ExpertScratch.of(max_rows, topk, hidden, inter).bytes, shared);
        defer work.deinit();
        const alone = try device.buffer(max_rows * hidden * 2, shared);
        defer alone.deinit();
        const together = try device.buffer(max_rows * hidden * 2, shared);
        defer together.deinit();

        for ([_]bool{ false, true }) |repeated| {
            for (0..max_rows) |r| {
                const pick = picks.slice(u32, max_rows * topk)[r * topk ..][0..topk];
                const share = weights.slice(f32, max_rows * topk)[r * topk ..][0..topk];
                // expert 0 serves most rows, so its rows are taken four at a time with every remainder
                pick.* = .{ if (r % 5 == 4) 2 else 0, 1 };
                share.* = .{ 0.75, 0.25 };
                // what NaN logits leave: expert 0 again with weight 0, so it has more pairs than the round has rows
                if (repeated and r % 4 != 3) {
                    pick.* = .{ 0, 0 };
                    share.* = .{ 1, 0 };
                }
            }
            for ([_]u32{ 1, 2, 3, 4, 5, 8, 16 }) |rows| {
                @memset(alone.slice(u8, max_rows * hidden * 2), 0xa5);
                @memset(together.slice(u8, max_rows * hidden * 2), 0xa5);
                @memset(work.slice(u8, work.length()), 0xff); // NaN: a product nobody writes shows in the sum
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                var call: kernels.Call = .{ .rows = 1, .hidden = hidden, .inter = inter, .experts = count, .topk = topk, .limit = 0, .shared = false };
                for (0..rows + 1) |i| {
                    // one row a launch, then all of them in one
                    const last = i == rows;
                    const r = if (last) 0 else i;
                    if (last) call.rows = rows;
                    const out = Ref{ .buf = if (last) together else alone, .off = r * hidden * 2 };
                    kernels.experts(&pipes, e, &w, .{ .buf = x, .off = r * hidden * 2 }, .{ .buf = picks, .off = r * topk * 4 }, .{ .buf = weights, .off = r * topk * 4 }, .{ .buf = x }, @as(?Nothing, null), out, .of(work, call.rows, topk, hidden, inter), call);
                    e.barrier();
                }
                e.end();
                cb.commit();
                cb.wait();
                try t.expect(cb.failure() == null);
                const got = together.slice(u8, max_rows * hidden * 2);
                try t.expectEqualSlices(u8, alone.slice(u8, got.len), got);
                try t.expect(std.mem.allEqual(u8, got[rows * hidden * 2 ..], 0xa5));
            }
            for (0..max_rows) |r| {
                var in: [hidden]f32 = undefined;
                for (&in, x.slice(u16, max_rows * hidden)[r * hidden ..][0..hidden]) |*v, bits| v.* = @bitCast(@as(u32, bits) << 16);
                var want: [hidden]f64 = @splat(0);
                var err: f64 = 0;
                var norm: f64 = 0;
                for (picks.slice(u32, max_rows * topk)[r * topk ..][0..topk], weights.slice(f32, max_rows * topk)[r * topk ..][0..topk]) |e, share| {
                    var y: [hidden]f64 = undefined;
                    try expertRef(hidden, inter, view, e, &in, &y);
                    for (&want, y) |*v, one| v.* += share * one;
                }
                for (want, together.slice(u16, max_rows * hidden)[r * hidden ..][0..hidden]) |v, bits| {
                    const d = @as(f64, @as(f32, @bitCast(@as(u32, bits) << 16))) - v;
                    err += d * d;
                    norm += v * v;
                }
                // BF16 steps between products: about 1% of the row's size; a wrong decode is off by all of it
                try t.expect(norm > 0 and @sqrt(err / norm) < 0.03);
            }
        }
    }
}
