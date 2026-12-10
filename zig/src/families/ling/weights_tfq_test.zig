//! TFQ6 pack reading on the host: detection, a rank's 128-block cuts against the whole tensor's product, refusals.
const std = @import("std");
const cuda = @import("cuda");
const tq = @import("weights_tfq.zig");
const cuts = @import("weights_cut.zig");

const tfq6 = cuda.tfq6_format;
const t = std.testing;

/// A 256 x 256 tensor at 2 bpw with random words and finite scales, S_u and S_v, as one shard holds it.
const Fixture = struct {
    words: [4 * 1024]u32,
    scales: [4]u16,
    susv: [512]u16,
    metas: [1]tfq6.Tfp6TensorMeta,

    fn init(f: *Fixture, seed: u64) void {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        for (&f.words) |*w| w.* = r.int(u32);
        for (&f.scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + r.float(f32))));
        for (&f.susv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + r.float(f32))));
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        @memcpy(m.name[0..4], "proj");
        m.r = 256;
        m.c = 256;
        m.rate_x2 = 4;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv;
        m.su_off = 0;
        m.sv_off = 256;
        m.word_count = f.words.len;
        f.metas = .{m};
    }

    fn shard(f: *const Fixture) tfq6.Tfp6Shard {
        return .{
            .bytes = &.{},
            .header = undefined,
            .metas = &f.metas,
            .scales = &f.scales,
            .su_sv = &f.susv,
            .weights = &f.words,
        };
    }
};

/// The A16 reference product of what `place` put in `l`: n outputs of x.
fn product(l: *const tq.Lists, p: tq.Placed, x: []const f32, y: []f64) !void {
    const su: ?[]align(1) const u16 = if (p.su) |o| l.susv.items[o..][0..p.k] else null;
    const sv: ?[]align(1) const u16 = if (p.sv) |o| l.susv.items[o..][0..p.n] else null;
    try tfq6.matvecRef(l.words.items[p.words..], l.scales.items[p.scales..], p.n, p.k, p.rate, su, sv, x, false, y);
}

test "a rank's row cut computes the whole tensor's rows bit for bit, column cuts sum to its product" {
    var f: Fixture = undefined;
    f.init(7);
    const sh = f.shard();
    var x: [256]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(3);
    for (&x) |*v| v.* = rng.random().floatNorm(f32);
    var whole: tq.Lists = .{};
    defer whole.deinit(t.allocator);
    var full: [256]f64 = undefined;
    try product(&whole, try tq.place(t.allocator, &whole, sh, &f.metas[0], .{}, null), &x, &full);

    var rows: tq.Lists = .{};
    defer rows.deinit(t.allocator);
    const pr = try tq.place(t.allocator, &rows, sh, &f.metas[0], .{ .out = &.{.{ .lo = 128, .hi = 256 }} }, null);
    try t.expectEqual(@as(u32, 128), pr.n);
    try t.expectEqual(@as(usize, 2 * 1024), rows.words.items.len); // two of the four blocks, words as stored
    var half: [128]f64 = undefined;
    try product(&rows, pr, &x, &half);
    try t.expectEqualSlices(f64, full[128..], &half);

    var sum: [256]f64 = @splat(0);
    for ([_]usize{ 0, 128 }) |lo| {
        var cols: tq.Lists = .{};
        defer cols.deinit(t.allocator);
        const pc = try tq.place(t.allocator, &cols, sh, &f.metas[0], .{ .in = .{ .lo = lo, .hi = lo + 128 } }, null);
        try t.expectEqual(@as(u32, 128), pc.k);
        var y: [256]f64 = undefined;
        try product(&cols, pc, x[lo..][0..128], &y);
        for (&sum, y) |*s, v| s.* += v;
    }
    for (full, sum) |a, b| try t.expectApproxEqRel(a, b, 1e-9);
}

test "cuts off the 128 grid, cuts of padded tensors and mixed rates are refused" {
    var f: Fixture = undefined;
    f.init(1);
    var l: tq.Lists = .{};
    defer l.deinit(t.allocator);
    const m = &f.metas[0];
    const off: cuts.Span = .{ .lo = 64, .hi = 192 };
    try t.expectError(error.TpCut, tq.place(t.allocator, &l, f.shard(), m, .{ .out = &.{off} }, null));
    try t.expectError(error.TpCut, tq.place(t.allocator, &l, f.shard(), m, .{ .in = .{ .lo = 128, .hi = 384 } }, null));
    f.metas[0].orig_r = 200;
    const first: cuts.Span = .{ .lo = 0, .hi = 128 };
    try t.expectError(error.TpCut, tq.place(t.allocator, &l, f.shard(), m, .{ .out = &.{first} }, null));
    f.metas[0].orig_r = 0;
    f.metas[0].flags |= tfq6.flag_per_rowblk_rate;
    try t.expectError(error.Tfq6Format, tq.place(t.allocator, &l, f.shard(), m, .{}, null));
}

test "an A8 tensor cuts to the same words, scales, S_u and S_v as its A16 twin" {
    var f: Fixture = undefined;
    f.init(5);
    const c: cuts.Cut = .{ .in = .{ .lo = 128, .hi = 256 } };
    var plain: tq.Lists = .{};
    defer plain.deinit(t.allocator);
    const pp = try tq.place(t.allocator, &plain, f.shard(), &f.metas[0], c, null);
    f.metas[0].flags |= tfq6.flag_a8_hadamard;
    var a8: tq.Lists = .{};
    defer a8.deinit(t.allocator);
    const pa = try tq.place(t.allocator, &a8, f.shard(), &f.metas[0], c, null);
    try t.expectEqualDeep(pp, pa);
    try t.expectEqualSlices(u32, plain.words.items, a8.words.items);
    try t.expectEqualSlices(u16, plain.scales.items, a8.scales.items);
    try t.expectEqualSlices(u16, plain.susv.items, a8.susv.items); // S_u of columns 128..256: whole A8 blocks
}

test "a layer's experts are all A8 or all A16" {
    var f: Fixture = undefined;
    f.init(2);
    var a8: ?bool = null;
    try tq.sameA8(&a8, &f.metas[0]);
    try t.expectEqual(@as(?bool, false), a8);
    f.metas[0].flags |= tfq6.flag_a8_hadamard;
    try t.expectError(error.Tfq6MixedA8Group, tq.sameA8(&a8, &f.metas[0]));
    a8 = null;
    try tq.sameA8(&a8, &f.metas[0]);
    try tq.sameA8(&a8, &f.metas[0]);
    try t.expectEqual(@as(?bool, true), a8);
}

test "an expert's descriptor points at its three cuts and flags each S_u and S_v it has" {
    const gu: tq.Placed = .{ .words = 0, .scales = 0, .su = 0, .sv = 4096, .n = 640, .k = 4096, .orig_n = 640, .orig_k = 4096, .rate = 5 };
    var u = gu;
    u.words = 51200;
    u.scales = 160;
    u.sv = 4736;
    const d: tq.Placed = .{ .words = 112640, .scales = 320, .su = 5376, .n = 4096, .k = 640, .orig_n = 4096, .orig_k = 640, .rate = 4 };
    const g = gu;
    const em = tq.expertMeta(g, u, d);
    try t.expectEqual(@as(u32, 0b011111), em.flags);
    try t.expectEqual(em.gate_su_off, em.up_su_off); // gate and up read one S_u
    try t.expectEqual(@as(u64, 112640), em.down_word_off);
    try t.expectEqual(@as(u32, 5376), em.down_su_off);
}

test "a folder is a TFQ6 pack when it holds a TFP6 shard, whatever its config says" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try t.expect(!tq.detect(io, path));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L04.tffp6", .data = "" });
    try t.expect(tq.detect(io, path));
}
