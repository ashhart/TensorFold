//! GPU test: the short-prompt one-wave-per-output hc_down tile is bit-identical to the 64x128 tile.

const std = @import("std");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const fus = @import("../launches/exl3_hc.zig");
const frag = @import("../launches/exl3_hc_frag.zig");
const util = @import("../launches/util.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn randomBf16(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.5));
    return out;
}

fn randomHalves(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.normal() * 0.5)));
    return out;
}

const streams: usize = 4;
const hidden: usize = 2048;
const wide = streams * hidden;
const low: usize = 256;
const n_down = low + streams;
const nb_h = @min(hidden, 1024) / 32;
const max_rows: usize = 700;

const Out = struct {
    act: DeviceBuffer,
    inj: DeviceBuffer,
    rinv: DeviceBuffer,

    fn init(t: *Rig) !Out {
        return .{
            .act = try t.alloc(max_rows * low * 2),
            .inj = try t.alloc(max_rows * streams * 2),
            .rinv = try t.alloc(max_rows * streams * 4),
        };
    }

    fn clear(o: *Out) !void {
        inline for (.{ "act", "inj", "rinv" }) |f| try @field(o, f).fill8(0xA5);
    }

    fn free(o: *Out) void {
        o.act.free();
        o.inj.free();
        o.rinv.free();
    }
};

fn expectSame(a: DeviceBuffer, b: DeviceBuffer) !void {
    const x = try rig.download(u8, a);
    defer gpa.free(x);
    const y = try rig.download(u8, b);
    defer gpa.free(y);
    try std.testing.expectEqualSlices(u8, x, y);
}

test "exl3 hc_down frag tile == 64x128 tile bit for bit (f16/bf16 weights, bf16/f16 h, norm on/off, tails, windows)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0xF4A6 };

    const h_bf = try randomBf16(&rng, max_rows * wide);
    defer gpa.free(h_bf);
    const h_f16 = try randomHalves(&rng, max_rows * wide);
    defer gpa.free(h_f16);
    const w_bf = try randomBf16(&rng, n_down * wide);
    defer gpa.free(w_bf);
    const w_f16 = try randomHalves(&rng, n_down * wide);
    defer gpa.free(w_f16);
    const psq = try gpa.alloc(f32, max_rows * streams * nb_h);
    defer gpa.free(psq);
    for (psq) |*v| v.* = 64.0 * (0.5 + rng.unit() * rng.unit());
    const scale = try gpa.alloc(f32, wide);
    defer gpa.free(scale);
    for (scale) |*v| v.* = 0.5 + 0.5 * rng.unit() * rng.unit();

    var dh_bf = try t.upload(h_bf);
    defer dh_bf.free();
    var dh_f16 = try t.upload(h_f16);
    defer dh_f16.free();
    var dw_bf = try t.upload(w_bf);
    defer dw_bf.free();
    var dw_f16 = try t.upload(w_f16);
    defer dw_f16.free();
    var dpsq = try t.upload(psq);
    defer dpsq.free();
    var dsc = try t.upload(scale);
    defer dsc.free();
    var o_ref = try Out.init(t);
    defer o_ref.free();
    var o_new = try Out.init(t);
    defer o_new.free();

    const Case = struct { m: usize, m0: usize, mc: usize };
    const cases = [_]Case{
        .{ .m = 1, .m0 = 0, .mc = 1 },     .{ .m = 37, .m0 = 0, .mc = 37 },   .{ .m = 64, .m0 = 0, .mc = 64 },
        .{ .m = 150, .m0 = 0, .mc = 150 }, .{ .m = 511, .m0 = 0, .mc = 511 }, .{ .m = 700, .m0 = 101, .mc = 299 },
    };
    for ([_]c_int{ 1, 2 }) |w_kind| for ([_]c_int{ 2, 1 }) |kind| for ([_]bool{ true, false }) |norm| for (cases) |c| {
        var args: fus.HcDownArgs = .{
            .h = if (kind == 2) at(dh_bf) else at(dh_f16),
            .part_sq = if (norm) at(dpsq) else 0,
            .scale = at(dsc),
            .rinv_out = 0,
            .w = if (w_kind == 1) at(dw_f16) else at(dw_bf),
            .act = 0,
            .inject = 0,
            .kind = kind,
            .m = @intCast(c.m),
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .nb_h = nb_h,
            .eps = 1e-6,
            .m0 = @intCast(c.m0),
            .m_count = @intCast(c.mc),
        };
        try std.testing.expect(frag.use(args));
        try o_ref.clear();
        try o_new.clear();

        args.act = at(o_ref.act);
        args.inject = at(o_ref.inj);
        args.rinv_out = if (norm) at(o_ref.rinv) else 0;
        var a_ref: util.Args = .{};
        try a_ref.add(args);
        const f_ref = if (w_kind == 1) t.on.exl3_hc.hc_down_gates_w12_f16 else t.on.exl3_hc.hc_down_gates_w12_bf16;
        try t.on.go(f_ref, .{ .x = 2, .y = @intCast((c.mc + 63) / 64), .z = 1 }, .{ .x = 256, .y = 1, .z = 1 }, 0, t.stream.handle, &a_ref);

        args.act = at(o_new.act);
        args.inject = at(o_new.inj);
        args.rinv_out = if (norm) at(o_new.rinv) else 0;
        try fus.hcDownGates(&t.on, w_kind, args, t.stream.handle);
        try t.stream.synchronize();

        try expectSame(o_ref.act, o_new.act);
        try expectSame(o_ref.inj, o_new.inj);
        try expectSame(o_ref.rinv, o_new.rinv);
    };
}
