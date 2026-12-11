//! The LSTM prediction network against hand-written gate equations and state carry.
const std = @import("std");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const Prediction = @import("prediction.zig").Prediction;
const t = std.testing;

const W = struct {
    embed: [2]f32 = .{ 0.5, -0.25 },
    l0: wts.Lstm = undefined,
    l1: wts.Lstm = undefined,
};

fn reference(w: *const W, token: usize, h0: *f32, c0: *f32, h1: *f32, c1: *f32) f32 {
    var x: f32 = w.embed[token];
    const hh = [2]*f32{ h0, h1 };
    const cc = [2]*f32{ c0, c1 };
    const ls = [2]wts.Lstm{ w.l0, w.l1 };
    for (0..2) |l| {
        var g: [4]f64 = undefined;
        for (0..4) |o| {
            g[o] = @as(f64, ls[l].b_ih[o]) + @as(f64, ls[l].b_hh[o]) +
                @as(f64, ls[l].w_ih[o]) * @as(f64, x) + @as(f64, ls[l].w_hh[o]) * @as(f64, hh[l].*);
        }
        const i = 1.0 / (1.0 + @exp(-g[0]));
        const f = 1.0 / (1.0 + @exp(-g[1]));
        const gg = std.math.tanh(g[2]);
        const o = 1.0 / (1.0 + @exp(-g[3]));
        cc[l].* = @floatCast(f * @as(f64, cc[l].*) + i * gg);
        hh[l].* = @floatCast(o * std.math.tanh(@as(f64, cc[l].*)));
        x = hh[l].*;
    }
    return x;
}

test "prediction: two LSTM steps match the gate equations and carry state" {
    const a = t.allocator;
    var c = cfg.Config.parakeetV3();
    c.decoder_hidden = 1;
    c.vocab = 2;
    var w: wts.Prediction = undefined;
    w.embed = try a.dupe(f32, &.{ 0.5, -0.25 });
    defer a.free(w.embed);
    const values: [2]wts.Lstm = .{
        .{ .w_ih = try a.dupe(f32, &.{ 1, 2, 3, 4 }), .w_hh = try a.dupe(f32, &.{ 0.1, 0.2, 0.3, 0.4 }), .b_ih = try a.dupe(f32, &.{ 0.01, 0.02, 0.03, 0.04 }), .b_hh = try a.dupe(f32, &.{ 0, 0, 0, 0 }) },
        .{ .w_ih = try a.dupe(f32, &.{ 0.5, 0.6, 0.7, 0.8 }), .w_hh = try a.dupe(f32, &.{ 0.05, 0.06, 0.07, 0.08 }), .b_ih = try a.dupe(f32, &.{ 0, 0, 0, 0 }), .b_hh = try a.dupe(f32, &.{ 0, 0, 0, 0 }) },
    };
    defer {
        for (values) |l| {
            a.free(l.w_ih);
            a.free(l.w_hh);
            a.free(l.b_ih);
            a.free(l.b_hh);
        }
    }
    w.layers = values;
    var p = try Prediction.init(a, c, &w);
    defer p.deinit();
    try p.start(1);
    const blank_start = p.hidden()[0];
    try p.startZero();
    const zero_start = p.hidden()[0];
    try t.expect(blank_start != zero_start);
    try p.start(1);
    var h0: f32 = 0;
    var c0: f32 = 0;
    var h1: f32 = 0;
    var c1: f32 = 0;
    var ww = W{ .l0 = values[0], .l1 = values[1] };
    _ = reference(&ww, 1, &h0, &c0, &h1, &c1);
    const out1 = try p.step(0);
    const want1 = reference(&ww, 0, &h0, &c0, &h1, &c1);
    try t.expectApproxEqAbs(want1, out1[0], 1e-6);
    const out2 = try p.step(0);
    const want2 = reference(&ww, 0, &h0, &c0, &h1, &c1);
    try t.expectApproxEqAbs(want2, out2[0], 1e-6);
    p.reset();
    try p.start(1);
    const again = try p.step(0);
    try t.expectApproxEqAbs(want1, again[0], 1e-6);
}

const Trial = struct { c: cfg.Config, w: wts.Prediction };

fn initTrial(gpa: std.mem.Allocator, trial: *const Trial) !void {
    var p = try Prediction.init(gpa, trial.c, &trial.w);
    p.deinit();
}

test "prediction: init unwinds every allocation failure" {
    const a = t.allocator;
    var c = cfg.Config.parakeetV3();
    c.decoder_hidden = 2;
    c.vocab = 3;
    var w: wts.Prediction = undefined;
    w.embed = try a.alloc(f32, c.vocab * c.decoder_hidden);
    defer a.free(w.embed);
    @memset(w.embed, 0);
    for (&w.layers) |*l| {
        l.w_ih = try a.alloc(f32, 4 * c.decoder_hidden * c.decoder_hidden);
        l.w_hh = try a.alloc(f32, 4 * c.decoder_hidden * c.decoder_hidden);
        l.b_ih = try a.alloc(f32, 4 * c.decoder_hidden);
        l.b_hh = try a.alloc(f32, 4 * c.decoder_hidden);
        @memset(l.w_ih, 0);
        @memset(l.w_hh, 0);
        @memset(l.b_ih, 0);
        @memset(l.b_hh, 0);
    }
    defer {
        for (w.layers) |l| {
            a.free(l.w_ih);
            a.free(l.w_hh);
            a.free(l.b_ih);
            a.free(l.b_hh);
        }
    }
    var trial: Trial = .{ .c = c, .w = w };
    try t.checkAllAllocationFailures(a, initTrial, .{&trial});
}
