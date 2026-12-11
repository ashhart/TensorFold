//! Parakeet's two-layer LSTM prediction network: PyTorch gate order with explicit (h, c).
const std = @import("std");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const Config = cfg.Config;
const Weights = wts.Prediction;

pub const State = struct { h: []f32, c: []f32 };

pub const Prediction = struct {
    gpa: std.mem.Allocator,
    c: Config,
    w: *const Weights,
    state: [2]State,
    out: []f32,
    zero: []f32,
    started: bool = false,

    pub fn init(gpa: std.mem.Allocator, c: Config, w: *const Weights) !Prediction {
        var p: Prediction = .{ .gpa = gpa, .c = c, .w = w, .state = undefined, .out = undefined, .zero = undefined };
        p.out = try gpa.alloc(f32, c.decoder_hidden);
        errdefer gpa.free(p.out);
        p.zero = try gpa.alloc(f32, c.decoder_hidden);
        errdefer gpa.free(p.zero);
        @memset(p.zero, 0);
        var inited: usize = 0;
        errdefer {
            for (p.state[0..inited]) |s| {
                gpa.free(s.h);
                gpa.free(s.c);
            }
        }
        for (&p.state) |*s| {
            const h = try gpa.alloc(f32, c.decoder_hidden);
            errdefer gpa.free(h);
            const cc = try gpa.alloc(f32, c.decoder_hidden);
            errdefer gpa.free(cc);
            s.h = h;
            s.c = cc;
            inited += 1;
        }
        p.reset();
        return p;
    }

    pub fn deinit(p: *Prediction) void {
        for (p.state) |s| {
            p.gpa.free(s.h);
            p.gpa.free(s.c);
        }
        p.gpa.free(p.out);
        p.gpa.free(p.zero);
        p.* = undefined;
    }

    pub fn reset(p: *Prediction) void {
        for (p.state) |s| {
            @memset(s.h, 0);
            @memset(s.c, 0);
        }
        @memset(p.out, 0);
        p.started = false;
    }

    /// The decoder's start step: the blank token on a zero state.
    pub fn start(p: *Prediction, blank: usize) !void {
        p.reset();
        _ = try p.step(blank);
    }

    /// The blank-as-pad start: an explicit zero input on a zero state.
    pub fn startZero(p: *Prediction) !void {
        p.reset();
        _ = try p.stepInput(p.zero);
    }

    /// One decoder step for `token`, the LSTM output in `p.out`.
    pub fn step(p: *Prediction, token: usize) ![]const f32 {
        if (token >= p.c.vocab) return error.BadToken;
        const hwidth = p.c.decoder_hidden;
        return p.stepInput(p.w.embed[token * hwidth ..][0..hwidth]);
    }

    fn stepInput(p: *Prediction, input0: []const f32) ![]const f32 {
        const hwidth = p.c.decoder_hidden;
        if (input0.len < hwidth) return error.BadToken;
        var input: []const f32 = input0;
        for (&p.state, &p.w.layers) |*s, *l| {
            const gates = try p.gpa.alloc(f64, 4 * hwidth);
            defer p.gpa.free(gates);
            for (0..4 * hwidth) |o| {
                var v: f64 = @as(f64, l.b_ih[o]) + @as(f64, l.b_hh[o]);
                for (0..hwidth) |i| {
                    v += @as(f64, l.w_ih[o * hwidth + i]) * @as(f64, input[i]);
                    v += @as(f64, l.w_hh[o * hwidth + i]) * @as(f64, s.h[i]);
                }
                gates[o] = v;
            }
            for (0..hwidth) |i| {
                const ig = sigmoid(gates[i]);
                const fg = sigmoid(gates[hwidth + i]);
                const gg = std.math.tanh(gates[2 * hwidth + i]);
                const og = sigmoid(gates[3 * hwidth + i]);
                s.c[i] = @floatCast(fg * @as(f64, s.c[i]) + ig * gg);
                s.h[i] = @floatCast(og * std.math.tanh(@as(f64, s.c[i])));
            }
            input = s.h;
        }
        @memcpy(p.out, input);
        p.started = true;
        return p.out;
    }

    pub fn hidden(p: *const Prediction) []const f32 {
        return p.out;
    }
};

pub fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

test "prediction: a zero-weight step is a zero output" {
    const a = std.testing.allocator;
    const h = 2;
    var c = Config.parakeetV3();
    c.decoder_hidden = h;
    c.vocab = 3;
    var w: Weights = undefined;
    w.embed = try a.alloc(f32, c.vocab * h);
    defer a.free(w.embed);
    @memset(w.embed, 0);
    for (&w.layers) |*l| {
        l.w_ih = try a.alloc(f32, 4 * h * h);
        l.w_hh = try a.alloc(f32, 4 * h * h);
        l.b_ih = try a.alloc(f32, 4 * h);
        l.b_hh = try a.alloc(f32, 4 * h);
        @memset(l.w_ih, 0);
        @memset(l.w_hh, 0);
        @memset(l.b_ih, 0);
        @memset(l.b_hh, 0);
    }
    defer for (w.layers) |l| {
        a.free(l.w_ih);
        a.free(l.w_hh);
        a.free(l.b_ih);
        a.free(l.b_hh);
    };
    var p = try Prediction.init(a, c, &w);
    defer p.deinit();
    try p.start(2);
    const out = try p.step(1);
    for (out) |v| try std.testing.expectEqual(@as(f32, 0), v);
}
