//! Qwen4 dense Living Weights host contract: layout admission, explicit gate-mode backward, and SwiGLU pocket adjoints.
const std = @import("std");
const cfg = @import("config.zig");

pub const GateMode = cfg.Gate;

pub const Error = error{
    LivingRequiresDenseQwen4,
    LivingPleBackwardUnsupported,
    LivingUnsupportedQuantGroup,
    LivingShape,
    LivingAlias,
    LivingNonfinite,
};

fn scalar(comptime T: type) void {
    if (T != f32 and T != f64) @compileError("Qwen4 living backward requires f32 or f64");
}

fn disjoint(comptime T: type, a: []const T, b: []const T) Error!void {
    if (a.len == 0 or b.len == 0) return;
    const a0 = @intFromPtr(a.ptr);
    const a1 = a0 + a.len * @sizeOf(T);
    const b0 = @intFromPtr(b.ptr);
    const b1 = b0 + b.len * @sizeOf(T);
    if (a0 < b1 and b0 < a1) return error.LivingAlias;
}

fn finite(comptime T: type, xs: []const T) Error!void {
    for (xs) |x| if (!std.math.isFinite(x)) return error.LivingNonfinite;
}

fn sigmoid(comptime T: type, x: T) T {
    const e = @exp(-@abs(x));
    return if (x >= 0) 1 / (1 + e) else e / (1 + e);
}

fn silu(comptime T: type, x: T) T {
    return x * sigmoid(T, x);
}

fn siluDeriv(comptime T: type, x: T) T {
    const s = sigmoid(T, x);
    return s * (1 + x * (1 - s));
}

/// Admits dense Qwen4 learning layouts before allocation; refuses MoE, PLE, and group-32 Flash Next layouts.
pub fn admitDenseLearning(experts: usize, ple_count: usize, hidden: usize, intermediate: usize, layers: usize, quant_group: u16) Error!void {
    if (experts != 0) return error.LivingRequiresDenseQwen4;
    if (ple_count != 0) return error.LivingPleBackwardUnsupported;
    if (hidden == 0 or intermediate == 0 or layers == 0) return error.LivingShape;
    if (quant_group != 0 and quant_group != 64) return error.LivingUnsupportedQuantGroup;
    const per_layer = std.math.mul(usize, hidden, intermediate) catch return error.LivingShape;
    _ = std.math.mul(usize, per_layer, layers) catch return error.LivingShape;
}

/// Evaluates `context * act(logit)` under explicit gate mode (`silu` for Qwen4 dense, `sigmoid` for Flash Next).
pub fn gateForward(comptime T: type, mode: GateMode, context: T, logit: T) T {
    scalar(T);
    return switch (mode) {
        .silu => context * silu(T, logit),
        .sigmoid => context * sigmoid(T, logit),
    };
}

/// Computes exact adjoints `(dx, dg)` for `y = context * act(logit)` under an explicit `GateMode`.
pub fn gateModeBackward(comptime T: type, mode: GateMode, context: []const T, logits: []const T, dout: []const T, dx: []T, dg: []T) Error!void {
    scalar(T);
    const n = context.len;
    if (n == 0 or logits.len != n or dout.len != n or dx.len != n or dg.len != n) return error.LivingShape;
    for ([_][]T{ dx, dg }) |out| for ([_][]const T{ context, logits, dout }) |inp| try disjoint(T, out, inp);
    try disjoint(T, dx, dg);
    for ([_][]const T{ context, logits, dout }) |inp| try finite(T, inp);
    errdefer {
        @memset(dx, 0);
        @memset(dg, 0);
    }
    for (context, logits, dout, dx, dg) |x, g, dy, *to_x, *to_g| {
        switch (mode) {
            .silu => {
                const act = silu(T, g);
                to_x.* = dy * act;
                to_g.* = dy * x * siluDeriv(T, g);
            },
            .sigmoid => {
                const s = sigmoid(T, g);
                to_x.* = dy * s;
                to_g.* = dy * x * s * (1 - s);
            },
        }
    }
    try finite(T, dx);
    try finite(T, dg);
}

/// Dense SwiGLU + appended pocket weights: `w_gate`/`w_up` are `[base_w, h]`, `w_down` is `[h, base_w]`.
pub fn SwigluWeights(comptime T: type) type {
    return struct {
        hidden: usize,
        base_w: usize,
        pocket_w: usize,
        w_gate: []const T,
        w_up: []const T,
        w_down: []const T,
        p_gate: []const T,
        p_up: []const T,
        p_down: []const T,
    };
}

/// Adjoint buffers matching `SwigluWeights(T)` plus input gradient `dx` (`[hidden]`).
pub fn SwigluGrads(comptime T: type) type {
    return struct {
        dx: []T,
        dw_gate: []T,
        dw_up: []T,
        dw_down: []T,
        dp_gate: []T,
        dp_up: []T,
        dp_down: []T,

        pub fn zero(self: @This()) void {
            @memset(self.dx, 0);
            @memset(self.dw_gate, 0);
            @memset(self.dw_up, 0);
            @memset(self.dw_down, 0);
            @memset(self.dp_gate, 0);
            @memset(self.dp_up, 0);
            @memset(self.dp_down, 0);
        }
    };
}

/// Forward pass of dense SwiGLU plus optional appended Living Weights pocket neurons for one token row `x`.
pub fn swigluMlpForward(comptime T: type, w: SwigluWeights(T), x: []const T, out: []T) Error!void {
    scalar(T);
    const h = w.hidden;
    const bw = w.base_w;
    const pw = w.pocket_w;
    if (h == 0 or bw == 0 or x.len != h or out.len != h) return error.LivingShape;
    const base_elems = std.math.mul(usize, bw, h) catch return error.LivingShape;
    const pocket_elems = std.math.mul(usize, pw, h) catch return error.LivingShape;
    if (w.w_gate.len != base_elems or w.w_up.len != base_elems or w.w_down.len != base_elems) return error.LivingShape;
    if (w.p_gate.len != pocket_elems or w.p_up.len != pocket_elems or w.p_down.len != pocket_elems) return error.LivingShape;
    const inputs = [_][]const T{ x, w.w_gate, w.w_up, w.w_down, w.p_gate, w.p_up, w.p_down };
    for (inputs) |inp| try disjoint(T, out, inp); // before the clear: an aliased weight would be zeroed and read back
    for (inputs) |inp| try finite(T, inp);
    @memset(out, 0);
    errdefer @memset(out, 0);
    for (0..bw) |j| {
        var g: T = 0;
        var u: T = 0;
        for (0..h) |k| {
            g += w.w_gate[j * h + k] * x[k];
            u += w.w_up[j * h + k] * x[k];
        }
        const act = silu(T, g) * u;
        for (0..h) |i| out[i] += w.w_down[i * bw + j] * act;
    }
    for (0..pw) |j| {
        var g: T = 0;
        var u: T = 0;
        for (0..h) |k| {
            g += w.p_gate[j * h + k] * x[k];
            u += w.p_up[j * h + k] * x[k];
        }
        const act = silu(T, g) * u;
        for (0..h) |i| out[i] += w.p_down[i * pw + j] * act;
    }
    try finite(T, out);
}

/// Exact backward pass for dense SwiGLU plus appended pocket neurons, preserving base weights untouched.
pub fn swigluMlpBackward(comptime T: type, w: SwigluWeights(T), x: []const T, dout: []const T, gr: SwigluGrads(T)) Error!void {
    scalar(T);
    const h = w.hidden;
    const bw = w.base_w;
    const pw = w.pocket_w;
    if (h == 0 or bw == 0 or x.len != h or dout.len != h or gr.dx.len != h) return error.LivingShape;
    const base_elems = std.math.mul(usize, bw, h) catch return error.LivingShape;
    const pocket_elems = std.math.mul(usize, pw, h) catch return error.LivingShape;
    if (w.w_gate.len != base_elems or w.w_up.len != base_elems or w.w_down.len != base_elems) return error.LivingShape;
    if (w.p_gate.len != pocket_elems or w.p_up.len != pocket_elems or w.p_down.len != pocket_elems) return error.LivingShape;
    if (gr.dw_gate.len != base_elems or gr.dw_up.len != base_elems or gr.dw_down.len != base_elems) return error.LivingShape;
    if (gr.dp_gate.len != pocket_elems or gr.dp_up.len != pocket_elems or gr.dp_down.len != pocket_elems) return error.LivingShape;
    const inputs = [_][]const T{ x, dout, w.w_gate, w.w_up, w.w_down, w.p_gate, w.p_up, w.p_down };
    const outputs = [_][]T{ gr.dx, gr.dw_gate, gr.dw_up, gr.dw_down, gr.dp_gate, gr.dp_up, gr.dp_down };
    for (inputs) |inp| try finite(T, inp);
    for (outputs, 0..) |out, oi| {
        for (inputs) |inp| try disjoint(T, out, inp);
        for (outputs[0..oi]) |prev| try disjoint(T, out, prev);
    }
    gr.zero();
    errdefer gr.zero();
    accumulateBranch(T, h, bw, x, dout, w.w_gate, w.w_up, w.w_down, gr.dx, gr.dw_gate, gr.dw_up, gr.dw_down);
    accumulateBranch(T, h, pw, x, dout, w.p_gate, w.p_up, w.p_down, gr.dx, gr.dp_gate, gr.dp_up, gr.dp_down);
    for (outputs) |out| try finite(T, out);
}

fn accumulateBranch(
    comptime T: type,
    h: usize,
    width: usize,
    x: []const T,
    dout: []const T,
    w_gate: []const T,
    w_up: []const T,
    w_down: []const T,
    dx: []T,
    dw_gate: []T,
    dw_up: []T,
    dw_down: []T,
) void {
    for (0..width) |j| {
        var g: T = 0;
        var u: T = 0;
        for (0..h) |k| {
            g += w_gate[j * h + k] * x[k];
            u += w_up[j * h + k] * x[k];
        }
        const sg = silu(T, g);
        const act = sg * u;
        var d_act: T = 0;
        for (0..h) |i| {
            d_act += dout[i] * w_down[i * width + j];
            dw_down[i * width + j] += dout[i] * act;
        }
        const dg = d_act * u * siluDeriv(T, g);
        const du = d_act * sg;
        for (0..h) |k| {
            dw_gate[j * h + k] += dg * x[k];
            dw_up[j * h + k] += du * x[k];
            dx[k] += dg * w_gate[j * h + k] + du * w_up[j * h + k];
        }
    }
}

fn expectClose(got: f64, want: f64, abs_tol: f64, rel_tol: f64) !void {
    try std.testing.expect(@abs(got - want) <= abs_tol + rel_tol * @abs(want));
}

test "Qwen4 living backward: dense layout admission refuses MoE, PLE, and group-32 Flash Next transpose" {
    try admitDenseLearning(0, 0, 2048, 6144, 24, 0);
    try admitDenseLearning(0, 0, 2048, 6144, 24, 64);
    try std.testing.expectError(error.LivingRequiresDenseQwen4, admitDenseLearning(256, 0, 2048, 512, 40, 64));
    try std.testing.expectError(error.LivingPleBackwardUnsupported, admitDenseLearning(0, 2, 2048, 6144, 24, 64));
    try std.testing.expectError(error.LivingUnsupportedQuantGroup, admitDenseLearning(0, 0, 2048, 6144, 24, 32));
    try std.testing.expectError(error.LivingUnsupportedQuantGroup, admitDenseLearning(0, 0, 2048, 6144, 24, 128));
    try std.testing.expectError(error.LivingShape, admitDenseLearning(0, 0, 0, 6144, 24, 64));
}

test "Qwen4 living backward: explicit silu and sigmoid gates match finite differences and reject wrong-gate substitution" {
    const ctx = [_]f64{ -0.8, 0.35, 1.4, -0.25 };
    const logits = [_]f64{ -1.2, 0.4, 1.5, -0.3 };
    const dout = [_]f64{ 0.7, -1.1, 0.45, 0.9 };
    const eps: f64 = 1e-6;
    inline for (.{ GateMode.silu, GateMode.sigmoid }) |mode| {
        var dx: [4]f64 = undefined;
        var dg: [4]f64 = undefined;
        try gateModeBackward(f64, mode, &ctx, &logits, &dout, &dx, &dg);
        for (0..4) |i| {
            const fd_x = (gateForward(f64, mode, ctx[i] + eps, logits[i]) - gateForward(f64, mode, ctx[i] - eps, logits[i])) / (2 * eps) * dout[i];
            const fd_g = (gateForward(f64, mode, ctx[i], logits[i] + eps) - gateForward(f64, mode, ctx[i], logits[i] - eps)) / (2 * eps) * dout[i];
            try expectClose(dx[i], fd_x, 1e-8, 1e-6);
            try expectClose(dg[i], fd_g, 1e-8, 1e-6);
        }
    }
    // Planted wrong-gate control: Flash Next sigmoid backward must fail against Qwen4 dense silu forward.
    var wrong_dx: [4]f64 = undefined;
    var wrong_dg: [4]f64 = undefined;
    try gateModeBackward(f64, .sigmoid, &ctx, &logits, &dout, &wrong_dx, &wrong_dg);
    var max_err: f64 = 0;
    for (0..4) |i| {
        const silu_fd_g = (gateForward(f64, .silu, ctx[i], logits[i] + eps) - gateForward(f64, .silu, ctx[i], logits[i] - eps)) / (2 * eps) * dout[i];
        max_err = @max(max_err, @abs(wrong_dg[i] - silu_fd_g));
    }
    try std.testing.expect(max_err > 0.1);
}

test "Qwen4 living backward: dense SwiGLU plus pocket neurons match independent binary64 finite differences" {
    const h: usize = 3;
    const bw: usize = 4;
    const pw: usize = 2;
    var x = [_]f64{ 0.4, -0.7, 0.9 };
    const dout = [_]f64{ -0.5, 0.8, 0.3 };
    var w_gate = [_]f64{ 0.2, -0.3, 0.5, -0.4, 0.1, 0.6, 0.3, 0.2, -0.5, -0.1, 0.4, -0.2 };
    var w_up = [_]f64{ -0.2, 0.5, -0.1, 0.3, -0.4, 0.2, 0.4, -0.3, 0.6, 0.1, -0.5, 0.3 };
    var w_down = [_]f64{ 0.3, -0.2, 0.4, -0.1, -0.5, 0.2, 0.1, 0.6, 0.2, 0.4, -0.3, 0.5 };
    var p_gate = [_]f64{ 0.5, -0.2, 0.1, -0.3, 0.4, 0.2 };
    var p_up = [_]f64{ -0.4, 0.3, 0.2, 0.1, -0.2, 0.5 };
    var p_down = [_]f64{ 0.2, -0.3, 0.4, 0.1, -0.2, 0.6 };
    const w: SwigluWeights(f64) = .{
        .hidden = h,
        .base_w = bw,
        .pocket_w = pw,
        .w_gate = &w_gate,
        .w_up = &w_up,
        .w_down = &w_down,
        .p_gate = &p_gate,
        .p_up = &p_up,
        .p_down = &p_down,
    };
    var dx: [h]f64 = undefined;
    var dw_gate: [bw * h]f64 = undefined;
    var dw_up: [bw * h]f64 = undefined;
    var dw_down: [h * bw]f64 = undefined;
    var dp_gate: [pw * h]f64 = undefined;
    var dp_up: [pw * h]f64 = undefined;
    var dp_down: [h * pw]f64 = undefined;
    const gr: SwigluGrads(f64) = .{ .dx = &dx, .dw_gate = &dw_gate, .dw_up = &dw_up, .dw_down = &dw_down, .dp_gate = &dp_gate, .dp_up = &dp_up, .dp_down = &dp_down };
    try swigluMlpBackward(f64, w, &x, &dout, gr);

    const eps: f64 = 1e-6;
    const evalLoss = struct {
        fn run(ww: SwigluWeights(f64), xx: []const f64, dd: []const f64) !f64 {
            var y: [h]f64 = undefined;
            try swigluMlpForward(f64, ww, xx, &y);
            var sum: f64 = 0;
            for (y, dd) |yi, di| sum += yi * di;
            return sum;
        }
    }.run;

    for (0..h) |i| {
        const orig = x[i];
        x[i] = orig + eps;
        const hi = try evalLoss(w, &x, &dout);
        x[i] = orig - eps;
        const lo = try evalLoss(w, &x, &dout);
        x[i] = orig;
        try expectClose(dx[i], (hi - lo) / (2 * eps), 1e-8, 1e-6);
    }
    const pairs = .{ .{ &w_gate, &dw_gate }, .{ &w_up, &dw_up }, .{ &w_down, &dw_down }, .{ &p_gate, &dp_gate }, .{ &p_up, &dp_up }, .{ &p_down, &dp_down } };
    inline for (pairs) |pair| {
        const buf = pair[0];
        const grad = pair[1];
        for (0..buf.len) |i| {
            const orig = buf[i];
            buf[i] = orig + eps;
            const hi = try evalLoss(w, &x, &dout);
            buf[i] = orig - eps;
            const lo = try evalLoss(w, &x, &dout);
            buf[i] = orig;
            try expectClose(grad[i], (hi - lo) / (2 * eps), 1e-8, 1e-6);
        }
    }
}

test "Qwen4 living backward: pre-check refusals leave outputs untouched and arithmetic overflow zeroes outputs" {
    const bad_ctx = [_]f32{ 1.0, std.math.nan(f32) };
    const logits = [_]f32{ 0.5, -0.5 };
    const dout = [_]f32{ 1.0, 1.0 };
    var dx = [_]f32{ 9.0, 9.0 };
    var dg = [_]f32{ 7.0, 7.0 };
    try std.testing.expectError(error.LivingNonfinite, gateModeBackward(f32, .silu, &bad_ctx, &logits, &dout, &dx, &dg));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 9.0, 9.0 }, &dx);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 7.0, 7.0 }, &dg);
    try std.testing.expectError(error.LivingAlias, gateModeBackward(f32, .silu, &logits, &logits, &dout, &dx, &dx));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 9.0, 9.0 }, &dx);

    // Finite inputs whose product overflows to +inf mid-arithmetic must zero both output buffers via errdefer.
    const big_ctx = [_]f32{ 1.0, 1.0e38 };
    const big_logits = [_]f32{ 0.5, 10.0 };
    const big_dout = [_]f32{ 1.0, 1.0e38 };
    try std.testing.expectError(error.LivingNonfinite, gateModeBackward(f32, .silu, &big_ctx, &big_logits, &big_dout, &dx, &dg));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0.0, 0.0 }, &dx);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0.0, 0.0 }, &dg);

    // SwiGLU forward and backward also zero outputs when finite inputs overflow mid-arithmetic.
    var fx = [_]f32{1.0e20};
    const fdout = [_]f32{1.0e20};
    var fw = [_]f32{1.0e20};
    var fout = [_]f32{5.0};
    const fw_s: SwigluWeights(f32) = .{ .hidden = 1, .base_w = 1, .pocket_w = 0, .w_gate = &fw, .w_up = &fw, .w_down = &fw, .p_gate = &.{}, .p_up = &.{}, .p_down = &.{} };
    try std.testing.expectError(error.LivingNonfinite, swigluMlpForward(f32, fw_s, &fx, &fout));
    try std.testing.expectEqual(@as(f32, 0.0), fout[0]);
    var fdx = [_]f32{5.0};
    var fdw_g = [_]f32{5.0};
    var fdw_u = [_]f32{5.0};
    var fdw_d = [_]f32{5.0};
    const fgr: SwigluGrads(f32) = .{ .dx = &fdx, .dw_gate = &fdw_g, .dw_up = &fdw_u, .dw_down = &fdw_d, .dp_gate = &.{}, .dp_up = &.{}, .dp_down = &.{} };
    try std.testing.expectError(error.LivingNonfinite, swigluMlpBackward(f32, fw_s, &fx, &fdout, fgr));
    try std.testing.expectEqual(@as(f32, 0.0), fdx[0]);
    try std.testing.expectEqual(@as(f32, 0.0), fdw_g[0]);
    try std.testing.expectEqual(@as(f32, 0.0), fdw_u[0]);
    try std.testing.expectEqual(@as(f32, 0.0), fdw_d[0]);
}

test "Qwen4 living backward: overflowing shape products fail closed with LivingShape without touching outputs" {
    const max_u = std.math.maxInt(usize);
    const half_plus = (max_u / 2) + 1;
    try std.testing.expectError(error.LivingShape, admitDenseLearning(0, 0, max_u, 2, 1, 64));
    try std.testing.expectError(error.LivingShape, admitDenseLearning(0, 0, half_plus, 2, 1, 64));
    try std.testing.expectError(error.LivingShape, admitDenseLearning(0, 0, 1 << 24, 1 << 24, 1 << 20, 64));

    const x = [_]f32{ 1.0, 2.0 };
    const dout = [_]f32{ 0.5, -0.5 };
    var out = [_]f32{ 4.0, 5.0 };
    var dx = [_]f32{ 6.0, 7.0 };
    var w1 = [_]f32{ 1.0, 1.0 };
    var g1 = [_]f32{ 8.0, 9.0 };
    const bad_base: SwigluWeights(f32) = .{ .hidden = 2, .base_w = half_plus, .pocket_w = 0, .w_gate = &w1, .w_up = &w1, .w_down = &w1, .p_gate = &.{}, .p_up = &.{}, .p_down = &.{} };
    const bad_pocket: SwigluWeights(f32) = .{ .hidden = 2, .base_w = 1, .pocket_w = half_plus, .w_gate = &w1, .w_up = &w1, .w_down = &w1, .p_gate = &.{}, .p_up = &.{}, .p_down = &.{} };
    const bad_gr: SwigluGrads(f32) = .{ .dx = &dx, .dw_gate = &g1, .dw_up = &g1, .dw_down = &g1, .dp_gate = &.{}, .dp_up = &.{}, .dp_down = &.{} };

    try std.testing.expectError(error.LivingShape, swigluMlpForward(f32, bad_base, &x, &out));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 4.0, 5.0 }, &out);
    try std.testing.expectError(error.LivingShape, swigluMlpForward(f32, bad_pocket, &x, &out));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 4.0, 5.0 }, &out);
    try std.testing.expectError(error.LivingShape, swigluMlpBackward(f32, bad_base, &x, &dout, bad_gr));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 6.0, 7.0 }, &dx);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 8.0, 9.0 }, &g1);
    try std.testing.expectError(error.LivingShape, swigluMlpBackward(f32, bad_pocket, &x, &dout, bad_gr));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 6.0, 7.0 }, &dx);
}

test "Qwen4 living backward: forward refuses an output aliasing x or any weight and leaves that buffer untouched" {
    var x = [_]f64{1.0};
    var w_gate = [_]f64{2.0};
    var w_up = [_]f64{1.0};
    var w_down = [_]f64{1.0};
    var p_gate = [_]f64{0.5};
    var p_up = [_]f64{0.25};
    var p_down = [_]f64{0.0};
    const w: SwigluWeights(f64) = .{ .hidden = 1, .base_w = 1, .pocket_w = 1, .w_gate = &w_gate, .w_up = &w_up, .w_down = &w_down, .p_gate = &p_gate, .p_up = &p_up, .p_down = &p_down };
    var out = [_]f64{9.0};
    try swigluMlpForward(f64, w, &x, &out);
    // silu(2) through the separate buffers, bit-exact
    try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, 1.7615941559557646))), @as(u64, @bitCast(out[0])));
    const bufs = [_]*[1]f64{ &x, &w_gate, &w_up, &w_down, &p_gate, &p_up, &p_down };
    for (bufs) |buf| {
        const before: u64 = @bitCast(buf[0]);
        try std.testing.expectError(error.LivingAlias, swigluMlpForward(f64, w, &x, buf));
        try std.testing.expectEqual(before, @as(u64, @bitCast(buf[0])));
    }
}
