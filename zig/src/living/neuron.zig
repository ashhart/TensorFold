//! A pocket neuron's activation for each family's kind, and the gate and up rows a gated neuron is written as.
const std = @import("std");
const Neuron = @import("family.zig").Neuron;

pub fn sigmoid(y: f32) f32 {
    return 1 / (1 + @exp(-y));
}

pub fn silu(y: f32) f32 {
    return y * sigmoid(y);
}

/// gelu's tanh form, 0.5 y (1 + tanh(sqrt(2 / pi) (y + 0.044715 y^3))), in f32: Gemma 4's gelu_pytorch_tanh.
pub fn gelu(y: f32) f32 {
    const inner: f32 = 0.7978845608028654 * (y + 0.044715 * y * y * y);
    return 0.5 * y * (1 + std.math.tanh(inner));
}

/// The activation of a neuron of kind `n` at input x: `z` is u x (u as fitted), `zg` its gate row's g x (gated kinds).
pub fn act(n: Neuron, z: f32, zg: f32) f32 {
    return switch (n.act) {
        .relu2 => if (z > 0) z * z else 0,
        .swiglu => silu(zg) * (z / n.sharp), // its up row is u / sharp
        .geglu => gelu(zg) * (z / n.sharp),
    };
}

/// A gated neuron's gate row from its fitted input u: sharp u.
pub fn gateRow(n: Neuron, u: []const f32, out: []f32) void {
    for (out, u) |*o, x| o.* = n.sharp * x;
}

/// The up row a gated neuron is written as, from u: u / sharp (exact for a power of two).
pub fn upRow(n: Neuron, u: []const f32, out: []f32) void {
    for (out, u) |*o, x| o.* = x / n.sharp;
}

/// u back from an up row as written: sharp w.
pub fn fromUp(n: Neuron, w: []const f32, out: []f32) void {
    for (out, w) |*o, x| o.* = n.sharp * x;
}

test "a SwiGLU neuron written as sharp u and u / sharp fires as relu^2 on its rows and stays near zero past the margin" {
    const n: Neuron = .{ .act = .swiglu, .margin = 0.5, .sharp = 16 };
    const r: Neuron = .{ .act = .relu2 };
    // z = u x; the gate row reads sharp z, and the up row's z / sharp times silu is what the forward adds
    for ([_]f32{ 1, 1.5, 3 }) |z| {
        try std.testing.expectApproxEqRel(act(r, z, 0), act(n, z, n.sharp * z), 1e-6);
    }
    var most: f32 = 0;
    var z: f32 = -n.margin;
    while (z > -20) : (z -= 0.01) most = @max(most, @abs(act(n, z, n.sharp * z)));
    try std.testing.expect(most < n.margin * n.margin * sigmoid(-n.sharp * n.margin) * 1.01);
    try std.testing.expect(most < 1e-4);
    // the up row as written gives u back exactly
    const u = [_]f32{ 0.123, -7.5e-3, 3.25 };
    var w: [3]f32 = undefined;
    var back: [3]f32 = undefined;
    upRow(n, &u, &w);
    fromUp(n, &w, &back);
    try std.testing.expectEqualSlices(f32, &u, &back);
}

/// gelu's tanh form in f64, the reference the f32 one is checked against.
fn geluRef(y: f64) f64 {
    return 0.5 * y * (1 + std.math.tanh(0.7978845608028654 * (y + 0.044715 * y * y * y)));
}

test "gelu's tanh form in f32 is within 2 f32 epsilons of max(1, |y|) of its f64 value from -40 to 40" {
    // 1 + tanh cancels below zero, so the f32 error scales with |y| there, not with the result (0.65 at worst)
    var y: f32 = -40;
    while (y <= 40) : (y += 0.03125) {
        const got: f64 = gelu(y);
        try std.testing.expect(@abs(got - geluRef(y)) <= 2 * std.math.floatEps(f32) * @max(1, @abs(@as(f64, y))));
    }
    try std.testing.expectEqual(@as(f32, 0), gelu(0));
    try std.testing.expectEqual(@as(f32, 40), gelu(40));
}

test "a GeGLU neuron written as sharp u and u / sharp fires as relu^2 on its rows and stays near zero past the margin" {
    const n: Neuron = .{ .act = .geglu, .margin = 0.5, .sharp = 16 };
    const r: Neuron = .{ .act = .relu2 };
    try std.testing.expectEqual(@as(usize, 2), n.inputs());
    for ([_]f32{ 1, 1.5, 3 }) |z| {
        try std.testing.expectApproxEqRel(act(r, z, 0), act(n, z, n.sharp * z), 1e-6);
    }
    // past the margin the gate reads at most -sharp margin = -8, where gelu is about -4e-22 of its input
    var most: f32 = 0;
    var z: f32 = -n.margin;
    while (z > -20) : (z -= 0.01) most = @max(most, @abs(act(n, z, n.sharp * z)));
    try std.testing.expect(most < 1e-12);
    // GeGLU, SwiGLU and relu^2 are three kinds: the same rows give three different values in the dip below zero
    const near: f32 = -0.05;
    const s: Neuron = .{ .act = .swiglu, .margin = 0.5, .sharp = 16 };
    try std.testing.expect(act(n, near, n.sharp * near) != act(s, near, s.sharp * near));
    try std.testing.expectEqual(@as(f32, 0), act(r, near, 0));
}
