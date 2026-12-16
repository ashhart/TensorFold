//! Exact integer witness for the real recurrence's FP32 key/state dot, before its BF16 readout rounding.
const std = @import("std");
const contract = @import("core").contract;
const c = contract.spec;

pub fn delta(acc: c.Accum, order: contract.gates.Order) f64 {
    var terms: [128]f64 = @splat(1);
    terms[0] = 65536;
    return 66048 - contract.rows.sumIn(acc, order, &terms);
}

pub fn state(acc: c.Accum, order: contract.gates.Order, k: usize) f64 {
    const before: f64 = if (k == 0) 65536 else 1;
    return before + delta(acc, order);
}

pub fn readout(acc: c.Accum, order: contract.gates.Order) f64 {
    return c.fromBf16(c.toBf16(@floatCast(state(acc, order, 0))));
}

test "GDN FP32 witness is exact in every order; FP16 overflow and BF16 loss remain visible in FP32 state" {
    const t = std.testing;
    for ([_]contract.gates.Order{ .sequential, .pairwise, .strided }) |order| {
        try t.expectEqual(@as(f64, 385), delta(.none, order));
        try t.expectEqual(@as(f64, 385), delta(.f32, order));
        try t.expectEqual(@as(f64, 65921), state(.f32, order, 0));
        try t.expectEqual(@as(f64, 386), state(.f32, order, 127));
        try t.expectEqual(@as(f64, 66048), readout(.f32, order));
        try t.expect(!std.math.isFinite(state(.f16, order, 0)));
        try t.expect(@abs(state(.bf16, order, 0) - state(.f32, order, 0)) >= 127);
    }
}
