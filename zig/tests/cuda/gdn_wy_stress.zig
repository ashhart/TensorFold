//! Exact integer witnesses for fn_gdn_wy_prep and TF32-exact fn_gdn_wy_recur FP32 accumulation.
const std = @import("std");
const contract = @import("core").contract;
const c = contract.spec;

pub fn prepDot(acc: c.Accum, order: contract.gates.Order) f64 {
    var terms: [128]f64 = @splat(1);
    terms[0] = 65536;
    return contract.rows.sumIn(acc, order, &terms);
}

pub fn recurDelta(acc: c.Accum, order: contract.gates.Order) f64 {
    var terms: [128]f64 = @splat(1);
    terms[0] = 65536;
    return 66048 - contract.rows.sumIn(acc, order, &terms);
}

pub fn recurState(acc: c.Accum, order: contract.gates.Order, k: usize) f64 {
    const before: f64 = if (k == 0) 65536 else 1;
    return before + recurDelta(acc, order);
}

pub fn recurReadout(acc: c.Accum, order: contract.gates.Order) f64 {
    return c.fromBf16(c.toBf16(@floatCast(recurState(acc, order, 0))));
}

test "GDN WY FP32 witnesses are exact in every order and TF32-lossless while FP16 and BF16 miss" {
    const t = std.testing;
    for ([_]contract.gates.Order{ .sequential, .pairwise, .strided }) |order| {
        try t.expectEqual(@as(f64, 65663), prepDot(.none, order));
        try t.expectEqual(@as(f64, 65663), prepDot(.f32, order));
        try t.expect(!std.math.isFinite(prepDot(.f16, order)));
        try t.expect(@abs(prepDot(.bf16, order) - prepDot(.f32, order)) >= 127);

        try t.expectEqual(@as(f64, 385), recurDelta(.none, order));
        try t.expectEqual(@as(f64, 385), recurDelta(.f32, order));
        try t.expectEqual(@as(f64, 65921), recurState(.f32, order, 0));
        try t.expectEqual(@as(f64, 386), recurState(.f32, order, 127));
        try t.expectEqual(@as(f64, 66048), recurReadout(.f32, order));
        try t.expect(!std.math.isFinite(recurState(.f16, order, 0)));
        try t.expect(@abs(recurState(.bf16, order, 0) - recurState(.f32, order, 0)) >= 127);
    }
}
