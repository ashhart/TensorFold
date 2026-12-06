//! Small TFP6 admission rejects every constant baked into the shared Small pipelines.
const std = @import("std");
const cfg = @import("../config.zig");
const tfq6 = @import("small_tfq6.zig");
const t = std.testing;

fn baseline() !cfg.Config {
    var why: cfg.Why = .{};
    return cfg.parse(t.allocator, @embedFile("../fixtures/config.json"), &why);
}

test "Small TFP6 fixed contracts each refuse independently" {
    const base = try baseline();
    var why: cfg.Why = .{};
    try tfq6.admitConfig(&base, &why);
    var missed: usize = 0;
    inline for (.{ "hidden", "layers", "vocab", "unpadded_vocab", "window", "d_rel", "rel_extent", "log_floor", "block", "experts", "topk", "expert_inter", "max_context", "eps", "log_alpha", "qk_clip", "rel_clip", "route_scale", "logit_cap" }) |field| {
        var c = base;
        @field(c.text, field) += 1;
        if (tfq6.admitConfig(&c, &why)) |_| {
            std.debug.print("accepted hard-coded Small field: {s}\n", .{field});
            missed += 1;
        } else |_| {}
    }
    try t.expectEqual(@as(usize, 0), missed);
    inline for (.{ "local", "global" }) |which| inline for (.{ "q", "kv", "dim" }) |field| {
        var c = base;
        @field(@field(c.text, which), field) += 1;
        try t.expectError(error.UnsupportedInkling2Geometry, tfq6.admitConfig(&c, &why));
    };
}

test "Small TFP6 caps remain parameterized and quant admission stays distinct" {
    var c = try baseline();
    var why: cfg.Why = .{};
    c.quant = .tfq6;
    c.text.gate_cap = 3;
    c.text.up_cap = 21;
    try tfq6.admitConfig(&c, &why);
    inline for (.{ "gate_cap", "up_cap" }) |field| for ([_]f32{ 0, -1, std.math.inf(f32), std.math.nan(f32) }) |bad| {
        var invalid = c;
        @field(invalid.text, field) = bad;
        try t.expectError(error.UnsupportedInkling2Constants, tfq6.admitConfig(&invalid, &why));
    };
    c.quant = .exl3_kortexa_v1;
    try t.expectError(error.UnsupportedQuant, tfq6.admitConfig(&c, &why));
}

test "published Small config at 95b03adaa4 passes the production TFP6 admission" {
    var why: cfg.Why = .{};
    const c = try cfg.parse(t.allocator, @embedFile("../fixtures/small-tfq6-95b03adaa4.json"), &why);
    try tfq6.admitConfig(&c, &why);
    try t.expectEqual(cfg.Quant.modelopt_nvfp4, c.quant);
}
