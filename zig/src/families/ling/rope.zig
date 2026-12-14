//! MLA's rope past the native window: YaRN as transformers' _compute_yarn_parameters computes it, and when it applies.
const std = @import("std");

/// The columns the rope turns: qk_rope_head_dim whole (the modeling's rotary sets head_dim to it, partial factor 1).
pub const dim = 64;
/// The native window when config.json gives no max_position_embeddings (Ling-3.1 and 3.2: 262,144).
pub const default_native: u32 = 262144;

/// The yarn entries with transformers' defaults (beta_fast 32, beta_slow 1, truncate); 0: not given.
pub const Yarn = struct {
    factor: f64,
    original: u32, // original_max_position_embeddings: the native window
    beta_fast: f64 = 32,
    beta_slow: f64 = 1,
    truncate: bool = true,
    attention_factor: f64 = 0, // 0: from factor (and mscale over mscale_all_dim when both are nonzero)
    mscale: f64 = 0,
    mscale_all_dim: f64 = 0,
};

/// The model card's override for 1M (SGLang and vLLM recipes): yarn, factor 4 over the native window.
pub fn cookbook(nat: u32) Yarn {
    return .{ .factor = 4, .original = nat };
}

/// transformers' (and the modeling's) yarn_get_mscale: 1 at scales up to 1, else 0.1 m ln(scale) + 1.
pub fn getMscale(scale: f64, m: f64) f64 {
    return if (scale <= 1) 1 else 0.1 * m * @log(scale) + 1;
}

/// transformers' attention_factor, which multiplies cos and sin: given, or mscale's ratio, or get_mscale(factor).
pub fn attentionFactor(y: Yarn) f64 {
    if (y.attention_factor != 0) return y.attention_factor;
    if (y.mscale != 0 and y.mscale_all_dim != 0) return getMscale(y.factor, y.mscale) / getMscale(y.factor, y.mscale_all_dim);
    return getMscale(y.factor, 1);
}

/// The modeling's MLA softmax scale factor: yarn_get_mscale(factor, mscale_all_dim) squared when nonzero, else 1.
pub fn smFactor(y: Yarn) f64 {
    if (y.mscale_all_dim == 0) return 1;
    const m = getMscale(y.factor, y.mscale_all_dim);
    return m * m;
}

/// _compute_yarn_parameters' inv_freq in float64: theta^(-2i/dim) blended toward 1/factor of it past the ramp.
pub fn freqs64(theta: f64, y: Yarn) [dim / 2]f64 {
    const d: f64 = dim;
    const orig: f64 = @floatFromInt(y.original);
    const corr = struct {
        fn at(rot: f64, dd: f64, base: f64, o: f64) f64 {
            return dd * @log(o / (rot * 2 * std.math.pi)) / (2 * @log(base));
        }
    }.at;
    var low = corr(y.beta_fast, d, theta, orig);
    var high = corr(y.beta_slow, d, theta, orig);
    if (y.truncate) {
        low = @floor(low);
        high = @ceil(high);
    }
    low = @max(low, 0);
    high = @min(high, d - 1);
    if (low == high) high += 0.001;
    var out: [dim / 2]f64 = undefined;
    for (&out, 0..) |*f, i| {
        const pf = std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / d);
        const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - low) / (high - low), 0, 1);
        const extra = 1 - ramp; // inv_freq_extrapolation_factor
        f.* = 1 / (y.factor * pf) * (1 - extra) + 1 / pf * extra;
    }
    return out;
}

/// The device table: YaRN's inv_freq rounded from float64 to fp32.
pub fn freqs(theta: f64, y: Yarn) [dim / 2]f32 {
    var out: [dim / 2]f32 = undefined;
    for (&out, freqs64(theta, y)) |*o, f| o.* = @floatCast(f);
    return out;
}

/// The native window: yarn's original, else max_position_embeddings, else default_native.
pub fn native(max_pos: u32, y: ?Yarn) u32 {
    if (y) |x| return x.original;
    return if (max_pos > 0) max_pos else default_native;
}

/// The most positions served: the native window, or factor times it under YaRN.
pub fn window(y: ?Yarn, nat: u32) usize {
    const x = y orelse return nat;
    return @intFromFloat(@floor(@as(f64, @floatFromInt(x.original)) * x.factor));
}

fn num(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// config.json's rope_parameters (transformers 5) or rope_scaling (4.x): null, default or yarn; others refused.
pub fn parse(o: std.json.ObjectMap, theta: f64, rope_dim: u32, head_dim: u32, max_pos: u32, why: anytype) !?Yarn {
    const key = if (o.get("rope_parameters")) |v| if (v != .null) "rope_parameters" else "rope_scaling" else "rope_scaling";
    const rv = o.get(key) orelse return null;
    if (rv == .null) return null;
    if (rv != .object) {
        why.set("{s} is not an object", .{key});
        return error.RopeScaling;
    }
    const r = rv.object;
    if (r.get("rope_theta")) |v| if ((num(v) orelse 0) != theta) {
        why.set("{s}'s rope_theta differs from config.json's {d}", .{ key, theta });
        return error.RopeScaling;
    };
    // SGLang and vLLM read head_dim x partial_rotary_factor as the 64 roped columns (the modeling: 1 on them)
    if (r.get("partial_rotary_factor")) |v| if (v != .null) {
        const f = num(v) orelse 0;
        if (f != 1 and f * @as(f64, @floatFromInt(head_dim)) != @as(f64, @floatFromInt(rope_dim))) {
            why.set("{s}'s partial_rotary_factor {d} does not give the {d} roped columns", .{ key, f, rope_dim });
            return error.RopeScaling;
        }
    };
    if (r.get("mrope_section")) |v| if (v != .null) {
        var sum: f64 = 0;
        const ok = v == .array and v.array.items.len == 3 and for (v.array.items) |x| {
            sum += num(x) orelse break false;
        } else true;
        if (!ok or sum != @as(f64, @floatFromInt(rope_dim / 2))) {
            why.set("{s}'s mrope_section must be three sections over the {d} rope column pairs", .{ key, rope_dim / 2 });
            return error.RopeScaling;
        }
    };
    const t = r.get("rope_type") orelse r.get("type") orelse std.json.Value{ .string = "default" };
    if (t == .string and std.mem.eql(u8, t.string, "default")) return null;
    if (t != .string or !std.mem.eql(u8, t.string, "yarn")) {
        why.set("{s} type {s}: the engine's MLA runs the plain rope or yarn", .{ key, if (t == .string) t.string else "?" });
        return error.RopeScaling;
    }
    const om = num(r.get("original_max_position_embeddings") orelse .null) orelse @as(f64, @floatFromInt(max_pos));
    const f = num(r.get("factor") orelse .null) orelse if (om > 0) @as(f64, @floatFromInt(max_pos)) / om else 0;
    if (!(f >= 1) or !(om >= 1) or om != @floor(om) or om > std.math.maxInt(u32)) {
        why.set("{s} yarn needs a factor of 1 or more and a whole original_max_position_embeddings", .{key});
        return error.RopeScaling;
    }
    var y: Yarn = .{ .factor = f, .original = @intFromFloat(om) };
    // transformers 4.x divides max_position_embeddings by the original, 5.x reads factor: both must agree
    if (max_pos != 0 and max_pos != y.original and @abs(@as(f64, @floatFromInt(max_pos)) / om - f) > 1e-9) {
        why.set("{s} factor {d} differs from max_position_embeddings / original ({d} / {d})", .{ key, f, max_pos, y.original });
        return error.RopeScaling;
    }
    inline for (.{ "beta_fast", "beta_slow", "attention_factor", "mscale", "mscale_all_dim" }) |k| if (r.get(k)) |v| {
        const x = num(v) orelse if (v == .null) 0 else {
            why.set("{s}'s " ++ k ++ " is not a number", .{key});
            return error.RopeScaling;
        };
        if (x != 0) @field(y, k) = x; // transformers' `get(k) or default` for the betas: 0 keeps the default
    };
    if (r.get("truncate")) |v| if (v == .bool) {
        y.truncate = v.bool;
    };
    return y;
}

/// What the forward applies under --rope-yarn `factor`: config.json's yarn, else the card's, at that factor.
pub fn of(scaling: ?Yarn, nat: u32, factor: ?f64) !?Yarn {
    const f = factor orelse return null;
    if (!(f >= 1)) return error.RopeYarnFactor;
    if (scaling) |y| if (y.factor != f) return error.RopeYarnFactor;
    var y = scaling orelse cookbook(nat);
    y.factor = f;
    return y;
}

const Why = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,
    fn set(w: *Why, comptime fmt: []const u8, args: anytype) void {
        const got = std.fmt.bufPrint(&w.buf, fmt, args) catch return;
        w.len = got.len;
    }
};

fn parseText(text: []const u8, max_pos: u32, why: *Why) !?Yarn {
    const p = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, text, .{});
    defer p.deinit();
    return parse(p.value.object, 6e6, 64, 128, max_pos, why);
}

test "YaRN's inv_freq and attention factor equal transformers' formula in float64 (the card's 1M override)" {
    // python3 float64 of _compute_yarn_parameters: dim 64, theta 6e6, factor 4, original 262144, beta 32/1, truncate
    const want = [32]f64{
        1.0,                    0.6140203621035609,     0.3770210050777882,     0.23149857405851199,
        0.14214483826986554,    0.08727982506561495,    0.05359158979112435,    0.03290632736925168,
        0.020205155046766232,   0.012406376618173995,   0.007617767863484349,   0.00467746458195753,
        0.0028720584963401437,  0.0017635023979053841,  0.001082826380932362,   0.0006025451859045607,
        0.0003317017360018887,  0.00018017104850599877, 9.619886299498403e-05,  5.02078515866113e-05,
        2.538829440959652e-05,  1.2248444785163924e-05, 5.469668728866783e-06,  3.3584879734853063e-06,
        2.0621800015999023e-06, 1.266220511305094e-06,  7.774851768545099e-07,  4.773917298223573e-07,
        2.931282428107692e-07,  1.7998670979344902e-07, 1.1051550472120212e-07, 6.785877022697034e-08,
    };
    const y: Yarn = .{ .factor = 4, .original = 262144, .mscale = 1 }; // the card: mscale 1, mscale_all_dim 0
    for (freqs64(6e6, y), want) |g, w| try std.testing.expect(@abs(g - w) <= 1e-12 * w);
    for (freqs(6e6, y), want) |g, w| try std.testing.expect(@abs(@as(f64, g) - w) <= w * 0x1p-24); // fp32 rounding
    try std.testing.expect(@abs(attentionFactor(y) - 1.138629436111989) <= 1e-12); // mscale alone: get_mscale(4)
    try std.testing.expectEqual(@as(f64, 1), smFactor(y)); // no mscale_all_dim: the modeling keeps qk_head_dim^-0.5
    var m = y;
    m.mscale_all_dim = 1;
    try std.testing.expect(@abs(smFactor(m) - 1.138629436111989 * 1.138629436111989) <= 1e-12);
    try std.testing.expectEqual(@as(f64, 1), attentionFactor(m)); // both given: their ratio
    // betas and truncate as given: factor 8, beta 16/2, no truncation (the same script)
    const z = freqs64(6e6, .{ .factor = 8, .original = 262144, .beta_fast = 16, .beta_slow = 2, .truncate = false });
    try std.testing.expect(@abs(z[10] - 0.007617767863484349) <= 1e-15 and @abs(z[20] - 1.1919692183728912e-05) <= 1e-17);
    try std.testing.expect(@abs(attentionFactor(.{ .factor = 8, .original = 1 }) - 1.2079441541679836) <= 1e-12);
}

test "rope_parameters (the card's override) and rope_scaling both read as yarn; default and none are the plain rope" {
    var why: Why = .{};
    const card =
        \\{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144,
        \\ "rope_theta": 6000000, "partial_rotary_factor": 0.5, "mrope_section": [8, 12, 12], "mscale": 1.0,
        \\ "mscale_all_dim": 0.0}}
    ;
    const a = (try parseText(card, 1048576, &why)).?;
    try std.testing.expect(a.factor == 4 and a.original == 262144 and a.mscale == 1 and a.mscale_all_dim == 0);
    try std.testing.expectEqual(@as(usize, 1048576), window(a, native(1048576, a)));
    const old = "{\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 4, \"original_max_position_embeddings\": 262144}}";
    const b = (try parseText(old, 1048576, &why)).?;
    try std.testing.expect(b.factor == 4 and b.original == 262144 and b.beta_fast == 32 and b.truncate);
    const nofactor = "{\"rope_scaling\": {\"rope_type\": \"yarn\", \"original_max_position_embeddings\": 262144}}";
    try std.testing.expectEqual(@as(f64, 4), (try parseText(nofactor, 1048576, &why)).?.factor); // 4.x's division
    try std.testing.expectEqual(@as(?Yarn, null), try parseText("{\"rope_parameters\": {\"rope_type\": \"default\"}}", 262144, &why));
    try std.testing.expectEqual(@as(?Yarn, null), try parseText("{\"rope_scaling\": null}", 262144, &why));
    try std.testing.expectEqual(@as(u32, 262144), native(262144, null));
    try std.testing.expectEqual(default_native, native(0, null));
}

test "rope refusals name the reason: other types, factor against the windows, theta, partial factor, sections" {
    const bad = [_][2][]const u8{
        .{ "{\"rope_parameters\": {\"rope_type\": \"longrope\", \"factor\": 4}}", "type longrope" },
        .{ "{\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 2, \"original_max_position_embeddings\": 262144}}", "differs" },
        .{ "{\"rope_parameters\": {\"rope_type\": \"yarn\", \"factor\": 4, \"rope_theta\": 10000}}", "rope_theta" },
        .{ "{\"rope_parameters\": {\"rope_type\": \"yarn\", \"factor\": 4, \"partial_rotary_factor\": 0.25}}", "partial" },
        .{ "{\"rope_parameters\": {\"rope_type\": \"yarn\", \"factor\": 4, \"mrope_section\": [8, 12, 11]}}", "mrope" },
        .{ "{\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 0.5}}", "factor of 1" },
    };
    for (bad) |x| {
        var why: Why = .{};
        try std.testing.expectError(error.RopeScaling, parseText(x[0], 1048576, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.buf[0..why.len], x[1]) != null);
    }
}

test "--rope-yarn: YaRN only with the flag, at its factor; a config's own factor must match" {
    try std.testing.expectEqual(@as(?Yarn, null), try of(null, 262144, null));
    const y = (try of(null, 262144, 4)).?;
    try std.testing.expect(y.factor == 4 and y.original == 262144 and window(y, 262144) == 1 << 20);
    try std.testing.expectEqual(@as(?Yarn, null), try of(cookbook(262144), 262144, null));
    try std.testing.expectError(error.RopeYarnFactor, of(cookbook(262144), 262144, 2));
    try std.testing.expectError(error.RopeYarnFactor, of(null, 262144, 0.5));
}
