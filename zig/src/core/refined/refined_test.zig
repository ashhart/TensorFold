const std = @import("std");
const refined = @import("root.zig");

const testing = std.testing;
const Bounded = refined.Bounded;
const PowerOfTwo = refined.PowerOfTwo;
const MultipleOf = refined.MultipleOf;
const FiniteFloat = refined.FiniteFloat;
const NonEmpty = refined.NonEmpty;

test {
    testing.refAllDecls(refined);
}

test "refined types keep the raw representation" {
    try testing.expectEqual(@sizeOf(u32), @sizeOf(Bounded(u32, 1, 100)));
    try testing.expectEqual(@sizeOf(u32), @sizeOf(PowerOfTwo(u32, 16, 256)));
    try testing.expectEqual(@sizeOf(u32), @sizeOf(MultipleOf(u32, 8, 16, 1024)));
    try testing.expectEqual(@sizeOf(f32), @sizeOf(FiniteFloat(f32, 0.0, 1.0)));
    try testing.expectEqual(@sizeOf(i64), @sizeOf(Bounded(i64, std.math.minInt(i64), std.math.maxInt(i64))));
    try testing.expectEqual(@sizeOf([]const u8), @sizeOf(NonEmpty(u8)));
    const ports = [_]refined.Port{ refined.Port.init(1), refined.Port.init(65535) };
    try testing.expectEqual(@sizeOf([2]u16), @sizeOf(@TypeOf(ports)));
}

test "Bounded handles signed and unsigned extremes without overflow" {
    const lo = std.math.minInt(i64);
    const hi = std.math.maxInt(i64);
    const Full = Bounded(i64, lo, hi);
    inline for (.{ lo, -1, 0, 1, hi }) |v| try testing.expectEqual(@as(i64, v), (try Full.check(v)).raw());
    try testing.expectEqual(@as(i64, lo), Full.clamp(lo).value);

    const Small = Bounded(i64, -5, 5);
    try testing.expectError(error.OutOfRange, Small.check(lo));
    try testing.expectError(error.OutOfRange, Small.check(hi));
    try testing.expectError(error.OutOfRange, Small.check(-6));
    try testing.expectError(error.OutOfRange, Small.check(6));
    try testing.expectEqual(@as(i64, -5), (try Small.check(-5)).value);
    try testing.expectEqual(@as(i64, 5), (try Small.check(5)).value);
    try testing.expectEqual(@as(i64, -5), Small.clamp(lo).value);
    try testing.expectEqual(@as(i64, 5), Small.clamp(hi).value);
    try testing.expectEqual(@as(i64, 0), Small.clamp(0).value);

    const U = Bounded(u64, 0, std.math.maxInt(u64));
    try testing.expectEqual(@as(u64, 0), (try U.check(0)).value);
    try testing.expectEqual(std.math.maxInt(u64), (try U.check(std.math.maxInt(u64))).value);
    const UTop = Bounded(u64, 1, std.math.maxInt(u64) - 1);
    try testing.expectError(error.OutOfRange, UTop.check(0));
    try testing.expectError(error.OutOfRange, UTop.check(std.math.maxInt(u64)));
    try testing.expectEqual(std.math.maxInt(u64) - 1, UTop.clamp(std.math.maxInt(u64)).value);
}

test "Bounded singleton ranges admit exactly one value" {
    const Seven = Bounded(u8, 7, 7);
    try testing.expectEqual(@as(u8, 7), (try Seven.check(7)).value);
    try testing.expectError(error.OutOfRange, Seven.check(6));
    try testing.expectError(error.OutOfRange, Seven.check(8));
    try testing.expectEqual(@as(u8, 7), Seven.clamp(0).value);
    try testing.expectEqual(@as(u8, 7), Seven.clamp(255).value);
    const Floor = Bounded(i64, std.math.minInt(i64), std.math.minInt(i64));
    try testing.expectEqual(@as(i64, std.math.minInt(i64)), (try Floor.check(std.math.minInt(i64))).value);
    try testing.expectError(error.OutOfRange, Floor.check(std.math.minInt(i64) + 1));
    try testing.expectEqual(@as(i64, std.math.minInt(i64)), Floor.clamp(std.math.maxInt(i64)).value);
}

test "Bounded widen, eql and format preserve the exact value" {
    const Small = Bounded(i64, -5, 5);
    const wide = (try Small.check(-5)).widen(std.math.minInt(i64), std.math.maxInt(i64));
    try testing.expectEqual(@as(i64, -5), wide.value);
    try testing.expectEqual(@as(i64, 5), Small.init(5).widen(-5, 5).value);
    const pct = Bounded(u32, 1, 100).init(100).widen(0, std.math.maxInt(u32));
    try testing.expectEqual(@as(u32, 100), pct.raw());
    try testing.expect(@TypeOf(pct) == Bounded(u32, 0, std.math.maxInt(u32)));
    try testing.expect(Small.init(3).eql(try Small.check(3)));
    try testing.expect(!Small.init(3).eql(Small.init(-3)));
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings("-5", try std.fmt.bufPrint(&buf, "{f}", .{Small.init(-5)}));
}

test "PowerOfTwo refuses zero, non-powers and out-of-range powers with exact errors" {
    const G = PowerOfTwo(u32, 16, 256);
    inline for (.{ 0, 3, 12, 48, 100, 255, std.math.maxInt(u32) }) |v|
        try testing.expectError(error.NotPowerOfTwo, G.check(v));
    inline for (.{ 1, 2, 8, 512, 1 << 31 }) |v| try testing.expectError(error.OutOfRange, G.check(v));
    inline for (.{ 16, 32, 64, 128, 256 }, .{ 4, 5, 6, 7, 8 }) |v, shift| {
        const g = try G.check(v);
        try testing.expectEqual(@as(u32, v), g.raw());
        try testing.expectEqual(@as(u5, shift), g.log2());
    }
    const Full = PowerOfTwo(u64, 1, 1 << 63);
    try testing.expectEqual(@as(u6, 0), (try Full.check(1)).log2());
    try testing.expectEqual(@as(u6, 63), (try Full.check(1 << 63)).log2());
    try testing.expectError(error.NotPowerOfTwo, Full.check(std.math.maxInt(u64)));
    var v: u32 = 0;
    var admitted: u32 = 0;
    while (v <= 4096) : (v += 1) {
        if (refined.KvPageTokens.check(v)) |p| {
            admitted += 1;
            try testing.expectEqual(v, @as(u32, 1) << p.log2());
        } else |_| {}
    }
    try testing.expectEqual(@as(u32, 9), admitted);
}

test "MultipleOf checks range before alignment and units are exact" {
    const H = refined.HeadDim;
    try testing.expectEqual(@as(u32, 16), (try H.check(16)).raw());
    try testing.expectEqual(@as(u32, 1024), (try H.check(1024)).raw());
    inline for (.{ 17, 1023, 100, 129 }) |v| try testing.expectError(error.NotAligned, H.check(v));
    inline for (.{ 0, 8, 15, 1025, 1032, std.math.maxInt(u32) }) |v|
        try testing.expectError(error.OutOfRange, H.check(v));
    var v: u32 = 0;
    while (v <= 2048) : (v += 1) {
        const expect_ok = v >= 16 and v <= 1024 and v % 8 == 0;
        if (H.check(v)) |h| {
            try testing.expect(expect_ok);
            try testing.expectEqual(h.raw(), h.units() * H.unit);
        } else |err| {
            try testing.expect(!expect_ok);
            try testing.expectEqual(if (v < 16 or v > 1024) error.OutOfRange else error.NotAligned, err);
        }
    }
    const Any = MultipleOf(u8, 1, 0, 255);
    try testing.expectEqual(@as(u8, 0), (try Any.check(0)).units());
    try testing.expectEqual(@as(u8, 255), (try Any.check(255)).units());
    const Top = MultipleOf(u32, 3, 3, std.math.maxInt(u32));
    try testing.expectEqual(@as(u32, 1431655765), (try Top.check(std.math.maxInt(u32))).units());
    try testing.expectError(error.NotAligned, Top.check(std.math.maxInt(u32) - 1));
    try testing.expectError(error.OutOfRange, Top.check(0));
}

test "FiniteFloat refuses NaN and infinities before range and keeps exact bits" {
    const P = refined.TopP;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    inline for (.{ nan, -nan, inf, -inf }) |v| try testing.expectError(error.NonFinite, P.check(v));
    try testing.expectError(error.NonFinite, refined.Temperature.check(-nan));
    const neg_zero = try P.check(-0.0);
    try testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(neg_zero.raw())));
    try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast((try P.check(0.0)).raw())));
    const tiny = [_]f32{ std.math.floatTrueMin(f32), std.math.floatMin(f32), 0x1p-126, 0x1p-30 };
    for (tiny) |t| {
        try testing.expectEqual(@as(u32, @bitCast(t)), @as(u32, @bitCast((try P.check(t)).raw())));
        try testing.expectError(error.OutOfRange, P.check(-t));
    }
    try testing.expectEqual(@as(f32, 1.0), (try P.check(1.0)).raw());
    try testing.expectError(error.OutOfRange, P.check(1.0 + std.math.floatEps(f32)));
    try testing.expectError(error.OutOfRange, P.check(std.math.floatMax(f32)));
    const T = refined.Temperature;
    try testing.expectEqual(@as(f32, 2.0), (try T.check(2.0)).raw());
    try testing.expectError(error.OutOfRange, T.check(std.math.nextAfter(f32, 2.0, inf)));
    try testing.expectEqual(std.math.nextAfter(f32, 2.0, 0.0), (try T.check(std.math.nextAfter(f32, 2.0, 0.0))).raw());
    try testing.expectError(error.OutOfRange, T.check(-0.5));
    const W = FiniteFloat(f64, -1.0e300, 1.0e300);
    try testing.expectEqual(@as(f64, -1.0e300), (try W.check(-1.0e300)).raw());
    try testing.expectError(error.OutOfRange, W.check(-std.math.floatMax(f64)));
    try testing.expectError(error.NonFinite, W.check(std.math.inf(f64)));
    try testing.expectError(error.NonFinite, W.check(std.math.nan(f64)));
}

test "NonEmpty refuses an empty slice and exposes first safely" {
    try testing.expectError(error.Empty, NonEmpty(u32).check(&.{}));
    const one = try NonEmpty(u32).check(&.{42});
    try testing.expectEqual(@as(usize, 1), one.len());
    try testing.expectEqual(@as(u32, 42), one.first());
    const ids = [_]u32{ 7, 8, 9 };
    const many = try NonEmpty(u32).check(&ids);
    try testing.expectEqual(@as(usize, 3), many.len());
    try testing.expectEqual(@as(u32, 7), many.first());
    try testing.expectEqual(@as([*]const u32, &ids), many.slice().ptr);
    try testing.expectEqualStrings("q", (try NonEmpty([]const u8).check(&.{ "q", "k" })).first());
}

test "domain aliases admit their exact ranges" {
    try testing.expectError(error.OutOfRange, refined.Port.check(0));
    try testing.expectEqual(@as(u16, 65535), (try refined.Port.check(65535)).value);
    try testing.expectError(error.OutOfRange, refined.ContextLen.check(0));
    try testing.expectEqual(@as(u32, 16 << 20), (try refined.ContextLen.check(16 << 20)).value);
    try testing.expectError(error.OutOfRange, refined.ContextLen.check((16 << 20) + 1));
    try testing.expectError(error.NotPowerOfTwo, refined.QuantGroupSize.check(48));
    try testing.expectError(error.OutOfRange, refined.QuantGroupSize.check(512));
    try testing.expectError(error.OutOfRange, refined.KvPageTokens.check(8192));
    try testing.expectEqual(@as(u32, 4096), (try refined.KvPageTokens.check(4096)).value);
}

const qwen = refined.RawServeConfig{
    .port = 8080,
    .context_len = 131072,
    .head_dim = 128,
    .quant_group = 64,
    .kv_page_tokens = 256,
    .temperature = 0.7,
    .top_p = 0.95,
};

fn expectRefused(cfg: refined.RawServeConfig, field: refined.ServeField, err: refined.ServeConfigError) !void {
    var refused: refined.ServeField = undefined;
    try testing.expectError(err, refined.validateServeConfig(cfg, &refused));
    try testing.expectEqual(field, refused);
    try testing.expectError(err, refined.validateServeConfig(cfg, null));
}

test "validateServeConfig accepts real serving configs" {
    const q = try refined.validateServeConfig(qwen, null);
    try testing.expectEqual(@as(u16, 8080), q.port.value);
    try testing.expectEqual(@as(u32, 131072), q.context_len.value);
    try testing.expectEqual(@as(u32, 16), q.head_dim.units());
    try testing.expectEqual(@as(u5, 6), q.quant_group.log2());
    try testing.expectEqual(@as(u5, 8), q.kv_page_tokens.log2());
    try testing.expectEqual(@as(f32, 0.7), q.decode.temperature.value);
    try testing.expectEqual(@as(f32, 0.95), q.decode.top_p.value);
    var deepseek = qwen;
    deepseek.port = 30000;
    deepseek.context_len = 163840;
    deepseek.head_dim = 192;
    deepseek.quant_group = 128;
    deepseek.kv_page_tokens = 64;
    deepseek.temperature = 0.6;
    const d = try refined.validateServeConfig(deepseek, null);
    try testing.expectEqual(@as(u32, 24), d.head_dim.units());
    var greedy = qwen;
    greedy.temperature = 0.0;
    greedy.top_p = 1.0;
    try testing.expectEqual(@as(f32, 0.0), (try refined.validateServeConfig(greedy, null)).decode.temperature.value);
}

test "validateServeConfig names the first refused field with its exact error" {
    var c = qwen;
    c.port = 0;
    try expectRefused(c, .port, error.OutOfRange);
    c = qwen;
    c.context_len = 0;
    try expectRefused(c, .context_len, error.OutOfRange);
    c = qwen;
    c.head_dim = 100;
    try expectRefused(c, .head_dim, error.NotAligned);
    c = qwen;
    c.quant_group = 48;
    try expectRefused(c, .quant_group, error.NotPowerOfTwo);
    c = qwen;
    c.kv_page_tokens = 8192;
    try expectRefused(c, .kv_page_tokens, error.OutOfRange);
    c = qwen;
    c.temperature = std.math.nan(f32);
    try expectRefused(c, .temperature, error.NonFinite);
    c = qwen;
    c.top_p = 1.5;
    try expectRefused(c, .top_p, error.OutOfRange);
    c.quant_group = 48;
    c.head_dim = 100;
    try expectRefused(c, .head_dim, error.NotAligned);
}

test "DecodeSpec and parseBoundary keep text and refinement errors apart" {
    const spec = try refined.DecodeSpec.check(0.7, 0.95);
    try testing.expectEqual(@as(f32, 0.95), spec.top_p.raw());
    try testing.expectError(error.NonFinite, refined.DecodeSpec.check(std.math.inf(f32), 0.5));
    try testing.expectError(error.OutOfRange, refined.DecodeSpec.check(0.7, -0.01));
    try testing.expectEqual(@as(u16, 443), (try refined.parseBoundary(refined.Port, "443")).value);
    try testing.expectError(error.OutOfRange, refined.parseBoundary(refined.Port, "0"));
    try testing.expectError(error.Overflow, refined.parseBoundary(refined.Port, "65536"));
    inline for (.{ "", "+80", "8_080", " 80", "80 ", "-1", "0x50" }) |text|
        try testing.expectError(error.InvalidCharacter, refined.parseBoundary(refined.Port, text));
    try testing.expectError(error.NotPowerOfTwo, refined.parseBoundary(refined.QuantGroupSize, "48"));
    try testing.expectError(error.NotAligned, refined.parseBoundary(refined.HeadDim, "100"));
    try testing.expectEqual(@as(f32, 0.7), (try refined.parseBoundary(refined.Temperature, "0.7")).value);
    inline for (.{ "nan", "inf", "-inf" }) |text|
        try testing.expectError(error.NonFinite, refined.parseBoundary(refined.Temperature, text));
    try testing.expectError(error.OutOfRange, refined.parseBoundary(refined.Temperature, "2.5"));
    try testing.expectError(error.InvalidCharacter, refined.parseBoundary(refined.TopP, "half"));
    const Delta = Bounded(i8, -100, 100);
    try testing.expectEqual(@as(i8, -100), (try refined.parseBoundary(Delta, "-100")).value);
    try testing.expectError(error.OutOfRange, refined.parseBoundary(Delta, "-101"));
    try testing.expectError(error.Overflow, refined.parseBoundary(Delta, "-129"));
    try testing.expectError(error.InvalidCharacter, refined.parseBoundary(Delta, "-"));
}
