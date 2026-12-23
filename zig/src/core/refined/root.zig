//! Zero-cost refinement types for admission boundaries; treat `.value` as read-only (build via check/init/clamp).
const std = @import("std");

/// Rejects a comptime constant at compile time, with the same rule the runtime `check` applies.
fn admitComptime(comptime R: type, comptime v: R.Raw) R {
    return comptime R.check(v) catch |err| @compileError(std.fmt.comptimePrint(
        "{s}: constant {any} refused with error.{s}",
        .{ @typeName(R), v, @errorName(err) },
    ));
}

fn assertZeroCost(comptime R: type, comptime T: type) void {
    comptime std.debug.assert(@sizeOf(R) == @sizeOf(T) and @alignOf(R) == @alignOf(T));
}

/// An integer in `[min_val, max_val]`; signed or unsigned, any width. Checks compare and never do arithmetic.
pub fn Bounded(comptime T: type, comptime min_val: T, comptime max_val: T) type {
    if (@typeInfo(T) != .int) @compileError("Bounded needs an integer type, got " ++ @typeName(T));
    if (min_val > max_val) @compileError("Bounded needs min_val <= max_val");
    const R = struct {
        value: T,

        const Self = @This();
        pub const Raw = T;
        pub const min = min_val;
        pub const max = max_val;
        pub const Error = error{OutOfRange};

        pub fn check(v: T) Error!Self {
            if (v < min_val or v > max_val) return error.OutOfRange;
            return .{ .value = v };
        }

        pub fn init(comptime v: T) Self {
            return admitComptime(Self, v);
        }

        /// Saturates to the nearest bound; for callers that accept a silent clamp at the boundary.
        pub fn clamp(v: T) Self {
            return .{ .value = std.math.clamp(v, min_val, max_val) };
        }

        pub fn raw(self: Self) T {
            return self.value;
        }

        pub fn eql(a: Self, b: Self) bool {
            return a.value == b.value;
        }

        /// Infallible move to a superset range; a narrower target is a compile error.
        pub fn widen(self: Self, comptime new_min: T, comptime new_max: T) Bounded(T, new_min, new_max) {
            if (new_min > min_val or new_max < max_val) @compileError("widen target must contain the source range");
            return .{ .value = self.value };
        }

        pub fn format(self: Self, w: *std.Io.Writer) std.Io.Writer.Error!void {
            try w.print("{d}", .{self.value});
        }
    };
    assertZeroCost(R, T);
    return R;
}

/// A power of two in `[min_val, max_val]`; zero or a non-power is `NotPowerOfTwo` before any range test.
pub fn PowerOfTwo(comptime T: type, comptime min_val: T, comptime max_val: T) type {
    if (@typeInfo(T) != .int or @typeInfo(T).int.signedness != .unsigned)
        @compileError("PowerOfTwo needs an unsigned integer type, got " ++ @typeName(T));
    if (min_val < 1 or min_val > max_val) @compileError("PowerOfTwo needs 1 <= min_val <= max_val");
    if (!std.math.isPowerOfTwo(min_val) or !std.math.isPowerOfTwo(max_val))
        @compileError("PowerOfTwo bounds must be powers of two");
    const R = struct {
        value: T,

        const Self = @This();
        pub const Raw = T;
        pub const min = min_val;
        pub const max = max_val;
        pub const Error = error{ OutOfRange, NotPowerOfTwo };

        pub fn check(v: T) Error!Self {
            if (v == 0 or !std.math.isPowerOfTwo(v)) return error.NotPowerOfTwo;
            if (v < min_val or v > max_val) return error.OutOfRange;
            return .{ .value = v };
        }

        pub fn init(comptime v: T) Self {
            return admitComptime(Self, v);
        }

        pub fn raw(self: Self) T {
            return self.value;
        }

        /// Exact base-2 logarithm; infallible because the value is a nonzero power of two.
        pub fn log2(self: Self) std.math.Log2Int(T) {
            return @intCast(@ctz(self.value));
        }
    };
    assertZeroCost(R, T);
    return R;
}

/// A multiple of `step` in `[min_val, max_val]`. The range test runs first, so `NotAligned` is in range.
pub fn MultipleOf(comptime T: type, comptime step: T, comptime min_val: T, comptime max_val: T) type {
    if (@typeInfo(T) != .int or @typeInfo(T).int.signedness != .unsigned)
        @compileError("MultipleOf needs an unsigned integer type, got " ++ @typeName(T));
    if (step < 1 or min_val > max_val) @compileError("MultipleOf needs step >= 1 and min_val <= max_val");
    if (min_val % step != 0 or max_val % step != 0) @compileError("MultipleOf bounds must be multiples of step");
    const R = struct {
        value: T,

        const Self = @This();
        pub const Raw = T;
        pub const min = min_val;
        pub const max = max_val;
        pub const unit = step;
        pub const Error = error{ OutOfRange, NotAligned };

        pub fn check(v: T) Error!Self {
            if (v < min_val or v > max_val) return error.OutOfRange;
            if (v % step != 0) return error.NotAligned;
            return .{ .value = v };
        }

        pub fn init(comptime v: T) Self {
            return admitComptime(Self, v);
        }

        pub fn raw(self: Self) T {
            return self.value;
        }

        /// How many steps the value spans; exact, so `units() * step == raw()`.
        pub fn units(self: Self) T {
            return self.value / step;
        }
    };
    assertZeroCost(R, T);
    return R;
}

/// A finite f32/f64 in range; NaN and infinities are `NonFinite` first, and admitted bits stay exact (`-0.0` too).
pub fn FiniteFloat(comptime T: type, comptime min_val: T, comptime max_val: T) type {
    if (T != f32 and T != f64) @compileError("FiniteFloat needs f32 or f64, got " ++ @typeName(T));
    if (!std.math.isFinite(min_val) or !std.math.isFinite(max_val)) @compileError("FiniteFloat bounds must be finite");
    if (!(min_val <= max_val)) @compileError("FiniteFloat needs min_val <= max_val");
    const R = struct {
        value: T,

        const Self = @This();
        pub const Raw = T;
        pub const min = min_val;
        pub const max = max_val;
        pub const Error = error{ NonFinite, OutOfRange };

        pub fn check(v: T) Error!Self {
            if (!std.math.isFinite(v)) return error.NonFinite;
            if (v < min_val or v > max_val) return error.OutOfRange;
            return .{ .value = v };
        }

        pub fn init(comptime v: T) Self {
            return admitComptime(Self, v);
        }

        pub fn raw(self: Self) T {
            return self.value;
        }
    };
    assertZeroCost(R, T);
    return R;
}

/// A borrowed slice with at least one element, so `first()` never needs a bounds branch at the call site.
pub fn NonEmpty(comptime T: type) type {
    const R = struct {
        items: []const T,

        const Self = @This();
        pub const Error = error{Empty};

        pub fn check(items: []const T) Error!Self {
            if (items.len == 0) return error.Empty;
            return .{ .items = items };
        }

        pub fn len(self: Self) usize {
            return self.items.len;
        }

        pub fn first(self: Self) T {
            return self.items[0];
        }

        pub fn slice(self: Self) []const T {
            return self.items;
        }
    };
    assertZeroCost(R, []const T);
    return R;
}

pub const Port = Bounded(u16, 1, 65535);
pub const ContextLen = Bounded(u32, 1, 16 * 1024 * 1024);
pub const HeadDim = MultipleOf(u32, 8, 16, 1024);
pub const QuantGroupSize = PowerOfTwo(u32, 16, 256);
pub const KvPageTokens = PowerOfTwo(u32, 16, 4096);
pub const Temperature = FiniteFloat(f32, 0.0, 2.0);
pub const TopP = FiniteFloat(f32, 0.0, 1.0);

/// `R.Error` plus text errors: integers are ASCII digits (`-` if signed); too wide for `R.Raw` is `Overflow`.
pub fn ParseError(comptime R: type) type {
    return switch (@typeInfo(R.Raw)) {
        .int => error{ InvalidCharacter, Overflow } || R.Error,
        .float => error{InvalidCharacter} || R.Error,
        else => @compileError("parseBoundary needs a scalar refined type"),
    };
}

/// Admits boundary text (an env var, CLI flag or query value) into refined type `R` without allocating.
pub fn parseBoundary(comptime R: type, text: []const u8) ParseError(R)!R {
    switch (@typeInfo(R.Raw)) {
        .int => |info| {
            const digits = if (info.signedness == .signed and text.len > 0 and text[0] == '-') text[1..] else text;
            if (digits.len == 0) return error.InvalidCharacter;
            for (digits) |c| if (!std.ascii.isDigit(c)) return error.InvalidCharacter;
            return R.check(try std.fmt.parseInt(R.Raw, text, 10));
        },
        .float => return R.check(try std.fmt.parseFloat(R.Raw, text)),
        else => comptime unreachable,
    }
}

/// Sampling knobs after admission; NaN or out-of-range values cannot reach the sampler.
pub const DecodeSpec = struct {
    temperature: Temperature,
    top_p: TopP,

    pub fn check(temperature: f32, top_p: f32) (Temperature.Error || TopP.Error)!DecodeSpec {
        return .{ .temperature = try Temperature.check(temperature), .top_p = try TopP.check(top_p) };
    }
};

/// Untrusted serving numbers as they arrive from JSON, flags or a checkpoint header.
pub const RawServeConfig = struct {
    port: u16,
    context_len: u32,
    head_dim: u32,
    quant_group: u32,
    kv_page_tokens: u32,
    temperature: f32,
    top_p: f32,
};

pub const ServeConfig = struct {
    port: Port,
    context_len: ContextLen,
    head_dim: HeadDim,
    quant_group: QuantGroupSize,
    kv_page_tokens: KvPageTokens,
    decode: DecodeSpec,
};

pub const ServeField = std.meta.FieldEnum(RawServeConfig);
pub const ServeConfigError = error{ OutOfRange, NotPowerOfTwo, NotAligned, NonFinite };

/// Refines every field in declaration order; the first refusal returns its exact error and names its field.
pub fn validateServeConfig(raw_cfg: RawServeConfig, refused: ?*ServeField) ServeConfigError!ServeConfig {
    const tag = struct {
        fn at(out: ?*ServeField, field: ServeField, err: ServeConfigError) ServeConfigError {
            if (out) |o| o.* = field;
            return err;
        }
    }.at;
    return .{
        .port = Port.check(raw_cfg.port) catch |e| return tag(refused, .port, e),
        .context_len = ContextLen.check(raw_cfg.context_len) catch |e| return tag(refused, .context_len, e),
        .head_dim = HeadDim.check(raw_cfg.head_dim) catch |e| return tag(refused, .head_dim, e),
        .quant_group = QuantGroupSize.check(raw_cfg.quant_group) catch |e| return tag(refused, .quant_group, e),
        .kv_page_tokens = KvPageTokens.check(raw_cfg.kv_page_tokens) catch |e| return tag(refused, .kv_page_tokens, e),
        .decode = .{
            .temperature = Temperature.check(raw_cfg.temperature) catch |e| return tag(refused, .temperature, e),
            .top_p = TopP.check(raw_cfg.top_p) catch |e| return tag(refused, .top_p, e),
        },
    };
}

test {
    std.testing.refAllDecls(@This());
}

test "aliases are zero-cost and comptime constants admit" {
    try std.testing.expectEqual(@sizeOf(u16), @sizeOf(Port));
    try std.testing.expectEqual(@sizeOf(f32), @sizeOf(Temperature));
    try std.testing.expectEqual(@as(u16, 8080), Port.init(8080).raw());
    try std.testing.expectEqual(@as(u5, 6), QuantGroupSize.init(64).log2());
    try std.testing.expectEqual(@as(u32, 16), HeadDim.init(128).units());
}
