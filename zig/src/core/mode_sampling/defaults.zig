//! Flat generation defaults feed both modes; mode_sampling overlays only the named mode's non-null fields.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const Mode = enum { standard, thinking };

pub const SamplingDefaults = struct {
    temperature: ?f64 = null,
    top_p: ?f64 = null,
    top_k: ?u32 = null,
    min_p: ?f64 = null,
    repetition_penalty: ?f32 = null,
    presence_penalty: ?f32 = null,
    frequency_penalty: ?f32 = null,

    pub fn validate(s: SamplingDefaults) !void {
        if (s.temperature) |v| if (!std.math.isFinite(v) or v < 0) return error.InvalidTemperature;
        if (s.top_p) |v| if (!std.math.isFinite(v) or !(v > 0 and v <= 1)) return error.InvalidTopP;
        if (s.min_p) |v| if (!std.math.isFinite(v) or v < 0 or v > 1) return error.InvalidMinP;
        if (s.repetition_penalty) |v| if (!std.math.isFinite(v) or v <= 0) return error.InvalidRepetition;
        if (s.presence_penalty) |v| try validateAdditive(v);
        if (s.frequency_penalty) |v| try validateAdditive(v);
    }
};

pub const CardDefaults = struct {
    standard: SamplingDefaults = .{},
    thinking: SamplingDefaults = .{},

    pub fn forMode(c: CardDefaults, mode: Mode) SamplingDefaults {
        return switch (mode) {
            .standard => c.standard,
            .thinking => c.thinking,
        };
    }

    pub fn validate(c: CardDefaults) !void {
        try c.standard.validate();
        try c.thinking.validate();
    }
};

fn validateAdditive(v: f64) !void {
    if (!std.math.isFinite(v) or v < -2 or v > 2) return error.InvalidAdditivePenalty;
}

pub fn overlay(base: SamplingDefaults, upper: SamplingDefaults) SamplingDefaults {
    var out = base;
    inline for (@typeInfo(SamplingDefaults).@"struct".field_names) |field| {
        if (@field(upper, field)) |v| @field(out, field) = v;
    }
    return out;
}

/// All parser allocations are temporary; the returned card owns no memory and may outlive the JSON input.
pub fn parseGenerationConfig(a: Allocator, bytes: ?[]const u8) !CardDefaults {
    return parse(a, bytes, false);
}

/// Metadata accepts an optional generation_config object and a mode_sampling overlay at the metadata root.
pub fn parseMetadata(a: Allocator, bytes: ?[]const u8) !CardDefaults {
    return parse(a, bytes, true);
}

fn parse(a: Allocator, bytes: ?[]const u8, metadata: bool) !CardDefaults {
    const input = bytes orelse return .{};
    const parsed = try std.json.parseFromSlice(Value, a, input, .{
        .parse_numbers = false,
        .duplicate_field_behavior = .@"error",
    });
    defer parsed.deinit();
    const obj = try object(parsed.value);
    if (!metadata) return generation(obj);
    var card: CardDefaults = .{};
    if (obj.get("generation_config")) |v| {
        if (v != .null) card = try generation(try object(v));
    }
    try modes(&card, obj.get("mode_sampling"));
    return card;
}

fn object(v: Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.ExpectedObject;
}

fn generation(obj: std.json.ObjectMap) !CardDefaults {
    const common = try fields(obj);
    var card: CardDefaults = .{ .standard = common, .thinking = common };
    try modes(&card, obj.get("mode_sampling"));
    return card;
}

fn modes(card: *CardDefaults, raw: ?Value) !void {
    const v = raw orelse return;
    if (v == .null) return;
    const obj = try object(v);
    var it = obj.iterator();
    while (it.next()) |entry| {
        const mode = std.meta.stringToEnum(Mode, entry.key_ptr.*) orelse return error.UnknownMode;
        if (entry.value_ptr.* == .null) continue;
        const upper = try fields(try object(entry.value_ptr.*));
        switch (mode) {
            .standard => card.standard = overlay(card.standard, upper),
            .thinking => card.thinking = overlay(card.thinking, upper),
        }
    }
}

fn fields(obj: std.json.ObjectMap) !SamplingDefaults {
    var out: SamplingDefaults = .{};
    inline for (@typeInfo(SamplingDefaults).@"struct".field_names) |field| {
        if (obj.get(field)) |v| {
            if (v != .null) {
                if (comptime std.mem.eql(u8, field, "top_k")) {
                    if (v != .number_string) return error.InvalidTopK;
                    @field(out, field) = std.fmt.parseInt(u32, v.number_string, 10) catch
                        return error.InvalidTopK;
                } else {
                    const number = try finiteNumber(v);
                    const T = @typeInfo(@FieldType(SamplingDefaults, field)).optional.child;
                    if (comptime T == f32) {
                        if (comptime !std.mem.eql(u8, field, "repetition_penalty"))
                            try validateAdditive(number);
                    }
                    @field(out, field) = @floatCast(number);
                }
            }
        }
    }
    try out.validate();
    return out;
}

fn finiteNumber(v: Value) !f64 {
    if (v != .number_string) return error.InvalidNumber;
    const n = std.fmt.parseFloat(f64, v.number_string) catch return error.InvalidNumber;
    if (!std.math.isFinite(n)) return error.NonFiniteNumber;
    return n;
}
