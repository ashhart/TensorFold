//! The weight dtypes a Day-0 image transformer may declare; quantized and 8-bit floating types are refused by name.
const std = @import("std");

pub const Dtype = enum {
    bf16,
    f16,
    f32,

    /// Bytes per element.
    pub fn bytes(d: Dtype) u32 {
        return switch (d) {
            .bf16, .f16 => 2,
            .f32 => 4,
        };
    }
};

/// The torch dtype names the contract admits, in the spelling configs and safetensors headers use.
pub const names = [_]struct { []const u8, []const u8, Dtype }{
    .{ "bfloat16", "BF16", .bf16 },
    .{ "float16", "F16", .f16 },
    .{ "float32", "F32", .f32 },
};

/// A config's `torch_dtype` (with or without the `torch.` prefix); any other name is UnsupportedDtype.
pub fn fromTorch(name: []const u8) error{UnsupportedDtype}!Dtype {
    const bare = if (std.mem.startsWith(u8, name, "torch.")) name["torch.".len..] else name;
    for (names) |n| if (std.mem.eql(u8, bare, n[0])) return n[2];
    return error.UnsupportedDtype;
}

/// A safetensors header's dtype tag; any other tag is UnsupportedDtype.
pub fn fromSafetensors(tag: []const u8) error{UnsupportedDtype}!Dtype {
    for (names) |n| if (std.mem.eql(u8, tag, n[1])) return n[2];
    return error.UnsupportedDtype;
}

/// The optional `torch_dtype` of a config object: null when absent or null, else a parsed dtype.
pub fn ofConfig(o: std.json.ObjectMap) error{ BadField, UnsupportedDtype }!?Dtype {
    const v = o.get("torch_dtype") orelse return null;
    return switch (v) {
        .null => null,
        .string => |s| try fromTorch(s),
        else => error.BadField,
    };
}

test "Day-0 image dtypes: BF16, F16 and F32 only, in both spellings" {
    const t = std.testing;
    try t.expectEqual(Dtype.bf16, try fromTorch("bfloat16"));
    try t.expectEqual(Dtype.bf16, try fromTorch("torch.bfloat16"));
    try t.expectEqual(Dtype.f16, try fromTorch("float16"));
    try t.expectEqual(Dtype.f32, try fromTorch("float32"));
    try t.expectEqual(Dtype.bf16, try fromSafetensors("BF16"));
    try t.expectEqual(Dtype.f32, try fromSafetensors("F32"));
    for ([_][]const u8{ "", "float8_e4m3fn", "int8", "uint8", "float64", "BF16", "torch.", "bfloat16 ", "Bfloat16" }) |bad|
        try t.expectError(error.UnsupportedDtype, fromTorch(bad));
    for ([_][]const u8{ "", "F8_E4M3", "I8", "U8", "F64", "bfloat16", "bf16" }) |bad|
        try t.expectError(error.UnsupportedDtype, fromSafetensors(bad));
    try t.expectEqual(@as(u32, 2), Dtype.bf16.bytes());
    try t.expectEqual(@as(u32, 2), Dtype.f16.bytes());
    try t.expectEqual(@as(u32, 4), Dtype.f32.bytes());
}

test "Day-0 image dtypes: a config's torch_dtype is optional, typed and named" {
    const t = std.testing;
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator,
        \\{"a": {"torch_dtype": "bfloat16"}, "b": {}, "c": {"torch_dtype": null}, "d": {"torch_dtype": 16}, "e": {"torch_dtype": "float8_e5m2"}}
    , .{});
    defer doc.deinit();
    const o = doc.value.object;
    try t.expectEqual(@as(?Dtype, .bf16), try ofConfig(o.get("a").?.object));
    try t.expectEqual(@as(?Dtype, null), try ofConfig(o.get("b").?.object));
    try t.expectEqual(@as(?Dtype, null), try ofConfig(o.get("c").?.object));
    try t.expectError(error.BadField, ofConfig(o.get("d").?.object));
    try t.expectError(error.UnsupportedDtype, ofConfig(o.get("e").?.object));
}
