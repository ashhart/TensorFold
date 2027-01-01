//! The field layer: every reader's admitted values, and each refusal by the source, field and reason it names.
const std = @import("std");
const f = @import("config_fields.zig");
const t = std.testing;

fn doc(a: std.mem.Allocator, text: []const u8) !f.Object {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{})).object;
}

const fixture =
    \\{"hidden_size":5120,"eps":1e-06,"theta":10000000,"wide":1e999,"flag":true,"none":null,
    \\ "zero":0,"neg":-1,"big":4294967296,"huge":99999999999999999999,"text":"5","real":128.9,"list":[1]}
;

test "field layer: a fixture's admitted values, read once each" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var p: f.Problem = .{};
    const r: f.Reader = .{ .object = try doc(arena.allocator(), fixture), .source = "config.json", .problem = &p };
    try t.expectEqual(@as(usize, 5120), try r.requiredInt(usize, "hidden_size", .{ .min = 1 }));
    try t.expectEqual(@as(u32, 0), try r.requiredInt(u32, "zero", .{}));
    try t.expectEqual(@as(f64, 1e-6), try r.requiredFloat("eps"));
    try t.expectEqual(@as(f64, 10000000), try r.requiredFloat("theta")); // an integer reads as a number
    try t.expectEqual(@as(?usize, null), try r.optionalInt(usize, "absent", .refused, .{}));
    try t.expectEqual(@as(?usize, null), try r.optionalInt(usize, "none", .absent, .{}));
    try t.expectEqual(@as(?f64, null), try r.optionalFloat("none", .absent));
    try t.expectEqual(@as(?bool, true), try r.optionalFlag("flag", .refused));
    try t.expectEqual(@as(?bool, null), try r.optionalFlag("absent", .refused));
    try t.expectEqual(@as(usize, 0), p.len); // nothing refused, nothing written
}

/// One read's refusal: BadConfigField, and the Problem's exact text.
fn refused(want: []const u8, got: anytype, p: *f.Problem) !void {
    try t.expectError(error.BadConfigField, got);
    try t.expectEqualStrings(want, p.text());
    p.len = 0;
}

test "field layer: each malformed value is refused by source, field and reason; nothing is truncated or coerced" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var p: f.Problem = .{};
    const r: f.Reader = .{ .object = try doc(arena.allocator(), fixture), .source = "config.json text_config", .problem = &p };
    const u32_range: f.Ints = .{ .min = 1, .max = std.math.maxInt(u32) };
    try refused("config.json text_config: absent is missing", r.requiredInt(usize, "absent", .{}), &p);
    try refused("config.json text_config: none is null, not an integer", r.requiredInt(usize, "none", .{}), &p);
    try refused("config.json text_config: none is null", r.optionalInt(usize, "none", .refused, .{}), &p);
    try refused("config.json text_config: text is a string, not an integer", r.requiredInt(usize, "text", .{}), &p);
    try refused("config.json text_config: real is a float, not an integer", r.requiredInt(usize, "real", .{}), &p);
    try refused("config.json text_config: eps is a float, not an integer", r.optionalInt(usize, "eps", .absent, .{}), &p);
    try refused("config.json text_config: flag is a bool, not an integer", r.requiredInt(usize, "flag", .{}), &p);
    try refused("config.json text_config: list is an array, not an integer", r.requiredInt(usize, "list", .{}), &p);
    try refused("config.json text_config: huge is a number past 64 bits, not an integer", r.requiredInt(u64, "huge", .{}), &p);
    try refused("config.json text_config: zero is 0, outside 1..4294967295", r.requiredInt(usize, "zero", u32_range), &p);
    try refused("config.json text_config: neg is -1, outside 0..9223372036854775807", r.requiredInt(usize, "neg", .{}), &p);
    try refused("config.json text_config: big is 4294967296, outside 1..4294967295", r.requiredInt(usize, "big", u32_range), &p);
    try refused("config.json text_config: big is 4294967296, past u32", r.requiredInt(u32, "big", .{}), &p);
    try refused("config.json text_config: text is a string, not a number", r.requiredFloat("text"), &p);
    try refused("config.json text_config: none is null, not a number", r.requiredFloat("none"), &p);
    try refused("config.json text_config: none is null", r.optionalFloat("none", .refused), &p);
    try refused("config.json text_config: wide is a number past 64 bits, not a number", r.requiredFloat("wide"), &p);
    try refused("config.json text_config: zero is an integer, not a bool", r.optionalFlag("zero", .refused), &p);
    try refused("config.json text_config: none is null", r.optionalFlag("none", .refused), &p);
}

test "field layer: a long source and key are cut at the Problem's end, never past it" {
    var p: f.Problem = .{};
    const long: [300]u8 = @splat('k');
    try t.expectError(error.BadConfigField, f.int(usize, .{ .string = "x" }, .{}, .{ .source = &long, .key = &long }, &p));
    try t.expectEqual(p.bytes.len, p.len);
    try t.expectEqualStrings(long[0..256], p.text());
}

test "field layer: string, object, requiredFlag, and Family error mapping" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var p: f.Problem = .{};
    const raw =
        \\{"flag":true,"name":"demo","nested":{"n":7},"none":null,"num":3}
    ;
    const obj = try doc(arena.allocator(), raw);
    const r: f.Reader = .{ .object = obj, .source = "config.json", .problem = &p };
    try t.expectEqual(true, try r.requiredFlag("flag"));
    try t.expectEqualStrings("demo", try r.requiredString("name"));
    try t.expectEqualStrings("demo", (try r.optionalString("name", .refused)).?);
    try t.expectEqual(@as(?[]const u8, null), try r.optionalString("none", .absent));
    const sub = try r.requiredObject("nested");
    try t.expectEqual(@as(usize, 1), sub.count());
    try t.expect((try r.optionalObject("none", .absent)) == null);
    try refused("config.json: num is an integer, not a string", r.requiredString("num"), &p);
    try refused("config.json: num is an integer, not an object", r.requiredObject("num"), &p);
    try refused("config.json: num is an integer, not a bool", r.requiredFlag("num"), &p);

    const Fam = f.Family(error.BadDemoConfig);
    try t.expectEqual(@as(u32, 3), try Fam.int(u32, obj, "num", f.positive_u32));
    try t.expectEqual(@as(i64, -1), try Fam.optInt(i64, obj, "absent", .refused, f.any_int, -1));
    try t.expectEqual(@as(f64, 3.0), try Fam.floatField(obj, "num"));
    try t.expectEqual(@as(f64, 1.5), try Fam.optFloat(obj, "none", .absent, 1.5));
    try t.expectEqual(true, try Fam.flag(obj, "flag"));
    try t.expectEqualStrings("demo", try Fam.string(obj, "name"));
    try t.expectEqualStrings("demo", Fam.optString(obj, "name").?);
    try t.expect(Fam.optString(obj, "none") == null);
    try t.expectError(error.BadDemoConfig, Fam.int(u32, obj, "name", f.positive_u32));
    try t.expectError(error.BadDemoConfig, Fam.object(.{ .integer = 1 }));
}

test "field layer: Family maybeInt, maybeFloat, and maybeFlag" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const raw =
        \\{"n":5,"big":4294967296,"x":2.5,"b":true,"none":null,"s":"hi"}
    ;
    const obj = try doc(arena.allocator(), raw);
    const Fam = f.Family(error.BadDemoConfig);
    const u32_range: f.Ints = .{ .min = 0, .max = std.math.maxInt(u32) };

    try t.expectEqual(@as(?u32, null), try Fam.maybeInt(u32, obj, "absent", .refused, u32_range));
    try t.expectEqual(@as(?u32, null), try Fam.maybeInt(u32, obj, "none", .absent, u32_range));
    try t.expectError(error.BadDemoConfig, Fam.maybeInt(u32, obj, "none", .refused, u32_range));
    try t.expectEqual(@as(?u32, 5), try Fam.maybeInt(u32, obj, "n", .refused, u32_range));
    try t.expectError(error.BadDemoConfig, Fam.maybeInt(u32, obj, "big", .refused, u32_range));
    try t.expectError(error.BadDemoConfig, Fam.maybeInt(u32, obj, "s", .refused, u32_range));

    try t.expectEqual(@as(?f64, null), try Fam.maybeFloat(obj, "absent", .refused));
    try t.expectEqual(@as(?f64, null), try Fam.maybeFloat(obj, "none", .absent));
    try t.expectError(error.BadDemoConfig, Fam.maybeFloat(obj, "none", .refused));
    try t.expectEqual(@as(?f64, 2.5), try Fam.maybeFloat(obj, "x", .refused));
    try t.expectError(error.BadDemoConfig, Fam.maybeFloat(obj, "s", .refused));

    try t.expectEqual(@as(?bool, null), try Fam.maybeFlag(obj, "absent", .refused));
    try t.expectEqual(@as(?bool, null), try Fam.maybeFlag(obj, "none", .absent));
    try t.expectError(error.BadDemoConfig, Fam.maybeFlag(obj, "none", .refused));
    try t.expectEqual(@as(?bool, true), try Fam.maybeFlag(obj, "b", .refused));
    try t.expectError(error.BadDemoConfig, Fam.maybeFlag(obj, "n", .refused));
}

test "field layer: direct integer-to-f32 avoids f64 double rounding" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const raw =
        \\{"w":18014399583223809,"x":2.5,"none":null,"s":"hi"}
    ;
    const obj = try doc(arena.allocator(), raw);
    const Fam = f.Family(error.BadDemoConfig);
    const direct = try Fam.float32(obj.get("w").?);
    const via_f64: f32 = @floatCast(try Fam.float(obj.get("w").?));

    try t.expectEqual(@as(u32, 0x5a800001), @as(u32, @bitCast(direct)));
    try t.expectEqual(@as(u32, 0x5a800000), @as(u32, @bitCast(via_f64)));
    try t.expectEqual(@as(u32, 0x5a800001), @as(u32, @bitCast((try Fam.maybeFloat32(obj, "w", .refused)).?)));
    try t.expectEqual(@as(u32, 0x5a800001), @as(u32, @bitCast(try Fam.optFloat32(obj, "w", .refused, 0.0))));
    try t.expectEqual(@as(?f32, null), try Fam.maybeFloat32(obj, "absent", .refused));
    try t.expectEqual(@as(?f32, null), try Fam.maybeFloat32(obj, "none", .absent));
    try t.expectError(error.BadDemoConfig, Fam.maybeFloat32(obj, "none", .refused));
    try t.expectEqual(@as(?f32, 2.5), try Fam.maybeFloat32(obj, "x", .refused));
    try t.expectEqual(@as(f32, 1.5), try Fam.optFloat32(obj, "absent", .refused, 1.5));
    try t.expectError(error.BadDemoConfig, Fam.maybeFloat32(obj, "s", .refused));
}

test "field layer: Family.intValue checks type, bounds, and narrowing" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const raw =
        \\{"ok":7,"zero":0,"neg":-1,"big":256,"flt":1.5,"s":"7","b":true,"none":null}
    ;
    const obj = try doc(arena.allocator(), raw);
    const Fam = f.Family(error.BadDemoConfig);
    try t.expectEqual(@as(u32, 7), try Fam.intValue(u32, obj.get("ok").?, f.positive_u32));
    try t.expectError(error.BadDemoConfig, Fam.intValue(u32, obj.get("zero").?, f.positive_u32));
    try t.expectError(error.BadDemoConfig, Fam.intValue(u32, obj.get("neg").?, f.positive_u32));
    try t.expectEqual(@as(u32, 0), try Fam.intValue(u32, obj.get("zero").?, .{ .min = 0, .max = std.math.maxInt(u32) }));
    try t.expectError(error.BadDemoConfig, Fam.intValue(u8, obj.get("big").?, .{ .min = 0 }));
    for ([_][]const u8{ "flt", "s", "b", "none" }) |k| {
        try t.expectError(error.BadDemoConfig, Fam.intValue(u32, obj.get(k).?, f.positive_u32));
    }
}
