//! Config.json value helpers shared by the Flash Next admission checks.
const std = @import("std");
const config_fields = @import("config_fields");
const read = config_fields.Family(error.BadConfig);

/// Settings the kernels fix, absent meaning the value they assume: a whole number, a float, a word or a flag.
pub const Fixed = struct { name: []const u8, value: union(enum) { int: i64, float: f64, word: []const u8, flag: bool } };

pub fn int(o: std.json.ObjectMap, name: []const u8) ?i64 {
    return read.maybeInt(i64, o, name, .absent, config_fields.any_int) catch null;
}

pub fn float(v: std.json.Value) ?f64 {
    return read.float(v) catch null;
}

pub fn object(o: std.json.ObjectMap, name: []const u8) ?std.json.ObjectMap {
    return read.object(o.get(name) orelse return null) catch null;
}

/// A value present and not null.
pub fn given(o: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    const v = o.get(name) orelse return null;
    return if (v == .null) null else v;
}

pub fn holds(v: std.json.Value, want: @FieldType(Fixed, "value")) bool {
    return switch (want) {
        .int => |i| v == .integer and v.integer == i,
        .float => |f| float(v) == f,
        .word => |w| v == .string and std.mem.eql(u8, v.string, w),
        .flag => |b| v == .bool and v.bool == b,
    };
}
