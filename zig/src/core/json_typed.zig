//! std.json's typed parse for structs, without its f128 integer path, which links compiler-rt's memcpy on macOS.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Scanner = std.json.Scanner;
const Options = std.json.ParseOptions;
pub const Error = std.json.ParseError(Scanner);

/// As std.json.parseFromSlice.
pub fn parseFromSlice(comptime T: type, gpa: Allocator, text: []const u8, options: Options) Error!std.json.Parsed(T) {
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = .init(gpa);
    errdefer arena.deinit();
    return .{ .arena = arena, .value = try parseFromSliceLeaky(T, arena.allocator(), text, options) };
}

/// As std.json.parseFromSliceLeaky: `a` is an arena, or the caller leaks what a failed parse allocated.
pub fn parseFromSliceLeaky(comptime T: type, a: Allocator, text: []const u8, options: Options) Error!T {
    var scanner: Scanner = .initCompleteInput(a, text);
    defer scanner.deinit();
    var o = options;
    o.max_value_len = o.max_value_len orelse text.len;
    o.allocate = o.allocate orelse .alloc_if_needed;
    const value = try read(T, a, &scanner, o);
    std.debug.assert(try scanner.next() == .end_of_document);
    return value;
}

fn read(comptime T: type, a: Allocator, s: *Scanner, o: Options) Error!T {
    switch (@typeInfo(T)) {
        .int => switch (try s.nextAllocMax(a, .alloc_if_needed, o.max_value_len.?)) {
            inline .number, .allocated_number, .string, .allocated_string => |text| return integer(T, text),
            else => return error.UnexpectedToken,
        },
        .optional => |info| {
            if (try s.peekNextTokenType() != .null) return try read(info.child, a, s, o);
            _ = try s.next();
            return null;
        },
        .array => |info| {
            if (try s.next() != .array_begin) return error.UnexpectedToken;
            var out: T = undefined;
            for (&out) |*item| item.* = try read(info.child, a, s, o);
            if (try s.next() != .array_end) return error.UnexpectedToken;
            return out;
        },
        .pointer => |info| {
            if (info.size != .slice or info.sentinel() != null) @compileError("unsupported pointer " ++ @typeName(T));
            if (info.child == u8 and try s.peekNextTokenType() == .string) {
                switch (try s.nextAllocMax(a, o.allocate.?, o.max_value_len.?)) {
                    inline .string, .allocated_string => |text| return text,
                    else => unreachable,
                }
            }
            if (try s.next() != .array_begin) return error.UnexpectedToken;
            var out: std.ArrayList(info.child) = .empty;
            while (try s.peekNextTokenType() != .array_end) try out.append(a, try read(info.child, a, s, o));
            _ = try s.next();
            return out.toOwnedSlice(a);
        },
        .@"struct" => {
            if (comptime isStringMap(T)) return stringMap(T, a, s, o);
            if (std.meta.hasFn(T, "jsonParse")) return T.jsonParse(a, s, o);
            return fields(T, a, s, o);
        },
        .bool, .float, .@"enum", .@"union" => return std.json.innerParse(T, a, s, o),
        else => @compileError("unsupported type " ++ @typeName(T)),
    }
}

fn fields(comptime T: type, a: Allocator, s: *Scanner, o: Options) Error!T {
    const info = @typeInfo(T).@"struct";
    if (try s.next() != .object_begin) return error.UnexpectedToken;
    var out: T = undefined;
    var seen: [info.field_names.len]bool = @splat(false);
    while (true) {
        const key = switch (try s.nextAllocMax(a, .alloc_if_needed, o.max_value_len.?)) {
            inline .string, .allocated_string => |text| text,
            .object_end => break,
            else => return error.UnexpectedToken,
        };
        inline for (info.field_names, info.field_types, 0..) |name, Field, i| {
            if (std.mem.eql(u8, name, key)) {
                const keep = !seen[i] or o.duplicate_field_behavior == .use_last;
                if (seen[i] and o.duplicate_field_behavior == .@"error") return error.DuplicateField;
                const value = try read(Field, a, s, o);
                if (keep) @field(out, name) = value;
                seen[i] = true;
                break;
            }
        } else if (o.ignore_unknown_fields) try s.skipValue() else return error.UnknownField;
    }
    inline for (info.field_names, info.field_types, info.field_attrs, 0..) |name, Field, attrs, i| {
        if (!seen[i]) @field(out, name) = attrs.defaultValue(Field) orelse return error.MissingField;
    }
    return out;
}

/// Whether T is a std.json.ArrayHashMap, whose own jsonParse reads its values through std's typed parse.
fn isStringMap(comptime T: type) bool {
    if (!@hasField(T, "map") or !@hasDecl(@FieldType(T, "map"), "KV")) return false;
    return T == std.json.ArrayHashMap(@FieldType(@FieldType(T, "map").KV, "value"));
}

fn stringMap(comptime T: type, a: Allocator, s: *Scanner, o: Options) Error!T {
    const Value = @FieldType(@FieldType(T, "map").KV, "value");
    if (try s.next() != .object_begin) return error.UnexpectedToken;
    var out: T = .{};
    while (true) {
        const key = switch (try s.nextAlloc(a, o.allocate.?)) {
            inline .string, .allocated_string => |text| text,
            .object_end => return out,
            else => return error.UnexpectedToken,
        };
        const slot = try out.map.getOrPut(a, key);
        if (slot.found_existing and o.duplicate_field_behavior == .@"error") return error.DuplicateField;
        const value = try read(Value, a, s, o);
        if (!slot.found_existing or o.duplicate_field_behavior == .use_last) slot.value_ptr.* = value;
    }
}

/// A decimal integer; one written as a fraction or an exponent ("8.0", "1e3") reads through f64 up to 2^53.
fn integer(comptime T: type, text: []const u8) Error!T {
    if (std.json.isNumberFormattedLikeAnInteger(text)) return std.fmt.parseInt(T, text, 10);
    const x = try std.fmt.parseFloat(f64, text);
    if (@round(x) != x) return error.InvalidNumber;
    if (@abs(x) > 1 << 53) return error.Overflow;
    return std.math.cast(T, @as(i64, @intFromFloat(x))) orelse error.Overflow;
}

const Probe = struct {
    const Kind = enum { one, two };
    const Item = struct { id: u32, label: []const u8 = "none", pair: [2]i16 = .{ 1, 2 } };
    size: usize,
    signed: i64 = -1,
    ratio: f64 = 0,
    kind: Kind = .one,
    on: bool = false,
    maybe: ?u8 = null,
    items: []const Item = &.{},
    map: std.json.ArrayHashMap(Item) = .{},
    raw: ?std.json.Value = null,
};

fn expectAsStd(text: []const u8, options: Options) !void {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const want = std.json.parseFromSliceLeaky(Probe, a, text, options);
    const got = parseFromSlice(Probe, t.allocator, text, options);
    defer if (got) |g| g.deinit() else |_| {};
    if (want) |w| {
        const g = try got;
        const wrote = try std.json.Stringify.valueAlloc(a, w, .{});
        try t.expectEqualStrings(wrote, try std.json.Stringify.valueAlloc(a, g.value, .{}));
    } else |err| try t.expectError(err, got);
}

test "typed JSON reads and refuses what std.json does" {
    const cases = [_][]const u8{
        \\{"size":7,"signed":-9223372036854775808,"ratio":1e-5,"kind":"two","on":true,"maybe":255}
        ,
        \\{"size":18446744073709551615,"items":[{"id":1},{"id":2,"label":"a\nb","pair":[-3,4]}]}
        ,
        \\{"size":1,"map":{"x":{"id":1},"y\t":{"id":2,"label":"z"}},"raw":{"deep":[1,2.5,null]}}
        ,
        \\{"size":8.0,"signed":-1e3,"maybe":2.5e1}
        ,
        \\{"size":"12","maybe":null}
        ,
        \\{"size":-0}
        ,
        \\{"size":-1}
        ,
        \\{"size":1.5}
        ,
        \\{"size":1,"maybe":256}
        ,
        \\{"size":1,"maybe":2.56e2}
        ,
        \\{"size":"nan"}
        ,
        \\{"size":"inf"}
        ,
        \\{"size":""}
        ,
        \\{"size":true}
        ,
        \\{"signed":1}
        ,
        \\{"size":1,"size":2}
        ,
        \\{"size":1,"other":[{"size":2}]}
        ,
        \\{"size":1,"map":{"x":{"id":1},"x":{"id":2}}}
        ,
        \\{"size":1,"items":[{"id":1,"pair":[1]}]}
        ,
        \\{"size":1,"items":[{"id":1,"pair":[1,2,3]}]}
        ,
        \\{"size":1,"items":[{"label":"x"}]}
        ,
        \\{"size":1,"items":{}}
        ,
        \\{"size":1,"items":[{"id":1,"label":[255,0,9]}]}
        ,
        \\{"size":1,"items":[{"id":1,"label":[256]}]}
        ,
        \\{"size":1,"items":[{"id":1,"label":7}]}
        ,
        \\{"size":1,"kind":"three"}
        ,
        \\{"size":1
        ,
        \\{"size":1}x
        ,
        \\[1]
        ,
        \\
        ,
    };
    for (cases) |text| for ([_]Options{
        .{},
        .{ .ignore_unknown_fields = true, .allocate = .alloc_always },
        .{ .duplicate_field_behavior = .use_first },
        .{ .duplicate_field_behavior = .use_last },
    }) |options| try expectAsStd(text, options);
}

test "typed JSON refuses an exponent past 2^53 instead of rounding it" {
    try std.testing.expectError(error.Overflow, parseFromSlice(Probe, std.testing.allocator, "{\"size\":1e18}", .{}));
}

test "typed JSON frees everything when memory runs out" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(gpa: Allocator) !void {
            const text = "{\"size\":1,\"items\":[{\"id\":1,\"label\":\"a\\nb\"}],\"map\":{\"k\":{\"id\":3}}}";
            const p = try parseFromSlice(Probe, gpa, text, .{});
            p.deinit();
        }
    }.run, .{});
}
