//! The JSON kinds a tool parameter's schema accepts, with its references and combiners resolved.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// The JSON kinds a schema can name.
pub const Kind = enum { array, object, boolean, integer, number, null, string };

/// The kinds a schema accepts.
pub const Kinds = std.EnumSet(Kind);

/// The kind a JSON value is.
fn kindOfValue(v: Value) Kind {
    return switch (v) {
        .array => .array,
        .object => .object,
        .bool => .boolean,
        .int => .integer,
        .float => .number,
        .null => .null,
        .string => .string,
    };
}

/// The kind in the set, with a number naming the integers as well.
fn insertKind(kinds: *Kinds, kind: Kind) void {
    kinds.insert(kind);
    if (kind == .number) kinds.insert(.integer);
}

/// How deep a chain of references may go before the schema is left alone.
const max_ref_depth = 32;
const max_depth = 128;
const max_steps = 4096;

/// What a reference resolved to: still being resolved, or the kinds it names.
const Resolution = union(enum) {
    /// The reference is being resolved, so reaching it again is a cycle.
    in_progress,
    /// The kinds the reference names, or null when it names none.
    done: ?Kinds,
};

/// The kinds a schema accepts, with the references it points into resolved.
const Resolver = struct {
    a: Allocator,
    root: Value,
    /// What each reference resolved to, and that it is still being resolved.
    memo: std.StringHashMapUnmanaged(Resolution) = .empty,
    /// The references resolved so far.
    resolved: usize = 0,
    ref_depth: usize = 0,
    depth: usize = 0,
    steps: usize = 0,
    exhausted: bool = false,

    /// The kinds the schema accepts: its own kinds and its combiners' kinds.
    fn kinds(self: *Resolver, schema: Value) Allocator.Error!?Kinds {
        if (self.exhausted or self.depth >= max_depth or self.steps >= max_steps) {
            self.exhausted = true;
            return null;
        }
        self.depth += 1;
        defer self.depth -= 1;
        self.steps += 1;
        const own = try self.ownKinds(schema);
        if (self.exhausted) return null;
        const combined = try self.combinedKinds(schema);
        if (self.exhausted) return null;
        const named = intersectKinds(own, combined) orelse return null;
        var result = named;
        if (result.contains(.number)) result.insert(.integer);
        return result;
    }

    /// The kinds the schema names itself: its type, its enum or const, and what its reference points at.
    fn ownKinds(self: *Resolver, schema: Value) Allocator.Error!?Kinds {
        if (schema != .object) return null;
        var named: ?Kinds = null;
        named = intersectKinds(named, typeKinds(schema.get("type")));
        if (schema.get("enum")) |e| {
            if (e == .array) named = intersectKinds(named, valueKinds(e.array));
        }
        if (schema.get("const")) |c| named = intersectKinds(named, valueKinds(&.{c}));
        if (schema.get("$ref")) |r| {
            if (r == .string) named = intersectKinds(named, try self.refKinds(r.string));
        }
        return named;
    }

    /// The kinds the schema's combiners name: oneOf, anyOf and allOf are constraints of their own.
    fn combinedKinds(self: *Resolver, schema: Value) Allocator.Error!?Kinds {
        if (schema != .object) return null;
        var named: ?Kinds = null;
        for ([_][]const u8{ "oneOf", "anyOf" }) |key| {
            const branches = schema.get(key) orelse continue;
            if (branches != .array) continue;
            var either: ?Kinds = null;
            for (branches.array) |branch| {
                const branch_kinds = (try self.kinds(branch)) orelse {
                    if (self.exhausted) return null;
                    continue;
                };
                if (branch_kinds.count() == 0) continue;
                either = if (either) |e| e.unionWith(branch_kinds) else branch_kinds;
            }
            named = intersectKinds(named, either);
        }
        if (schema.get("allOf")) |branches| {
            if (branches == .array) {
                var all: ?Kinds = null;
                for (branches.array) |branch| {
                    const branch_kinds = (try self.kinds(branch)) orelse {
                        if (self.exhausted) return null;
                        continue;
                    };
                    if (branch_kinds.count() == 0) continue;
                    all = if (all) |a| a.intersectWith(branch_kinds) else branch_kinds;
                }
                named = intersectKinds(named, all);
            }
        }
        return named;
    }

    /// The kinds the reference points at, or null when it names none.
    fn refKinds(self: *Resolver, ref: []const u8) Allocator.Error!?Kinds {
        if (self.exhausted or self.ref_depth >= max_ref_depth) return null;
        if (self.memo.getEntry(ref)) |entry| switch (entry.value_ptr.*) {
            .in_progress => return null,
            .done => |found| return found,
        };
        const target = (try resolvePointer(self.a, self.root, ref)) orelse {
            try self.memo.put(self.a, ref, .{ .done = null });
            return null;
        };
        try self.memo.put(self.a, ref, .in_progress);
        self.resolved += 1;
        self.ref_depth += 1;
        defer self.ref_depth -= 1;
        const found = try self.kinds(target);
        if (self.exhausted) {
            _ = self.memo.remove(ref);
            return null;
        }
        try self.memo.put(self.a, ref, .{ .done = found });
        return found;
    }
};

/// The kinds a schema accepts, with every reference it points into resolved once.
pub fn schemaKinds(a: Allocator, value: Value, root: Value) Allocator.Error!?Kinds {
    var resolver: Resolver = .{ .a = a, .root = root };
    defer resolver.memo.deinit(a);
    const result = try resolver.kinds(value);
    return if (resolver.exhausted) null else result;
}

/// The kinds a schema's type names: one name, or a list of them.
fn typeKinds(t: ?Value) ?Kinds {
    const v = t orelse return null;
    var kinds: Kinds = .empty;
    switch (v) {
        .string => if (std.meta.stringToEnum(Kind, v.string)) |k| insertKind(&kinds, k),
        .array => for (v.array) |one| if (one == .string) if (std.meta.stringToEnum(Kind, one.string)) |k| insertKind(&kinds, k),
        else => {},
    }
    return if (kinds.count() > 0) kinds else null;
}

/// The kinds the values of an enum or a const are.
fn valueKinds(values: []const Value) ?Kinds {
    var kinds: Kinds = .empty;
    for (values) |v| insertKind(&kinds, kindOfValue(v));
    return if (kinds.count() > 0) kinds else null;
}

/// The kinds two sets share, with a set that names none constraining nothing.
fn intersectKinds(kinds: ?Kinds, other: ?Kinds) ?Kinds {
    const o = other orelse return kinds;
    const k = kinds orelse return o;
    return k.intersectWith(o);
}

/// One local `$ref` hop's target; null when `value` has no string `$ref` or points nowhere.
pub fn resolveOne(a: Allocator, value: Value, root: Value) Allocator.Error!?Value {
    if (value != .object) return null;
    const ref = value.get("$ref") orelse return null;
    if (ref != .string) return null;
    return resolvePointer(a, root, ref.string);
}

/// A bounded local reference chain's target; null for an external, missing or recursive reference.
pub fn resolved(a: Allocator, value: Value, root: Value) Allocator.Error!?Value {
    var current = value;
    var seen: std.ArrayList([]const u8) = .empty;
    for (0..max_ref_depth) |_| {
        if (current != .object) return current;
        const ref = current.get("$ref") orelse return current;
        if (ref != .string) return null;
        for (seen.items) |prior| if (std.mem.eql(u8, prior, ref.string)) return null;
        try seen.append(a, ref.string);
        current = (try resolvePointer(a, root, ref.string)) orelse return null;
    }
    return null;
}

/// The value a local reference points at, or null when it points nowhere.
fn resolvePointer(a: Allocator, root: Value, ref: []const u8) Allocator.Error!?Value {
    if (ref.len == 0 or ref[0] != '#') return null;
    var current = root;
    const fragment = (try percentDecode(a, ref[1..])) orelse return null;
    if (fragment.len == 0) return current;
    if (fragment[0] != '/') return null;
    var tokens = std.mem.splitScalar(u8, fragment[1..], '/');
    while (tokens.next()) |token| {
        const name = (try unescapePointer(a, token)) orelse return null;
        switch (current) {
            .object => current = current.object.get(name) orelse return null,
            .array => {
                if (name.len > 1 and name[0] == '0') return null;
                for (name) |c| if (!std.ascii.isDigit(c)) return null;
                const index = std.fmt.parseInt(usize, name, 10) catch return null;
                if (index >= current.array.len) return null;
                current = current.array[index];
            },
            else => return null,
        }
    }
    return current;
}

/// The text with its percent escapes decoded, or null when one is not a hex pair.
pub fn percentDecode(a: Allocator, text: []const u8) Allocator.Error!?[]const u8 {
    if (std.mem.indexOfScalar(u8, text, '%') == null) return text;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (text[i] != '%') {
            try out.append(a, text[i]);
            continue;
        }
        if (i + 2 >= text.len) return null;
        const hi = std.fmt.charToDigit(text[i + 1], 16) catch return null;
        const lo = std.fmt.charToDigit(text[i + 2], 16) catch return null;
        try out.append(a, hi * 16 + lo);
        i += 2;
    }
    return out.items;
}

/// The JSON pointer token with its `~1` and `~0` unescaped, or null when a tilde escapes nothing.
fn unescapePointer(a: Allocator, token: []const u8) Allocator.Error!?[]const u8 {
    if (std.mem.indexOfScalar(u8, token, '~') == null) return token;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < token.len) : (i += 1) {
        if (token[i] != '~') {
            try out.append(a, token[i]);
            continue;
        }
        if (i + 1 >= token.len) return null;
        i += 1;
        try out.append(a, switch (token[i]) {
            '1' => '/',
            '0' => '~',
            else => return null,
        });
    }
    return out.items;
}

/// The schema takes a value that is not a string.
pub fn takesJson(kinds: Kinds) bool {
    var without_string = kinds;
    without_string.remove(.string);
    return without_string.count() > 0;
}

/// The parsed value is one the schema accepts; a string keeps the text the model wrote.
pub fn accepts(kinds: Kinds, v: Value) bool {
    const kind = kindOfValue(v);
    if (kind == .string) return false;
    return kinds.contains(kind);
}

test "a chain of definitions is resolved once each, not once per path" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const depth = 32;
    var defs: std.ArrayList(u8) = .empty;
    try defs.appendSlice(a, "\"$defs\":{");
    for (0..depth + 1) |i| {
        if (i > 0) try defs.appendSlice(a, ",");
        try defs.print(a, "\"D{d}\":{{\"anyOf\":[{{\"$ref\":\"#/$defs/D{d}\"}},{{\"$ref\":\"#/$defs/D{d}\"}}]}}", .{ i, i + 1, i + 1 });
    }
    try defs.appendSlice(a, "}");
    const root = (try json.parse(a, try std.mem.concat(a, u8, &.{ "{", defs.items, "}" }))).ok;
    const schema = (try json.parse(a, "{\"$ref\":\"#/$defs/D0\"}")).ok;
    var resolver: Resolver = .{ .a = a, .root = root };
    _ = try resolver.kinds(schema);
    // each definition is resolved once, so the work grows with the definitions and not with the paths
    try std.testing.expect(resolver.resolved <= depth + 1);
    try std.testing.expect(resolver.resolved > 1);
}

test "security: schemaKinds bounds nested combiners, chained refs and wide fan-out" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var nested: std.ArrayList(u8) = .empty;
    for (0..200) |_| try nested.appendSlice(a, "{\"anyOf\":[");
    try nested.appendSlice(a, "{\"type\":\"integer\"}");
    for (0..200) |_| try nested.appendSlice(a, "]}");
    const deep_schema = (try json.parse(a, nested.items)).ok;
    try std.testing.expectEqual(@as(?Kinds, null), try schemaKinds(a, deep_schema, deep_schema));
    var defs: std.ArrayList(u8) = .empty;
    try defs.appendSlice(a, "{\"$defs\":{");
    for (0..24) |i| {
        if (i > 0) try defs.appendSlice(a, ",");
        try defs.print(a, "\"D{d}\":", .{i});
        for (0..40) |_| try defs.appendSlice(a, "{\"anyOf\":[");
        if (i + 1 == 24)
            try defs.appendSlice(a, "{\"type\":\"integer\"}")
        else
            try defs.print(a, "{{\"$ref\":\"#/$defs/D{d}\"}}", .{i + 1});
        for (0..40) |_| try defs.appendSlice(a, "]}");
    }
    try defs.appendSlice(a, "}}");
    const root = (try json.parse(a, defs.items)).ok;
    const entry = (try json.parse(a, "{\"$ref\":\"#/$defs/D0\"}")).ok;
    try std.testing.expectEqual(@as(?Kinds, null), try schemaKinds(a, entry, root));
    var wide: std.ArrayList(u8) = .empty;
    try wide.appendSlice(a, "{\"anyOf\":[");
    for (0..4500) |i| {
        if (i > 0) try wide.appendSlice(a, ",");
        try wide.appendSlice(a, "{\"type\":\"integer\"}");
    }
    try wide.appendSlice(a, ",{\"type\":\"string\"}]}");
    const wide_schema = (try json.parse(a, wide.items)).ok;
    try std.testing.expectEqual(@as(?Kinds, null), try schemaKinds(a, wide_schema, wide_schema));
}

test "resolvePointer decodes RFC 6901 ~1/~0 escapes and URI fragment percent escapes without double-unescaping" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = (try json.parse(a,
        \\{"$defs":{
        \\  "Foo Bar":{"type":"integer"},
        \\  "a/b":{"type":"boolean"},
        \\  "a~b":{"type":"string"},
        \\  "a~1b":{"type":"null"},
        \\  "Foo Bar/Baz~Qux":{"type":"number"}
        \\}}
    )).ok;
    const cases = [_]struct { ref: []const u8, kind: Kind }{
        .{ .ref = "#/$defs/Foo%20Bar", .kind = .integer },
        .{ .ref = "#/$defs/a~1b", .kind = .boolean },
        .{ .ref = "#/$defs/a~0b", .kind = .string },
        .{ .ref = "#/$defs/a~01b", .kind = .null },
        .{ .ref = "#/$defs/Foo%20Bar~1Baz~0Qux", .kind = .number },
        .{ .ref = "#/$defs/a%7E1b", .kind = .boolean },
        .{ .ref = "#/$defs/a%7E0b", .kind = .string },
    };
    for (cases) |c| {
        const ref_obj = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"$ref\":\"{s}\"}}", .{c.ref}))).ok;
        const kinds = (try schemaKinds(a, ref_obj, doc)).?;
        try std.testing.expect(kinds.contains(c.kind));
    }
    for ([_][]const u8{ "#/$defs/a~2b", "#/$defs/a~", "#/$defs/Foo%2GBar", "#/$defs/Foo%2" }) |bad| {
        const ref_obj = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"$ref\":\"{s}\"}}", .{bad}))).ok;
        try std.testing.expectEqual(@as(?Value, null), try resolveOne(a, ref_obj, doc));
    }
}
