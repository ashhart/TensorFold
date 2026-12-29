//! Streaming safetensors JSON header parser: decodes entries without building a DOM tree.
const std = @import("std");
const st = @import("safetensors.zig");

pub const Parsed = struct {
    names: st.Header,
    user_metadata: ?std.json.Value,
};

const DtypeState = union(enum) {
    missing,
    bad,
    unsupported,
    ok: st.DType,
};

const ShapeState = union(enum) {
    missing,
    bad,
    rank_too_high,
    ok: struct {
        rank: u8,
        dims: [st.max_rank]usize,
    },
};

const OffsetsState = union(enum) {
    missing,
    bad,
    ok: struct {
        begin: usize,
        end: usize,
    },
};

pub fn parse(
    arena: std.mem.Allocator,
    json: []const u8,
    data_len: usize,
    options: st.ParseOptions,
    keep_metadata: bool,
) !Parsed {
    if (json.len > st.max_header_bytes) return error.BadSafetensors;
    var scanner: std.json.Scanner = .initCompleteInput(arena, json);
    defer scanner.deinit();
    if ((try scanner.next()) != .object_begin) return error.BadSafetensors;

    var out: st.Header = .empty;
    var skipped: Keys = .empty;
    defer skipped.deinit(arena);
    var user_metadata: ?std.json.Value = null;
    var layout_error: ?error{ BadSafetensors, UnsupportedDType, RankTooHigh } = null;
    while (true) {
        const key_tok = try scanner.nextAllocMax(arena, .alloc_if_needed, st.max_header_bytes);
        const key = switch (key_tok) {
            .object_end => break,
            .string, .allocated_string => |s| s,
            else => return error.BadSafetensors,
        };
        if (out.contains(key) or skipped.contains(key)) return error.DuplicateField;
        if (layout_error != null) {
            try skipValue(arena, &scanner);
        } else if (std.mem.eql(u8, key, "__metadata__")) {
            if (keep_metadata) {
                user_metadata = try std.json.Value.jsonParse(arena, &scanner, .{
                    .max_value_len = st.max_header_bytes,
                    .allocate = .alloc_if_needed,
                });
            } else try skipValue(arena, &scanner);
        } else if (!matchesPrefixes(key, options.prefixes)) {
            try skipValue(arena, &scanner);
        } else {
            const entry = parseEntry(arena, &scanner, data_len, options) catch |err| switch (err) {
                error.BadSafetensors, error.UnsupportedDType, error.RankTooHigh => |e| entry: {
                    layout_error = e;
                    break :entry null;
                },
                else => return err,
            };
            if (entry) |e| {
                try out.put(arena, key, e);
                continue;
            }
        }
        try skipped.put(arena, key, {});
    }
    if ((try scanner.next()) != .end_of_document) return error.BadSafetensors;
    if (layout_error) |err| return err;
    try validateNoOverlap(arena, out.values());
    return .{ .names = out, .user_metadata = user_metadata };
}

const Keys = std.StringHashMapUnmanaged(void);

fn remember(arena: std.mem.Allocator, keys: *Keys, key: []const u8) !void {
    if ((try keys.getOrPut(arena, key)).found_existing) return error.DuplicateField;
}

// Keep only the keys of open objects, without recursing on untrusted nesting depth.
fn skipValue(arena: std.mem.Allocator, scanner: *std.json.Scanner) !void {
    const Object = struct { depth: usize, keys: Keys = .empty };
    var objects: std.ArrayList(Object) = .empty;
    defer {
        for (objects.items) |*obj| obj.keys.deinit(arena);
        objects.deinit(arena);
    }
    const start = scanner.stackHeight();
    while (true) {
        if (objects.items.len > 0 and objects.items[objects.items.len - 1].depth == scanner.stackHeight()) {
            switch (try scanner.nextAllocMax(arena, .alloc_if_needed, st.max_header_bytes)) {
                .object_end => {
                    var obj = objects.pop().?;
                    obj.keys.deinit(arena);
                    if (scanner.stackHeight() == start) return;
                    continue;
                },
                .string, .allocated_string => |key| try remember(arena, &objects.items[objects.items.len - 1].keys, key),
                else => return error.SyntaxError,
            }
        }
        switch (try scanner.peekNextTokenType()) {
            .object_begin => {
                _ = try scanner.next();
                try objects.append(arena, .{ .depth = scanner.stackHeight() });
            },
            .array_begin => _ = try scanner.next(),
            .array_end => {
                if (scanner.stackHeight() == start) return error.SyntaxError;
                _ = try scanner.next();
            },
            .object_end, .end_of_document => return error.SyntaxError,
            else => try scanner.skipValue(),
        }
        if (scanner.stackHeight() == start) return;
    }
}

fn matchesPrefixes(key: []const u8, prefixes: []const []const u8) bool {
    if (prefixes.len == 0) return true;
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, key, p)) return true;
    }
    return false;
}

fn parseEntry(
    arena: std.mem.Allocator,
    scanner: *std.json.Scanner,
    data_len: usize,
    options: st.ParseOptions,
) !?st.Entry {
    // Consume the complete value before returning a layout error.
    if ((try scanner.peekNextTokenType()) != .object_begin) {
        try skipValue(arena, scanner);
        return error.BadSafetensors;
    }
    _ = try scanner.next();
    var dtype_state: DtypeState = .missing;
    var shape_state: ShapeState = .missing;
    var offsets_state: OffsetsState = .missing;
    var extra: Keys = .empty;
    defer extra.deinit(arena);

    while (true) {
        const fk_tok = try scanner.nextAllocMax(arena, .alloc_if_needed, st.max_header_bytes);
        const fk = switch (fk_tok) {
            .object_end => break,
            .string, .allocated_string => |s| s,
            else => return error.SyntaxError,
        };
        if (std.mem.eql(u8, fk, "dtype")) {
            if (dtype_state != .missing) return error.DuplicateField;
            if ((try scanner.peekNextTokenType()) != .string) {
                try skipValue(arena, scanner);
                dtype_state = .bad;
            } else {
                const tok = try scanner.nextAllocMax(arena, .alloc_if_needed, st.max_header_bytes);
                const text = switch (tok) {
                    .string, .allocated_string => |s| s,
                    else => unreachable,
                };
                dtype_state = if (st.DType.parse(text)) |dt| .{ .ok = dt } else .unsupported;
            }
        } else if (std.mem.eql(u8, fk, "shape")) {
            if (shape_state != .missing) return error.DuplicateField;
            shape_state = try parseShape(arena, scanner);
        } else if (std.mem.eql(u8, fk, "data_offsets")) {
            if (offsets_state != .missing) return error.DuplicateField;
            offsets_state = try parseOffsets(arena, scanner);
        } else {
            try remember(arena, &extra, fk);
            try skipValue(arena, scanner);
        }
    }

    const dtype = switch (dtype_state) {
        .ok => |dt| dt,
        .unsupported => {
            if (options.unsupported == .omit) return null;
            return error.UnsupportedDType;
        },
        .missing, .bad => return error.BadSafetensors,
    };
    const shape = switch (shape_state) {
        .ok => |s| s,
        .rank_too_high => {
            if (options.unsupported == .omit) return null;
            return error.RankTooHigh;
        },
        .missing, .bad => return error.BadSafetensors,
    };
    var n: usize = dtype.size();
    for (shape.dims[0..shape.rank]) |d| {
        n = std.math.mul(usize, n, d) catch return error.BadSafetensors;
    }
    const offsets = switch (offsets_state) {
        .ok => |o| o,
        .missing, .bad => return error.BadSafetensors,
    };
    if (offsets.end < offsets.begin or offsets.end - offsets.begin != n or offsets.end > data_len) {
        return error.BadSafetensors;
    }
    return .{
        .dtype = dtype,
        .rank = shape.rank,
        .shape = shape.dims,
        .begin = offsets.begin,
        .end = offsets.end,
    };
}

fn parseShape(arena: std.mem.Allocator, scanner: *std.json.Scanner) !ShapeState {
    if ((try scanner.peekNextTokenType()) != .array_begin) {
        try skipValue(arena, scanner);
        return .bad;
    }
    _ = try scanner.next();
    var dims: [st.max_rank]usize = @splat(1);
    var count: usize = 0;
    var bad = false;
    while (true) {
        const peek = try scanner.peekNextTokenType();
        if (peek == .array_end) {
            _ = try scanner.next();
            break;
        }
        if (count < st.max_rank and !bad and peek == .number) {
            const tok = try scanner.nextAllocMax(arena, .alloc_if_needed, st.max_header_bytes);
            if (parseUint(tok)) |v| {
                dims[count] = v;
            } else {
                bad = true;
            }
        } else {
            try skipValue(arena, scanner);
            if (count < st.max_rank) bad = true;
        }
        count += 1;
    }
    if (count > st.max_rank) return .rank_too_high;
    if (bad) return .bad;
    return .{ .ok = .{ .rank = @intCast(count), .dims = dims } };
}

fn parseOffsets(arena: std.mem.Allocator, scanner: *std.json.Scanner) !OffsetsState {
    if ((try scanner.peekNextTokenType()) != .array_begin) {
        try skipValue(arena, scanner);
        return .bad;
    }
    _ = try scanner.next();
    var vals: [2]usize = .{ 0, 0 };
    var count: usize = 0;
    var bad = false;
    while (true) {
        const peek = try scanner.peekNextTokenType();
        if (peek == .array_end) {
            _ = try scanner.next();
            break;
        }
        if (count < 2 and !bad and peek == .number) {
            const tok = try scanner.nextAllocMax(arena, .alloc_if_needed, st.max_header_bytes);
            if (parseUint(tok)) |v| {
                vals[count] = v;
            } else {
                bad = true;
            }
        } else {
            try skipValue(arena, scanner);
            bad = true;
        }
        count += 1;
    }
    if (bad or count != 2) return .bad;
    return .{ .ok = .{ .begin = vals[0], .end = vals[1] } };
}

fn parseUint(tok: std.json.Token) ?usize {
    const s = switch (tok) {
        .number, .allocated_number => |n| n,
        else => return null,
    };
    if (s.len == 0 or s[0] == '-') return null;
    return std.fmt.parseInt(usize, s, 10) catch null;
}

fn validateNoOverlap(arena: std.mem.Allocator, entries: []const st.Entry) !void {
    var prev_begin: usize = 0;
    var prev_end: usize = 0;
    var sorted = true;
    for (entries) |e| {
        if (e.begin == e.end) continue;
        if (e.begin < prev_begin) {
            sorted = false;
            break;
        }
        if (e.begin < prev_end) return error.OverlappingTensors;
        prev_begin = e.begin;
        prev_end = e.end;
    }
    if (sorted) return;

    var count: usize = 0;
    for (entries) |e| {
        if (e.begin != e.end) count += 1;
    }
    const spans = try arena.alloc([2]usize, count);
    defer arena.free(spans);
    var i: usize = 0;
    for (entries) |e| {
        if (e.begin == e.end) continue;
        spans[i] = .{ e.begin, e.end };
        i += 1;
    }
    std.mem.sort([2]usize, spans, {}, struct {
        fn less(_: void, a: [2]usize, b: [2]usize) bool {
            return a[0] < b[0];
        }
    }.less);
    var end: usize = 0;
    for (spans) |sp| {
        if (sp[0] < end) return error.OverlappingTensors;
        end = sp[1];
    }
}
