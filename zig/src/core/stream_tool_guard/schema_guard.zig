//! Tool argument guard: a declared parameter schema (a JSON Schema subset) checked against argument JSON.
const std = @import("std");
const lex = @import("json_lex.zig");
const Budget = @import("budget.zig");
const json = @import("json_value.zig");
const Value = json.Value;
const guard = @This();

pub const Type = enum(u3) { string, integer, number, boolean, array, object, null };
const all_types = std.enums.values(Type);

pub const Additional = union(enum) { allow, deny, schema: *const Node };
pub const Prop = struct { name: []const u8, node: *const Node };

/// One compiled schema level. `types == 0` accepts every type.
pub const Node = struct {
    types: u7 = 0,
    properties: []const Prop = &.{},
    required: []const []const u8 = &.{},
    additional: Additional = .allow,
    items: ?*const Node = null,
    enum_values: ?[]const Value = null,
};

pub const CompileError = error{
    OutOfMemory,
    SchemaMalformed,
    SchemaTooDeep,
    SchemaInvalid,
    SchemaUnsupported,
    SchemaLimitExceeded,
};

pub const CompileOptions = struct {
    max_depth: u16 = 32,
    max_schema_bytes: usize = 1024 * 1024,
    max_string_bytes: usize = 64 * 1024,
    max_nodes: u32 = 65536,
    /// Cumulative arena backing bytes, excluding one fixed-size allocator control object.
    max_memory_bytes: usize = 16 * 1024 * 1024,
    /// `reject` refuses a schema that uses a constraint this guard does not check, rather than skip it silently.
    unknown_keywords: enum { reject, ignore } = .reject,
};

/// Where compiling stopped: a JSON Pointer into the schema and the keyword at fault (both cut to fit).
pub const Issue = struct {
    path_buf: [128]u8 = undefined,
    path_len: u8 = 0,
    word_buf: [48]u8 = undefined,
    word_len: u8 = 0,

    pub fn path(i: *const Issue) []const u8 {
        return i.path_buf[0..i.path_len];
    }

    pub fn word(i: *const Issue) []const u8 {
        return i.word_buf[0..i.word_len];
    }

    fn set(i: *Issue, p: []const u8, w: []const u8) void {
        i.path_len = @intCast(@min(p.len, i.path_buf.len));
        @memcpy(i.path_buf[0..i.path_len], p[0..i.path_len]);
        i.word_len = @intCast(@min(w.len, i.word_buf.len));
        @memcpy(i.word_buf[0..i.word_len], w[0..i.word_len]);
    }
};

const annotations = [_][]const u8{
    "title",    "description", "default",    "examples", "$schema", "$id", "$comment", "format",
    "readOnly", "writeOnly",   "deprecated",
};

/// Owns all compiled values; schema text may be reused immediately after compilation.
pub const Schema = struct {
    budget: *Budget,
    arena: std.heap.ArenaAllocator,
    root: *const Node,

    pub fn deinit(s: *Schema) void {
        s.arena.deinit();
        s.budget.destroy();
    }
};

/// Compiles schema JSON text. Keywords checked: type, properties, required, enum, additionalProperties, items.
pub fn compile(gpa: std.mem.Allocator, text: []const u8, o: CompileOptions, issue: *Issue) CompileError!Schema {
    if (text.len > o.max_schema_bytes) {
        issue.set("", "SchemaByteLimitExceeded");
        return error.SchemaLimitExceeded;
    }
    const budget = try Budget.create(gpa, o.max_memory_bytes);
    errdefer budget.destroy();
    var arena = std.heap.ArenaAllocator.init(budget.allocator());
    errdefer arena.deinit();
    var c = Compiler{ .a = arena.allocator(), .o = o, .issue = issue };
    var fail: json.Failure = undefined;
    const v = json.parseLimited(c.a, text, .{
        .max_depth = @intCast(@min(2 * @as(u32, o.max_depth) + 2, 128)),
        .max_string_bytes = o.max_string_bytes,
        .max_nodes = o.max_nodes,
    }, &fail) catch |e| {
        issue.set("", @errorName(e));
        return switch (e) {
            error.StringLimitExceeded, error.NodeLimitExceeded => error.SchemaLimitExceeded,
            error.OutOfMemory => if (budget.exhausted) error.SchemaLimitExceeded else error.OutOfMemory,
            else => error.SchemaMalformed,
        };
    };
    const root = c.node(v, 1) catch |e| {
        if (e == error.OutOfMemory and budget.exhausted) {
            issue.set("", "MemoryLimitExceeded");
            return error.SchemaLimitExceeded;
        }
        return e;
    };
    return .{ .arena = arena, .budget = budget, .root = root };
}

const Compiler = struct {
    a: std.mem.Allocator,
    o: CompileOptions,
    issue: *Issue,
    path: std.ArrayList(u8) = .empty,

    fn bad(c: *Compiler, e: CompileError, w: []const u8) CompileError {
        c.issue.set(c.path.items, w);
        return e;
    }

    fn enter(c: *Compiler, seg: []const u8) CompileError!usize {
        const mark = c.path.items.len;
        try c.path.append(c.a, '/');
        try appendPointer(c.a, &c.path, seg);
        return mark;
    }

    fn node(c: *Compiler, v: Value, depth: u16) CompileError!*const Node {
        if (depth > @min(c.o.max_depth, 128)) return c.bad(error.SchemaTooDeep, "");
        const n = try c.a.create(Node);
        n.* = .{};
        const members = switch (v) {
            .object => |m| m,
            .bool => |b| return if (b) n else c.bad(error.SchemaUnsupported, "false"),
            else => return c.bad(error.SchemaInvalid, "schema"),
        };
        for (members) |m| {
            const mark = try c.enter(m.key);
            defer c.path.shrinkRetainingCapacity(mark);
            const k = m.key;
            if (std.mem.eql(u8, k, "type")) {
                n.types = try c.types(m.value);
            } else if (std.mem.eql(u8, k, "properties")) {
                const ps = if (m.value == .object) m.value.object else return c.bad(error.SchemaInvalid, k);
                const out = try c.a.alloc(Prop, ps.len);
                for (ps, out) |p, *slot| {
                    const inner = try c.enter(p.key);
                    defer c.path.shrinkRetainingCapacity(inner);
                    slot.* = .{ .name = p.key, .node = try c.node(p.value, depth + 1) };
                }
                n.properties = out;
            } else if (std.mem.eql(u8, k, "required")) {
                n.required = try c.required(m.value);
            } else if (std.mem.eql(u8, k, "enum")) {
                const vs = if (m.value == .array) m.value.array else return c.bad(error.SchemaInvalid, k);
                if (vs.len == 0) return c.bad(error.SchemaInvalid, k);
                n.enum_values = vs;
            } else if (std.mem.eql(u8, k, "additionalProperties")) {
                n.additional = switch (m.value) {
                    .bool => |b| if (b) .allow else .deny,
                    .object => .{ .schema = try c.node(m.value, depth + 1) },
                    else => return c.bad(error.SchemaInvalid, k),
                };
            } else if (std.mem.eql(u8, k, "items")) {
                if (m.value == .array) return c.bad(error.SchemaUnsupported, k);
                n.items = try c.node(m.value, depth + 1);
            } else if (!isAnnotation(k) and c.o.unknown_keywords == .reject) {
                return c.bad(error.SchemaUnsupported, k);
            }
        }
        return n;
    }

    fn types(c: *Compiler, v: Value) CompileError!u7 {
        var set: u7 = 0;
        const names: []const Value = switch (v) {
            .string => @as(*const [1]Value, &v),
            .array => |xs| xs,
            else => return c.bad(error.SchemaInvalid, "type"),
        };
        if (names.len == 0) return c.bad(error.SchemaInvalid, "type");
        for (names) |t| {
            if (t != .string) return c.bad(error.SchemaInvalid, "type");
            const ty = std.meta.stringToEnum(Type, t.string) orelse return c.bad(error.SchemaInvalid, t.string);
            const bit = bitOf(ty);
            if (set & bit != 0) return c.bad(error.SchemaInvalid, t.string);
            set |= bit;
        }
        return set;
    }

    fn required(c: *Compiler, v: Value) CompileError![]const []const u8 {
        const xs = if (v == .array) v.array else return c.bad(error.SchemaInvalid, "required");
        const out = try c.a.alloc([]const u8, xs.len);
        for (xs, out, 0..) |x, *slot, i| {
            if (x != .string) return c.bad(error.SchemaInvalid, "required");
            for (out[0..i]) |prev| {
                if (std.mem.eql(u8, prev, x.string)) return c.bad(error.SchemaInvalid, x.string);
            }
            slot.* = x.string;
        }
        return out;
    }
};

fn isAnnotation(k: []const u8) bool {
    for (annotations) |w| if (std.mem.eql(u8, w, k)) return true;
    return false;
}

fn bitOf(t: Type) u7 {
    return @as(u7, 1) << @backingInt(t);
}

/// Appends `seg` escaped as one JSON Pointer token (`~` as `~0`, `/` as `~1`).
fn appendPointer(a: std.mem.Allocator, out: *std.ArrayList(u8), seg: []const u8) error{OutOfMemory}!void {
    for (seg) |b| switch (b) {
        '~' => try out.appendSlice(a, "~0"),
        '/' => try out.appendSlice(a, "~1"),
        else => try out.append(a, b),
    };
}

pub const Kind = enum {
    missing_required,
    type_mismatch,
    unexpected_property,
    enum_mismatch,
    malformed_json,
    depth_exceeded,
    unknown_tool,
    resource_limit,
};

/// `path`: JSON Pointer (`""` is the root); `detail`: the key, expected vs found type, or error and byte.
pub const Diagnostic = struct { kind: Kind, path: []const u8, detail: []const u8 };

pub const Oom = error{OutOfMemory};

pub const CheckOptions = struct {
    max_depth: u16 = 64,
    max_diagnostics: u16 = 32,
    max_argument_bytes: usize = 1024 * 1024,
    max_string_bytes: usize = 64 * 1024,
    max_nodes: u32 = 65536,
    /// Sum of retained diagnostic path and detail bytes; whole findings are dropped when they do not fit.
    max_diagnostic_bytes: usize = 64 * 1024,
    /// Cumulative arena backing bytes, excluding one fixed-size allocator control object.
    max_memory_bytes: usize = 16 * 1024 * 1024,
};

/// Owns every diagnostic; the schema, tool registry and argument text may be destroyed before this report.
pub const Report = struct {
    budget: *Budget,
    arena: std.heap.ArenaAllocator,
    diagnostics: []const Diagnostic,
    /// Findings omitted by count, byte or memory limits; a positive count always rejects.
    dropped: u32,

    pub fn ok(r: *const Report) bool {
        return r.diagnostics.len == 0 and r.dropped == 0;
    }

    pub fn deinit(r: *Report) void {
        r.arena.deinit();
        r.budget.destroy();
    }

    /// One line per diagnostic: `<kind> at "<path>": <detail>`.
    pub fn render(r: *const Report, gpa: std.mem.Allocator) error{OutOfMemory}![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (r.diagnostics) |d| {
            const fields = .{ @tagName(d.kind), d.path, d.detail };
            const line = try std.fmt.allocPrint(gpa, "{s} at \"{s}\": {s}\n", fields);
            defer gpa.free(line);
            try out.appendSlice(gpa, line);
        }
        if (r.dropped > 0) {
            const tail = try std.fmt.allocPrint(gpa, "... and {d} more\n", .{r.dropped});
            defer gpa.free(tail);
            try out.appendSlice(gpa, tail);
        }
        return out.toOwnedSlice(gpa);
    }
};

/// Checks arguments; resource limits reject through diagnostics or `dropped`, while allocator failure returns OOM.
pub fn check(gpa: std.mem.Allocator, schema: *const Schema, args: []const u8, o: CheckOptions) Oom!Report {
    var ck = try Checker.init(gpa, o);
    errdefer ck.deinit();
    ck.run(schema, args) catch |e| {
        if (!ck.budget.exhausted) return e;
        ck.dropped +|= 1;
    };
    return ck.report();
}

const Checker = struct {
    budget: *Budget,
    diagnostic_bytes: usize = 0,
    path_omitted: bool = false,
    arena: std.heap.ArenaAllocator,
    o: CheckOptions,
    found: std.ArrayList(Diagnostic) = .empty,
    dropped: u32 = 0,
    path: std.ArrayList(u8) = .empty,

    const Mark = struct { len: usize, omitted: bool };

    fn init(gpa: std.mem.Allocator, o: CheckOptions) Oom!Checker {
        const budget = try Budget.create(gpa, o.max_memory_bytes);
        return .{ .budget = budget, .arena = std.heap.ArenaAllocator.init(budget.allocator()), .o = o };
    }

    fn deinit(ck: *Checker) void {
        ck.arena.deinit();
        ck.budget.destroy();
    }

    fn run(ck: *Checker, schema: *const Schema, args: []const u8) Oom!void {
        if (args.len > ck.o.max_argument_bytes) return ck.add(.resource_limit, "", "ArgumentByteLimitExceeded");
        var fail: json.Failure = undefined;
        const v = json.parseLimited(ck.arena.allocator(), args, .{
            .max_depth = ck.o.max_depth,
            .max_string_bytes = ck.o.max_string_bytes,
            .max_nodes = ck.o.max_nodes,
        }, &fail) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            var buf: [128]u8 = undefined;
            if (e == error.DepthExceeded) {
                const detail = std.fmt.bufPrint(&buf, "nesting deeper than {d} at byte {d}", .{
                    @min(ck.o.max_depth, 128), fail.offset,
                }) catch unreachable;
                return ck.add(.depth_exceeded, "", detail);
            }
            const kind: Kind = switch (e) {
                error.StringLimitExceeded, error.NodeLimitExceeded => .resource_limit,
                else => .malformed_json,
            };
            const detail = std.fmt.bufPrint(&buf, "{s} at byte {d}", .{ @errorName(e), fail.offset }) catch unreachable;
            return ck.add(kind, "", detail);
        };
        try ck.walk(schema.root, v);
    }

    fn report(ck: *Checker) Report {
        return .{ .arena = ck.arena, .budget = ck.budget, .diagnostics = ck.found.items, .dropped = ck.dropped };
    }

    fn add(ck: *Checker, kind: Kind, path: []const u8, detail: []const u8) error{OutOfMemory}!void {
        if (ck.found.items.len >= ck.o.max_diagnostics or
            path.len > ck.o.max_diagnostic_bytes - ck.diagnostic_bytes or
            detail.len > ck.o.max_diagnostic_bytes - ck.diagnostic_bytes - path.len)
        {
            ck.dropped +|= 1;
            return;
        }
        const a = ck.arena.allocator();
        try ck.found.append(a, .{ .kind = kind, .path = try a.dupe(u8, path), .detail = try a.dupe(u8, detail) });
        ck.diagnostic_bytes += path.len + detail.len;
    }

    fn here(ck: *Checker, kind: Kind, detail: []const u8) error{OutOfMemory}!void {
        if (ck.path_omitted) {
            ck.dropped +|= 1;
            return;
        }
        try ck.add(kind, ck.path.items, detail);
    }

    fn enter(ck: *Checker, seg: []const u8) error{OutOfMemory}!Mark {
        const mark = Mark{ .len = ck.path.items.len, .omitted = ck.path_omitted };
        var need: usize = 1;
        for (seg) |b| need += if (b == '~' or b == '/') @as(usize, 2) else 1;
        if (ck.path_omitted or ck.found.items.len >= ck.o.max_diagnostics or
            mark.len > ck.o.max_diagnostic_bytes - ck.diagnostic_bytes or
            need > ck.o.max_diagnostic_bytes - ck.diagnostic_bytes - mark.len)
        {
            ck.path_omitted = true;
            return mark;
        }
        try ck.path.append(ck.arena.allocator(), '/');
        try appendPointer(ck.arena.allocator(), &ck.path, seg);
        return mark;
    }

    fn leave(ck: *Checker, mark: Mark) void {
        ck.path.shrinkRetainingCapacity(mark.len);
        ck.path_omitted = mark.omitted;
    }

    fn walk(ck: *Checker, n: *const Node, v: Value) error{OutOfMemory}!void {
        var buf: [128]u8 = undefined;
        if (n.types != 0 and n.types & typesOf(v) == 0) {
            var types_buf: [96]u8 = undefined;
            const detail = std.fmt.bufPrint(&buf, "expected {s}, got {s}", .{
                typeList(&types_buf, n.types), @tagName(valueType(v)),
            }) catch unreachable;
            return ck.here(.type_mismatch, detail);
        }
        if (n.enum_values) |allowed| {
            for (allowed) |x| {
                if (json.equal(x, v)) break;
            } else {
                const detail = std.fmt.bufPrint(&buf, "not one of {d} allowed values", .{allowed.len}) catch unreachable;
                try ck.here(.enum_mismatch, detail);
            }
        }
        switch (v) {
            .object => |members| try ck.object(n, members),
            .array => |xs| if (n.items) |item| for (xs, 0..) |x, i| {
                var digits: [20]u8 = undefined;
                const mark = try ck.enter(std.fmt.bufPrint(&digits, "{d}", .{i}) catch unreachable);
                defer ck.leave(mark);
                try ck.walk(item, x);
            },
            else => {},
        }
    }

    fn object(ck: *Checker, n: *const Node, members: []const json.Member) error{OutOfMemory}!void {
        for (n.required) |key| {
            if (json.get(members, key) != null) continue;
            const mark = try ck.enter(key);
            defer ck.leave(mark);
            try ck.here(.missing_required, key);
        }
        for (members) |m| {
            const mark = try ck.enter(m.key);
            defer ck.leave(mark);
            const declared = for (n.properties) |p| {
                if (std.mem.eql(u8, p.name, m.key)) break p.node;
            } else null;
            if (declared) |child| {
                try ck.walk(child, m.value);
            } else switch (n.additional) {
                .allow => {},
                .deny => try ck.here(.unexpected_property, m.key),
                .schema => |child| try ck.walk(child, m.value),
            }
        }
    }
};

fn valueType(v: Value) Type {
    return switch (v) {
        .null => .null,
        .bool => .boolean,
        .number => |x| if (lex.Decimal.parse(x).integral()) .integer else .number,
        .string => .string,
        .array => .array,
        .object => .object,
    };
}

/// An integral number is both `integer` and `number`.
fn typesOf(v: Value) u7 {
    const t = valueType(v);
    return if (t == .integer) bitOf(.integer) | bitOf(.number) else bitOf(t);
}

fn typeList(buf: *[96]u8, set: u7) []const u8 {
    var end: usize = 0;
    for (all_types) |t| {
        if (set & bitOf(t) == 0) continue;
        if (end > 0) {
            @memcpy(buf[end..][0..4], " or ");
            end += 4;
        }
        const name = @tagName(t);
        @memcpy(buf[end..][0..name.len], name);
        end += name.len;
    }
    return buf[0..end];
}

/// Compiled schemas by tool name, so a call can be checked by its name.
pub const Tools = struct {
    gpa: std.mem.Allocator,
    map: std.StringArrayHashMapUnmanaged(Schema) = .empty,

    pub fn init(gpa: std.mem.Allocator) Tools {
        return .{ .gpa = gpa };
    }

    pub fn deinit(t: *Tools) void {
        for (t.map.keys(), t.map.values()) |k, *s| {
            t.gpa.free(k);
            s.deinit();
        }
        t.map.deinit(t.gpa);
    }

    pub fn add(t: *Tools, name: []const u8, schema: []const u8, o: CompileOptions, issue: *Issue) !void {
        if (name.len > o.max_string_bytes) {
            issue.set("", "ToolNameLimitExceeded");
            return error.SchemaLimitExceeded;
        }
        if (t.map.contains(name)) return error.DuplicateTool;
        var s = try compile(t.gpa, schema, o, issue);
        errdefer s.deinit();
        const key = try t.gpa.dupe(u8, name);
        errdefer t.gpa.free(key);
        try t.map.put(t.gpa, key, s);
    }

    /// An undeclared name gives one `unknown_tool` diagnostic.
    pub fn check(t: *const Tools, name: []const u8, args: []const u8, o: CheckOptions) Oom!Report {
        if (t.map.getPtr(name)) |s| return guard.check(t.gpa, s, args, o);
        var ck = try Checker.init(t.gpa, o);
        errdefer ck.deinit();
        ck.add(.unknown_tool, "", name) catch |e| {
            if (!ck.budget.exhausted) return e;
            ck.dropped +|= 1;
        };
        return ck.report();
    }
};
