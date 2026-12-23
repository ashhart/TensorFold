const std = @import("std");
const derive = @import("root.zig");
const FieldMeta = derive.FieldMeta;
const testing = std.testing;

const Backend = enum { cpu, cuda, metal };

const ServeSpec = struct {
    port: u16 = 8080,
    host: []const u8 = "localhost",
    max_context: u32,
    temperature: f32 = 0.7,
    strict: bool = false,
    backend: Backend = .cpu,
    draft_model: ?[]const u8 = null,

    pub const meta = .{
        .port = FieldMeta{ .env = "TEST_PORT", .doc = "Listen port" },
        .host = FieldMeta{ .flag = "--bind", .env = "TEST_HOST", .doc = "Address to bind" },
        .max_context = FieldMeta{ .doc = "Context window in tokens" },
        .temperature = FieldMeta{ .env = "TEST_TEMP", .doc = "Sampling temperature" },
        .strict = FieldMeta{ .env = "TEST_STRICT", .doc = "Refuse | \"lax\" \\ input" },
        .backend = FieldMeta{ .env = "TEST_BACKEND", .doc = "Compute backend" },
        .draft_model = FieldMeta{ .env = "TEST_DRAFT", .doc = "Optional draft model path" },
    };
};

const Knobs = struct {
    offset: i8 = 0,
    scale: f64 = 1.0,
    turbo: ?bool = null,
    budget: ?u8,
    lane: ?Backend = null,
    tag: []const u8 = "",

    pub const meta = .{
        .offset = FieldMeta{ .env = "K_OFFSET" },
        .scale = FieldMeta{ .env = "K_SCALE" },
        .turbo = FieldMeta{ .env = "K_TURBO" },
        .budget = FieldMeta{ .env = "K_BUDGET", .required = true },
        .lane = FieldMeta{ .env = "K_LANE" },
        .tag = FieldMeta{ .env = "K_TAG", .doc = "ctl\x01\ttab\x7f" },
    };
};

const Plain = struct { a: u8 = 1, keep_kv_cache: bool = true, d: ?i16 };

const reject: derive.ParseOptions = .{ .duplicates = .reject };

fn serve(args: []const []const u8) derive.ParseError!ServeSpec {
    return derive.parseArgs(ServeSpec, args);
}

const MapEnv = struct {
    pairs: []const [2][]const u8,
    pub fn get(self: MapEnv, name: []const u8) ?[]const u8 {
        for (self.pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

test "describe derives flags, envs, kinds and required from one struct" {
    const ds = derive.describe(ServeSpec);
    try testing.expectEqual(@as(usize, 7), ds.len);
    const want = [_]struct { []const u8, []const u8, ?[]const u8, derive.FieldKind, []const u8, bool, bool }{
        .{ "port", "--port", "TEST_PORT", .uint, "u16", true, false },
        .{ "host", "--bind", "TEST_HOST", .string, "string", true, false },
        .{ "max_context", "--max-context", null, .uint, "u32", false, true },
        .{ "temperature", "--temperature", "TEST_TEMP", .float, "f32", true, false },
        .{ "strict", "--strict", "TEST_STRICT", .bool, "bool", true, false },
        .{ "backend", "--backend", "TEST_BACKEND", .enum_val, "enum{cpu,cuda,metal}", true, false },
        .{ "draft_model", "--draft-model", "TEST_DRAFT", .optional, "?string", true, false },
    };
    for (want, ds) |w, d| {
        try testing.expectEqualStrings(w[0], d.name);
        try testing.expectEqualStrings(w[1], d.flag);
        if (w[2]) |e| try testing.expectEqualStrings(e, d.env.?) else try testing.expect(d.env == null);
        try testing.expectEqual(w[3], d.kind);
        try testing.expectEqualStrings(w[4], d.type_name);
        try testing.expectEqual(w[5], d.has_default);
        try testing.expectEqual(w[6], d.required);
    }
    try testing.expectEqualStrings("--no-strict", ds[4].negation.?);
    try testing.expect(ds[0].negation == null);
    try testing.expectEqual(derive.FieldKind.string, ds[6].inner);
    try testing.expectEqual(@as(usize, 3), ds[5].choices.len);
    try testing.expectEqualStrings("metal", ds[5].choices[2]);
    const ks = derive.describe(Knobs);
    try testing.expectEqual(derive.FieldKind.int, ks[0].kind);
    try testing.expect(ks[3].required and !ks[2].required);
    try testing.expectEqualStrings("--no-turbo", ks[2].negation.?);
    try testing.expectEqualStrings("?enum{cpu,cuda,metal}", ks[4].type_name);
    try testing.expectEqualStrings("[\"boolean\",\"null\"]", ks[2].json_type);
    try testing.expectEqualStrings("\"integer\"", ks[0].json_type);
}

test "flag and env name validators" {
    for ([_][]const u8{ "--a", "--max-context", "--x2" }) |f| try testing.expect(derive.isValidFlag(f));
    for ([_][]const u8{ "", "-a", "--", "--A", "--a_b", "--a--b", "---a", "--a-", "--a=b" }) |f|
        try testing.expect(!derive.isValidFlag(f));
    for ([_][]const u8{ "A", "_A", "A_1" }) |e| try testing.expect(derive.isValidEnvName(e));
    for ([_][]const u8{ "", "1A", "a", "A-B", "A B" }) |e| try testing.expect(!derive.isValidEnvName(e));
}

test "defaults builds the default instance at comptime" {
    const p = comptime derive.defaults(Plain);
    try testing.expectEqual(@as(u8, 1), p.a);
    try testing.expect(p.keep_kv_cache and p.d == null);
    const k = derive.describe(Plain);
    try testing.expectEqualStrings("--keep-kv-cache", k[1].flag);
    try testing.expectEqualStrings("--no-keep-kv-cache", k[1].negation.?);
    try testing.expect(!k[2].has_default and !k[2].required and k[2].kind == .optional);
    try testing.expect(!(try derive.parseArgs(Plain, &.{"--no-keep-kv-cache"})).keep_kv_cache);
}

test "parseArgs: both value forms, bool negation, enum, optional, float" {
    const s = try serve(&.{
        "--port",         "9000",          "--bind=host.test", "--max-context", "4096", "--strict",
        "--backend=cuda", "--temperature", "1.5",
    });
    try testing.expectEqual(@as(u16, 9000), s.port);
    try testing.expectEqualStrings("host.test", s.host);
    try testing.expectEqual(@as(u32, 4096), s.max_context);
    try testing.expect(s.strict);
    try testing.expectEqual(Backend.cuda, s.backend);
    try testing.expectEqual(@as(f32, 1.5), s.temperature);
    try testing.expect(s.draft_model == null);
    const t = try serve(&.{ "--max-context=1", "--strict", "--no-strict", "--draft-model", "d.gguf" });
    try testing.expect(!t.strict);
    try testing.expectEqualStrings("d.gguf", t.draft_model.?);
    try testing.expectEqual(@as(u16, 8080), t.port);
    try testing.expectEqualStrings("localhost", t.host);
    try testing.expect((try serve(&.{ "--max-context=1", "--strict=1" })).strict);
    try testing.expect(!(try serve(&.{ "--max-context=1", "--strict=false" })).strict);
    try testing.expectEqualStrings("--x", (try serve(&.{ "--max-context=1", "--bind=--x" })).host);
    try testing.expectEqualStrings("", (try serve(&.{ "--max-context=1", "--bind=" })).host);
}

test "parseArgs: signed ints, finite floats only, optional bools" {
    const args: []const []const u8 = &.{ "--offset", "-128", "--scale=-2.5e3", "--budget", "7", "--no-turbo" };
    const k = try derive.parseArgs(Knobs, args);
    try testing.expectEqual(@as(i8, -128), k.offset);
    try testing.expectEqual(@as(f64, -2500), k.scale);
    try testing.expectEqual(@as(?u8, 7), k.budget);
    try testing.expectEqual(@as(?bool, false), k.turbo);
    try testing.expect(k.lane == null);
    try testing.expectEqual(@as(?bool, true), (try derive.parseArgs(Knobs, &.{ "--budget=0", "--turbo" })).turbo);
    for ([_][]const u8{ "nan", "NaN", "inf", "-inf", "1e999", "", "1.5x" }) |bad|
        try testing.expectError(error.InvalidValue, derive.parseArgs(Knobs, &.{ "--budget=0", "--scale", bad }));
    try testing.expectError(error.InvalidValue, serve(&.{ "--max-context=1", "--temperature=1e39" }));
}

test "parseArgs: strict refusals" {
    const E = derive.ParseError;
    const cases = [_]struct { E, []const []const u8 }{
        .{ error.UnknownFlag, &.{ "--max-context=1", "--nope" } },
        .{ error.UnknownFlag, &.{ "--max-context=1", "positional" } },
        .{ error.UnknownFlag, &.{ "--max-context=1", "--" } },
        .{ error.UnknownFlag, &.{ "--max-context=1", "--host=x" } },
        .{ error.UnknownFlag, &.{ "--max-context=1", "--no-port" } },
        .{ error.UnknownFlag, &.{ "--max-context=1", "--strict", "true" } },
        .{ error.UnknownFlag, &.{ "--max-context=1", "-p", "1" } },
        .{ error.MissingValue, &.{"--max-context"} },
        .{ error.MissingValue, &.{ "--port", "--max-context=1" } },
        .{ error.InvalidValue, &.{ "--max-context=1", "--port=65536" } },
        .{ error.InvalidValue, &.{ "--max-context=1", "--port=-1" } },
        .{ error.InvalidValue, &.{ "--max-context=1", "--port=0x10" } },
        .{ error.InvalidValue, &.{"--max-context=4294967296"} },
        .{ error.InvalidValue, &.{ "--max-context=1", "--strict=yes" } },
        .{ error.InvalidValue, &.{ "--max-context=1", "--no-strict=true" } },
        .{ error.InvalidValue, &.{ "--max-context=1", "--backend=CUDA" } },
        .{ error.MissingRequired, &.{} },
        .{ error.MissingRequired, &.{"--port=1"} },
    };
    for (cases) |c| try testing.expectError(c[0], serve(c[1]));
    try testing.expectError(error.InvalidValue, derive.parseArgs(Knobs, &.{"--budget=256"}));
    try testing.expectError(error.InvalidValue, derive.parseArgs(Knobs, &.{"--budget=-0x1"}));
    try testing.expectError(error.MissingRequired, derive.parseArgs(Knobs, &.{"--offset=1"}));
    const p = try derive.parseArgs(Plain, &.{});
    try testing.expect(p.a == 1 and p.keep_kv_cache and p.d == null);
}

test "parseArgs: duplicate policy is last-wins unless rejected" {
    const dup: []const []const u8 = &.{ "--max-context=1", "--port=1", "--port", "2", "--strict", "--no-strict" };
    const s = try serve(dup);
    try testing.expect(s.port == 2 and !s.strict);
    try testing.expectError(error.DuplicateFlag, derive.parseArgsWith(ServeSpec, dup, reject));
    const neg: []const []const u8 = &.{ "--max-context=1", "--strict", "--no-strict" };
    try testing.expectError(error.DuplicateFlag, derive.parseArgsWith(ServeSpec, neg, reject));
    const once = try derive.parseArgsWith(ServeSpec, &.{ "--max-context=1", "--port=3" }, reject);
    try testing.expectEqual(@as(u16, 3), once.port);
    var base = derive.defaults(Plain);
    const again: []const []const u8 = &.{ "--a=5", "--a=6" };
    try testing.expectError(error.DuplicateFlag, derive.parseArgsOnto(Plain, &base, again, reject));
    try testing.expectError(error.InvalidValue, derive.parseArgsOnto(Plain, &base, &.{ "--a=5", "--d=x" }, .{}));
    try testing.expect(base.a == 1 and base.d == null);
}

test "applyEnv reads a fake map and flags layered on top win" {
    var k = Knobs{ .budget = null };
    try derive.applyEnv(Knobs, &k, MapEnv{ .pairs = &.{} });
    try testing.expect(k.offset == 0 and k.turbo == null and k.budget == null);
    const env = MapEnv{ .pairs = &.{
        .{ "K_OFFSET", "-5" },  .{ "K_SCALE", "0.25" }, .{ "K_TURBO", "1" },
        .{ "K_BUDGET", "200" }, .{ "K_LANE", "metal" }, .{ "K_TAG", "hi" },
    } };
    try derive.applyEnv(Knobs, &k, env);
    try testing.expectEqual(@as(i8, -5), k.offset);
    try testing.expectEqual(@as(f64, 0.25), k.scale);
    try testing.expectEqual(@as(?bool, true), k.turbo);
    try testing.expectEqual(@as(?u8, 200), k.budget);
    try testing.expectEqual(@as(?Backend, .metal), k.lane);
    try testing.expectEqualStrings("hi", k.tag);
    for ([_][]const u8{ "0", "true", "false", "1" }, [_]bool{ false, true, false, true }) |raw, want| {
        try derive.applyEnv(Knobs, &k, MapEnv{ .pairs = &.{.{ "K_TURBO", raw }} });
        try testing.expectEqual(@as(?bool, want), k.turbo);
    }
    try derive.parseArgsOnto(Knobs, &k, &.{ "--offset=9", "--no-turbo" }, .{});
    try testing.expect(k.offset == 9 and k.turbo == false and k.budget == 200);
    const bad = [_][2][]const u8{
        .{ "K_OFFSET", "128" }, .{ "K_SCALE", "inf" }, .{ "K_TURBO", "yes" },
        .{ "K_BUDGET", "" },    .{ "K_LANE", "tpu" },  .{ "K_OFFSET", "1.0" },
    };
    for (bad) |pair| {
        try testing.expectError(error.InvalidValue, derive.applyEnv(Knobs, &k, MapEnv{ .pairs = &.{pair} }));
    }
    const partly = MapEnv{ .pairs = &.{ .{ "K_OFFSET", "3" }, .{ "K_SCALE", "nan" } } };
    try testing.expectError(error.InvalidValue, derive.applyEnv(Knobs, &k, partly));
    try testing.expect(k.offset == 9 and k.scale == 0.25 and k.turbo == false);
    var s = derive.defaults(Plain);
    try derive.applyEnv(Plain, &s, MapEnv{ .pairs = &.{.{ "A", "9" }} });
    try testing.expectEqual(@as(u8, 1), s.a);
}

test "renderMarkdownTable golden" {
    var buf: [2048]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try derive.renderMarkdownTable(ServeSpec, &w);
    try testing.expectEqualStrings(
        \\| Field | Flag | Env | Type | Required | Description |
        \\| --- | --- | --- | --- | --- | --- |
        \\| `port` | `--port` | `TEST_PORT` | `u16` | no | Listen port |
        \\| `host` | `--bind` | `TEST_HOST` | `string` | no | Address to bind |
        \\| `max_context` | `--max-context` |  | `u32` | yes | Context window in tokens |
        \\| `temperature` | `--temperature` | `TEST_TEMP` | `f32` | no | Sampling temperature |
        \\| `strict` | `--strict` / `--no-strict` | `TEST_STRICT` | `bool` | no | Refuse &#124; "lax" &#92; input |
        \\| `backend` | `--backend` | `TEST_BACKEND` | `enum{cpu,cuda,metal}` | no | Compute backend |
        \\| `draft_model` | `--draft-model` | `TEST_DRAFT` | `?string` | no | Optional draft model path |
        \\
    , w.buffered());
}

fn markdownOf(comptime S: type, gpa: std.mem.Allocator) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try derive.renderMarkdownTable(S, &out.writer);
    const md = try gpa.dupe(u8, out.written());
    for (md) |c| if (c != '\n' and (c < 0x20 or c == 0x7f)) {
        gpa.free(md);
        return error.RawControlByte;
    };
    return md;
}

test "renderMarkdownTable keeps backslash-pipe, control bytes and HTML as literal text" {
    const cases = .{
        .{ "left\\|right", "left&#92;&#124;right" },
        .{ "tab\tcontrol\x01", "tab&#92;tcontrol&#92;x01" },
        .{ "<em>injected</em>", "&lt;em&gt;injected&lt;/em&gt;" },
    };
    inline for (cases) |case| {
        const S = struct {
            value: u8 = 0,
            pub const meta = .{ .value = FieldMeta{ .doc = case[0] } };
        };
        const md = try markdownOf(S, testing.allocator);
        defer testing.allocator.free(md);
        const row = "\n| `value` | `--value` |  | `u8` | no | " ++ case[1] ++ " |\n";
        try testing.expect(std.mem.endsWith(u8, md, row));
        try testing.expectEqual(@as(usize, 21), std.mem.count(u8, md, "|"));
        try testing.expect(std.mem.indexOfAny(u8, md, "<\\\t\x01") == null);
    }
}

test "renderMarkdownTable escapes Markdown syntax, edge spaces and names a code span cannot hold" {
    const Odd = struct {
        @"a|b\\": u8 = 0,
        @"t`ick": bool = false,
        lane: enum { @"x|y", z } = .z,
        pub const meta = .{
            .@"a|b\\" = FieldMeta{ .flag = "--ab", .doc = " *_[]~`&lt; \x7f " },
            .@"t`ick" = FieldMeta{ .flag = "--tick" },
        };
    };
    const md = try markdownOf(Odd, testing.allocator);
    defer testing.allocator.free(md);
    try testing.expectEqualStrings(
        \\| Field | Flag | Env | Type | Required | Description |
        \\| --- | --- | --- | --- | --- | --- |
        \\| `a\|b\` | `--ab` |  | `u8` | no | &#32;&#42;&#95;&#91;&#93;&#126;&#96;&amp;lt; &#92;x7f&#32; |
        \\| t&#96;ick | `--tick` / `--no-tick` |  | `bool` | no |  |
        \\| `lane` | `--lane` |  | `enum{x\|y,z}` | no |  |
        \\
    , md);
}

fn schemaOf(comptime S: type, gpa: std.mem.Allocator) !std.json.Parsed(std.json.Value) {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try derive.renderJsonSchema(S, &out.writer);
    return std.json.parseFromSlice(std.json.Value, gpa, out.written(), .{});
}

test "renderJsonSchema parses back with exact types, enums, required and escapes" {
    const parsed = try schemaOf(ServeSpec, testing.allocator);
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expectEqualStrings("object", root.get("type").?.string);
    try testing.expectEqual(false, root.get("additionalProperties").?.bool);
    const props = root.get("properties").?.object;
    try testing.expectEqual(@as(usize, 7), props.count());
    const types = [_][2][]const u8{
        .{ "port", "integer" },       .{ "host", "string" },    .{ "max_context", "integer" },
        .{ "temperature", "number" }, .{ "strict", "boolean" }, .{ "backend", "string" },
    };
    for (types) |t| try testing.expectEqualStrings(t[1], props.get(t[0]).?.object.get("type").?.string);
    const port = props.get("port").?.object;
    try testing.expectEqual(@as(i64, 0), port.get("minimum").?.integer);
    try testing.expectEqual(@as(i64, 65535), port.get("maximum").?.integer);
    const draft = props.get("draft_model").?.object.get("type").?.array.items;
    try testing.expectEqualStrings("string", draft[0].string);
    try testing.expectEqualStrings("null", draft[1].string);
    const choices = props.get("backend").?.object.get("enum").?.array.items;
    try testing.expectEqual(@as(usize, 3), choices.len);
    for ([_][]const u8{ "cpu", "cuda", "metal" }, choices) |want, got| {
        try testing.expectEqualStrings(want, got.string);
    }
    const doc = props.get("strict").?.object.get("description").?.string;
    try testing.expectEqualStrings("Refuse | \"lax\" \\ input", doc);
    const req = root.get("required").?.array.items;
    try testing.expectEqual(@as(usize, 1), req.len);
    try testing.expectEqualStrings("max_context", req[0].string);
}

test "renderJsonSchema escapes control bytes and lists null in optional enums" {
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try derive.renderJsonSchema(Knobs, &out.writer);
    try testing.expect(std.mem.indexOf(u8, out.written(), "\"ctl\\u0001\\u0009tab\\u007f\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "\"enum\":[\"cpu\",\"cuda\",\"metal\",null]") != null);
    const parsed = try schemaOf(Knobs, testing.allocator);
    defer parsed.deinit();
    const props = parsed.value.object.get("properties").?.object;
    try testing.expectEqualStrings("ctl\x01\ttab\x7f", props.get("tag").?.object.get("description").?.string);
    try testing.expectEqual(@as(i64, -128), props.get("offset").?.object.get("minimum").?.integer);
    const req = parsed.value.object.get("required").?.array.items;
    try testing.expectEqual(@as(usize, 1), req.len);
    try testing.expectEqualStrings("budget", req[0].string);
    const quoted = derive.escape("a\"b\\c|\n\x1f\x7f", true);
    try testing.expectEqualStrings("\"a\\\"b\\\\c|\\u000a\\u001f\\u007f\"", quoted);
    try testing.expectEqualStrings("a\"b&#92;c&#124;d", derive.escape("a\"b\\c|d", false));
    try testing.expectEqualStrings(derive.jsonSchema(Knobs), out.written());
}
