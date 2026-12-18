//! The MCP tune tools against a temporary home: the CLI's JSON, saved profiles, verdicts, confirmed resets, refusals.
const std = @import("std");
const json = @import("json");
const fixture = @import("mcp_fixture.zig");
const tune = @import("mcp_tune.zig");
const tune_catalog = @import("sys").tune_catalog;
const tune_profile = @import("core").tune_profile;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const t = std.testing;

const initialize = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-11-25\",\"capabilities\":{}}}\n";

fn call(a: Allocator, id: i64, tool: []const u8, args: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"tools/call\",\"params\":{{\"name\":\"{s}\",\"arguments\":{s}}}}}\n", .{ id, tool, args });
}

fn session(a: Allocator, home: *const fixture.Home, calls: []const []const u8) ![]Value {
    const ctx = home.context();
    return fixture.exchange(a, &ctx, try std.mem.concat(a, u8, &.{ initialize, try std.mem.concat(a, u8, calls) }));
}

fn structured(v: Value) Value {
    return v.get("result").?.get("structuredContent").?;
}

fn sample(device: []const u8, checkpoint: []const u8, exact: bool) tune_profile.Profile {
    return .{ .device_fingerprint = device, .checkpoint_id = checkpoint, .binary_version = "1.4.0", .baseline_logit_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", .exact_verified = exact, .overrides = &.{.{ .name = "TF_CUDA_SCHED", .value = "spin" }}, .median_gain_pct = 6.5, .measured_at_utc = "2026-12-06T12:00:00Z" };
}

fn expectRefused(got: []const Value, id: i64, says: []const u8) !void {
    const v = fixture.find(got, id).?;
    try t.expect(fixture.isError(v));
    if (!fixture.has(fixture.text(v), says)) {
        std.debug.print("id {d}: {s}\n", .{ id, fixture.text(v) });
        return error.TestUnexpectedResult;
    }
}

test "mcp tune tools: listed with their schemas, choices and hints; only tune_reset is destructive" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var home = try fixture.Home.init(a);
    defer home.deinit();
    const got = try session(a, &home, &.{"{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n"});
    const listed = fixture.find(got, 2).?.get("result").?.get("tools").?.array;
    var seen: usize = 0;
    for (listed) |tool| {
        const name = tool.strField("name").?;
        if (!std.mem.startsWith(u8, name, "tune_")) continue;
        seen += 1;
        const hints = tool.get("annotations").?;
        const reset = std.mem.eql(u8, name, "tune_reset");
        try t.expectEqual(!reset, hints.get("readOnlyHint").?.bool);
        try t.expectEqual(reset, hints.get("destructiveHint").?.bool);
        const schema = tool.get("inputSchema").?;
        try t.expect(!schema.get("additionalProperties").?.bool);
        if (reset) {
            try t.expectEqualStrings("boolean", schema.get("properties").?.get("confirm").?.strField("type").?);
            try t.expectEqualStrings("confirm", schema.get("required").?.array[0].string);
        }
        if (std.mem.eql(u8, name, "tune_catalog")) {
            const backend = schema.get("properties").?.get("backend").?.get("enum").?.array;
            try t.expectEqual(tune.backend_choices.len, backend.len);
            for (tune.backend_choices, backend) |want, have| try t.expectEqualStrings(want, have.string);
            try t.expect(schema.get("required") == null);
        }
    }
    try t.expectEqual(@as(usize, 4), seen);
}

test "mcp tune_catalog: text is tensorfold tune --catalog --json's bytes; structured content is that document" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var home = try fixture.Home.init(a);
    defer home.deinit();
    const got = try session(a, &home, &.{
        try call(a, 2, "tune_catalog", "{}"),
        try call(a, 3, "tune_catalog", "{\"backend\":\"cuda\",\"all\":true}"),
        try call(a, 4, "tune_catalog", "{\"backend\":\"metal\",\"all\":null}"),
        try call(a, 5, "tune_catalog", "{\"backend\":\"rocm\"}"),
        try call(a, 6, "tune_catalog", "{\"all\":\"yes\"}"),
        try call(a, 7, "tune_catalog", "{\"backend\":\"\"}"),
        try call(a, 8, "tune_catalog", "{\"json\":true}"),
    });
    const cases = [_]struct { id: i64, scope: tune_catalog.BackendScope, all: bool }{ .{ .id = 2, .scope = .all, .all = false }, .{ .id = 3, .scope = .cuda, .all = true }, .{ .id = 4, .scope = .metal, .all = false } };
    for (cases) |c| {
        const v = fixture.find(got, c.id).?;
        try t.expect(!fixture.isError(v));
        const want = try tune_catalog.catalogJson(a, c.scope, c.all);
        try t.expectEqualStrings(want, fixture.text(v));
        const doc = switch (try json.parse(a, want)) {
            .ok => |d| d,
            .err => return error.TestUnexpectedResult,
        };
        try t.expect(json.equal(doc, structured(v)));
    }
    for (structured(fixture.find(got, 2).?).get("knobs").?.array) |k| try t.expectEqualStrings("order_preserving", k.strField("exactness").?);
    for (structured(fixture.find(got, 4).?).get("knobs").?.array) |k| {
        const b = k.strField("backend").?;
        try t.expect(std.mem.eql(u8, b, "metal") or std.mem.eql(u8, b, "all"));
    }
    try expectRefused(got, 5, "backend must be one of all, cuda, metal, hip");
    try expectRefused(got, 6, "all must be true or false");
    try expectRefused(got, 7, "backend must be a non-empty string");
    try expectRefused(got, 8, "takes no argument named json");
}

test "mcp tune_show and tune_verify: a saved profile's JSON and the CLI's verdicts; bad ids and paths are refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var home = try fixture.Home.init(a);
    defer home.deinit();
    const exact = sample("sm120-gpu0", "qwen-27b", true);
    try tune_profile.save(a, t.io, home.dir, exact);
    const saved = try tune_profile.profilePath(a, home.dir, "sm120-gpu0", "qwen-27b");
    const loose = try home.path(a, "loose.json");
    try tune_profile.saveAtPath(a, t.io, loose, sample("d", "c", false));
    const junk = try home.path(a, "junk.json");
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = junk, .data = "{not json" });
    const got = try session(a, &home, &.{
        try call(a, 2, "tune_show", "{\"device\":\"sm120-gpu0\",\"checkpoint\":\"qwen-27b\"}"),
        try call(a, 3, "tune_show", "{\"device\":\"sm120-gpu0\",\"checkpoint\":\"other\"}"),
        try call(a, 4, "tune_show", "{\"device\":\"..\",\"checkpoint\":\"qwen-27b\"}"),
        try call(a, 5, "tune_show", "{\"device\":\"sm120-gpu0\"}"),
        try call(a, 6, "tune_verify", try std.fmt.allocPrint(a, "{{\"path\":\"{s}\"}}", .{saved})),
        try call(a, 7, "tune_verify", try std.fmt.allocPrint(a, "{{\"path\":\"{s}\"}}", .{loose})),
        try call(a, 8, "tune_verify", try std.fmt.allocPrint(a, "{{\"path\":\"{s}\"}}", .{junk})),
        try call(a, 9, "tune_verify", "{\"path\":\"relative/profile.json\"}"),
        try call(a, 10, "tune_verify", try std.fmt.allocPrint(a, "{{\"path\":\"{s}/../x.json\"}}", .{home.dir})),
    });
    const shown = fixture.find(got, 2).?;
    try t.expectEqualStrings(try tune_profile.formatJson(a, exact), fixture.text(shown));
    try t.expectEqualStrings("qwen-27b", structured(shown).strField("checkpoint_id").?);
    try t.expect(structured(shown).get("exact_verified").?.bool);
    try expectRefused(got, 3, "cannot load profile (FileNotFound)");
    try expectRefused(got, 4, "invalid device fingerprint or checkpoint id");
    try expectRefused(got, 5, "tune_show needs checkpoint");
    const verdicts = [_]struct { id: i64, path: []const u8, valid: bool, detail: []const u8 }{
        .{ .id = 6, .path = saved, .valid = true, .detail = "ok" },
        .{ .id = 7, .path = loose, .valid = false, .detail = "NotExactVerified" },
        .{ .id = 8, .path = junk, .valid = false, .detail = "MalformedJson" },
    };
    for (verdicts) |c| {
        const v = fixture.find(got, c.id).?;
        try t.expect(!fixture.isError(v));
        try t.expectEqualStrings(try tune_profile.verdictJson(a, .{ .valid = c.valid, .detail = c.detail }, c.path), fixture.text(v));
        try t.expectEqual(c.valid, structured(v).get("valid").?.bool);
    }
    for ([_]i64{ 9, 10 }) |id| try expectRefused(got, id, "path must be an absolute path");
}

test "mcp tune_reset: deletes nothing without confirm true, then one profile, one device and all, as the CLI words it" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var home = try fixture.Home.init(a);
    defer home.deinit();
    for ([_][2][]const u8{ .{ "dev-a", "ck-1" }, .{ "dev-a", "ck-2" }, .{ "dev-b", "ck-1" } }) |p| try tune_profile.save(a, t.io, home.dir, sample(p[0], p[1], true));
    const got = try session(a, &home, &.{
        try call(a, 2, "tune_reset", "{}"),
        try call(a, 3, "tune_reset", "{\"confirm\":false}"),
        try call(a, 4, "tune_reset", "{\"confirm\":\"true\"}"),
        try call(a, 5, "tune_reset", "{\"confirm\":true,\"checkpoint\":\"ck-1\"}"),
        try call(a, 6, "tune_reset", "{\"confirm\":true,\"device\":\"../dev-a\"}"),
        try call(a, 7, "tune_reset", "{\"confirm\":true,\"device\":\"dev-a\",\"checkpoint\":\"ck-1\"}"),
        try call(a, 8, "tune_reset", "{\"confirm\":true,\"device\":\"dev-a\",\"checkpoint\":\"ck-1\"}"),
        try call(a, 9, "tune_reset", "{\"confirm\":true,\"device\":\"dev-a\"}"),
        try call(a, 10, "tune_show", "{\"device\":\"dev-b\",\"checkpoint\":\"ck-1\"}"),
        try call(a, 11, "tune_reset", "{\"confirm\":true}"),
        try call(a, 12, "tune_reset", "{\"confirm\":true}"),
    });
    try expectRefused(got, 2, "tune_reset needs confirm");
    try expectRefused(got, 3, "call it again with confirm set to true");
    try expectRefused(got, 4, "confirm must be true or false");
    try expectRefused(got, 5, "checkpoint needs device");
    try expectRefused(got, 6, "invalid device fingerprint or checkpoint id");
    const answers = [_]struct { id: i64, text: []const u8, removed: bool, scope: []const u8 }{
        .{ .id = 7, .text = "removed: dev-a/ck-1", .removed = true, .scope = "profile" },
        .{ .id = 8, .text = "not found: dev-a/ck-1", .removed = false, .scope = "profile" },
        .{ .id = 9, .text = "removed: dev-a", .removed = true, .scope = "device" },
        .{ .id = 11, .text = "removed: all tune profiles", .removed = true, .scope = "all" },
        .{ .id = 12, .text = "not found: all tune profiles", .removed = false, .scope = "all" },
    };
    for (answers) |c| {
        const v = fixture.find(got, c.id).?;
        try t.expectEqualStrings(c.text, fixture.text(v));
        try t.expectEqual(c.removed, structured(v).get("removed").?.bool);
        try t.expectEqualStrings(c.scope, structured(v).strField("scope").?);
    }
    try t.expect(!fixture.isError(fixture.find(got, 10).?)); // dev-b's profile outlived dev-a's resets
    try t.expectError(error.FileNotFound, tune_profile.load(a, t.io, home.dir, "dev-b", "ck-1"));
}

fn catalogUnderPressure(a: Allocator) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const answer = try tune.catalog(arena.allocator(), "cuda", true);
    try t.expect(answer.get("isError").?.bool == false);
    const bad = try tune.catalog(arena.allocator(), "rocm", false);
    try t.expect(bad.get("isError").?.bool);
}

test "mcp tune_catalog: every allocation failure is OutOfMemory with nothing leaked" {
    try t.checkAllAllocationFailures(t.allocator, catalogUnderPressure, .{});
}
