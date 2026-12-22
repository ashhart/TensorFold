const std = @import("std");
const t = std.testing;
const cli = @import("hive_cli.zig");

test "hive CLI regression: private and malformed literal hosts are refused" {
    for ([_][]const u8{
        "https://10" ++ ".0.0.1", "https://100" ++ ".64.0.1",
        "https://[::::]",         "https://[::100:1]",
        "https://[fd00::1]",
    }) |url| try t.expect(!cli.validRegistryUrl(url));
}

test "hive CLI regression: error text cannot disclose unlabelled URL credentials" {
    const text = try cli.formatStatusHuman(t.allocator, .{
        .last_error = "fetch failed https://alice:opaque-value\x40registry.example/path?session=opaque-value",
    });
    defer t.allocator.free(text);
    try t.expect(std.mem.indexOf(u8, text, "opaque-value") == null);
}

test "hive CLI regression: credentials beyond the display boundary are not partially printed" {
    var url: [700]u8 = @splat('x');
    @memcpy(url[0..8], "https://");
    @memcpy(url[650..][0..18], "\x40registry.example/");
    const text = try cli.formatStatusHuman(t.allocator, .{ .registry_url = &url });
    defer t.allocator.free(text);
    try t.expect(std.mem.indexOf(u8, text, "xxxxxxxxxxxxxxxx") == null);
}

fn refusedUrl(url: []const u8) !void {
    try t.expect(!cli.validRegistryUrl(url));
    try t.expectError(error.InvalidRegistryUrl, cli.parse(&.{ "config", "--registry-url", url }));
}

test "hive CLI security: URL corpus rejects literal private reserved and ambiguous addresses" {
    const bad = [_][]const u8{
        "https://0" ++ ".0.0.0",            "https://10" ++ ".255.255.255",  "https://100" ++ ".64.0.1",
        "https://100" ++ ".127.255.255",    "https://127" ++ ".0.0.2",       "https://169" ++ ".254.1.1",
        "https://172" ++ ".16.0.1",         "https://172" ++ ".31.255.255",  "https://192" ++ ".168.1.1",
        "https://192" ++ ".0.8.1",          "https://192" ++ ".88.99.1",     "https://198" ++ ".18.0.1",
        "https://198" ++ ".19.255.255",     "https://198" ++ ".51.100.1",    "https://203" ++ ".0.113.1",
        "https://224" ++ ".0.0.1",          "https://255" ++ ".255.255.255", "https://2130706433",
        "https://0x7f000001",               "https://0x7f.0.0.1",            "https://0177" ++ ".0.0.1",
        "https://127.1",                    "https://1.2.3",                 "https://1" ++ ".2.3.256",
        "https://[::]",                     "https://[::2]",                 "https://[::100:1]",
        "https://[fc00::1]",                "https://[fd00::1]",             "https://[fe80::1]",
        "https://[fec0::1]",                "https://[ff02::1]",             "https://[2001:db8::1]",
        "https://[64:ff9b::1]",             "https://[2002:7f00:1::]",       "https://[2001:0000::1]",
        "https://[::ffff:127" ++ ".0.0.1]", "https://[::ffff:7f00:1]",       "https://[::ffff:c0a8:101]",
        "https://[:::]",                    "https://[:]",                   "https://[1:2:3]",
        "https://[1:2:3:4:5:6:7:8:9]",      "https://[[::1]]",               "https://[::1]suffix",
        "https://[::1",                     "https://::1",                   "https://[fe80::1%lo]",
    };
    for (bad) |url| try refusedUrl(url);
}

test "hive CLI security: URL syntax and names cannot bypass scheme host or port boundaries" {
    const bad = [_][]const u8{
        "http://localhost.evil.com",        "https://localhost.evil.com",    "https://sub.localhost",         "https://a.local",
        "https://metadata.google.internal", "https://router.home",           "https://node.lan",              "https://singlelabel",
        "https://host.example.",            "https://localhost.",            "https://0xname.example",        "https://host.1com",
        "http://host.example",              "HtTp://host.example",           "http://[0:0:0:0:0:0:0:1]",      "https://[0:0:0:0:0:0:0:1]",
        "http://8" ++ ".8.8.8",             "https://host.example:",         "https://host.example:0",        "https://host.example:00000",
        "https://host.example:65536",       "https://host.example:999999",   "https://host.example:-1",       "https://host.example:+1",
        "https://host.example:0x50",        "https://host.example:1_0",      "https://host.example:1:2",      "https://[::1]:",
        "https://[::1]:65536",              "https:///path",                 "https://:443",                  "https://user\x40host.example",
        "https://u:p\x40host.example",      "https://host.example?x=opaque", "https://host.example/#frag",    "https://host.example/a/../b",
        "https://host.example/a/./b",       "https://host.example/a\\b",     "https://host.example/%2e%2e",   "https://host.example%2f.evil",
        "https://host.example/\x00",        "https://host.example/\x7f",     "https://host.example/\x1b[31m", "https://host.example/\xff",
        " https://host.example",            "https://host.example ",
    };
    for (bad) |url| try refusedUrl(url);
    const good = [_][]const u8{
        "https://registry.example/v1", "HTTPS://Registry.Example:65535/base_path-1~x",
        "http://localhost",            "HtTp://LOCALHOST:8080/v1",
        "http://127" ++ ".0.0.1:1",    "http://[::1]:65535",
        "https://8" ++ ".8.8.8",       "https://[2001:4860::8888]/v1",
    };
    for (good) |url| try t.expect(cli.validRegistryUrl(url));
}

test "hive CLI security: every control byte is refused in parsed values" {
    for (0..256) |n| {
        if (n >= 0x20 and n < 0x7f) continue;
        const field = [_]u8{ 'a', @intCast(n), 'b' };
        for ([_][]const u8{ "--chip", "--arch", "--backend" }) |flag|
            try t.expectError(error.InvalidFilter, cli.parse(&.{ "sync", flag, &field }));
        for ([_][]const u8{ "verify", "publish" }) |command|
            try t.expectError(error.InvalidGenomeId, cli.parse(&.{ command, &field }));
        var url: [64]u8 = undefined;
        const text = try std.fmt.bufPrint(&url, "https://registry.example/{s}", .{field});
        try refusedUrl(text);
    }
    for ([_][]const u8{ "\x1b[31mred", "\x1b]8;;https://evil.example\x07link", "x\ny", "x\ry", "x\x00y" }) |field| {
        try t.expectError(error.InvalidFilter, cli.parse(&.{ "sync", "--chip", field }));
        try t.expectError(error.InvalidGenomeId, cli.parse(&.{ "verify", field }));
    }
}

test "hive CLI security: empty argv flags duplicates toggles and canonical decimals are strict" {
    try t.expectError(error.MissingCommand, cli.parseArgv(&.{}));
    try t.expectError(error.MissingCommand, cli.parseArgv(&.{"program"}));
    try t.expectError(error.MissingCommand, cli.parseArgv(&.{""}));
    try t.expectError(error.UnknownCommand, cli.parse(&.{""}));
    for ([_][]const u8{ "--publish=--verify", "--idle-cadence-s=--publish", "--registry-url=--verify" }) |flag|
        try t.expectError(error.UnknownFlag, cli.parse(&.{ "config", flag }));
    for ([_][]const u8{ "--chip=--arch", "--arch=--backend", "--backend=" }) |flag|
        try t.expectError(error.UnknownFlag, cli.parse(&.{ "sync", flag }));
    for ([_][]const u8{ "--chip", "--arch", "--backend" }) |flag| {
        try t.expectError(error.MissingFlagValue, cli.parse(&.{ "sync", flag }));
        try t.expectError(error.MissingFlagValue, cli.parse(&.{ "sync", flag, "--other" }));
        try t.expectError(error.InvalidFilter, cli.parse(&.{ "sync", flag, "" }));
        try t.expectError(error.DuplicateFlag, cli.parse(&.{ "sync", flag, "a", flag, "b" }));
    }
    for ([_][]const u8{ "--publish", "--verify" }) |flag| {
        for ([_][]const u8{ "ON", "OFF", "1", "true", "false", "", " on", "off ", "on\n", "on\x00" }) |value|
            try t.expectError(error.InvalidToggle, cli.parse(&.{ "config", flag, value }));
        try t.expectError(error.DuplicateFlag, cli.parse(&.{ "config", flag, "off", flag, "on" }));
    }
    const invalid = [_][]const u8{ "", "02", "00200", "+200", "-200", "0xc8", "2_00", "200.0", " 200", "200 ", "200\x00", "4294967296", "18446744073709551616" };
    for (invalid) |value| {
        try t.expectError(error.InvalidCadence, cli.parse(&.{ "config", "--idle-cadence-s", value }));
        try t.expectError(error.InvalidThermalBudget, cli.parse(&.{ "config", "--thermal-budget-ms", value }));
    }
    for ([_][]const u8{ "--idle-cadence-s", "--thermal-budget-ms", "--registry-url", "--publish", "--verify" }) |flag|
        try t.expectError(error.MissingFlagValue, cli.parse(&.{ "config", flag, "--other" }));
}

test "hive CLI security: positional option separator covers the entire genome ID grammar" {
    for ([_][]const u8{ "verify", "publish" }) |command| {
        const parsed = try cli.parse(&.{ command, "--", "--genome-id" });
        const id = switch (parsed) {
            .verify => |value| value,
            .publish => |value| value,
            else => unreachable,
        };
        try t.expectEqualStrings("--genome-id", id);
        try t.expectError(error.UnknownFlag, cli.parse(&.{ command, "--genome-id" }));
        try t.expectError(error.MissingArgument, cli.parse(&.{ command, "--" }));
        try t.expectError(error.InvalidGenomeId, cli.parse(&.{ command, "--", "--flag=--other" }));
        try t.expectError(error.UnexpectedArgument, cli.parse(&.{ command, "--", "one", "two" }));
    }
}

fn safeOutput(status: cli.Status) !void {
    const human = try cli.formatStatusHuman(t.allocator, status);
    defer t.allocator.free(human);
    for (human) |c| try t.expect(c == '\n' or (c >= 0x20 and c <= 0x7e));
    const json = try cli.formatStatusJson(t.allocator, status);
    defer t.allocator.free(json);
    for (json) |c| try t.expect(c >= 0x20 and c <= 0x7e);
    const parsed = try std.json.parseFromSlice(cli.Status, t.allocator, json, .{});
    defer parsed.deinit();
    try t.expectEqual(status.ticks, parsed.value.ticks);
    try t.expectEqual(status.spent_ms_this_window, parsed.value.spent_ms_this_window);
}

test "hive CLI security: status masks unknown details and retains only trusted codes and validated origins" {
    const hostile = [_][]const u8{
        "Authorization: Basic opaque-value",                                   "Author\x1b[31mization: Basic opaque-value",
        "Author\x00ization: opaque-value",                                     "password=opaque-value",
        "api_key=opaque-value",                                                "opaque-value before token",
        "https://user:opaque-value\x40registry.example/?session=opaque-value", "\x1b]0;opaque-value\x07",
        "\x9b31mopaque-value",                                                 "opaque-value\r\nforged-header",
        "bad \"quote\" and \\slash\x0aline\xff",
    };
    for (hostile) |value| {
        const status: cli.Status = .{ .last_error = value, .registry_url = value };
        try safeOutput(status);
        const human = try cli.formatStatusHuman(t.allocator, status);
        defer t.allocator.free(human);
        const json = try cli.formatStatusJson(t.allocator, status);
        defer t.allocator.free(json);
        try t.expect(std.mem.indexOf(u8, human, "opaque-value") == null);
        try t.expect(std.mem.indexOf(u8, json, "opaque-value") == null);
    }
    for ([_][]const u8{ "SignatureInvalid", "HiveDisabled", "OutOfMemory", "Timeout" }) |known| {
        const json = try cli.formatStatusJson(t.allocator, .{ .last_error = known });
        defer t.allocator.free(json);
        const parsed = try std.json.parseFromSlice(cli.Status, t.allocator, json, .{});
        defer parsed.deinit();
        try t.expectEqualStrings(known, parsed.value.last_error);
    }
    const json = try cli.formatStatusJson(t.allocator, .{
        .registry_url = "HTTPS://alice:opaque-value\x40Registry.Example:443/opaque-value?session=opaque-value#opaque-value",
    });
    defer t.allocator.free(json);
    const parsed = try std.json.parseFromSlice(cli.Status, t.allocator, json, .{});
    defer parsed.deinit();
    try t.expectEqualStrings("https://Registry.Example:443", parsed.value.registry_url);
    try t.expect(std.mem.indexOf(u8, json, "opaque-value") == null);
}

test "hive CLI security: arbitrary bytes and maximum integers always produce valid bounded JSON" {
    var bytes: [256]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(i);
    for (0..bytes.len + 1) |len| try safeOutput(.{
        .registry_url = bytes[0..len],
        .last_error = bytes[0..len],
        .ticks = std.math.maxInt(u64),
        .spent_ms_this_window = std.math.maxInt(u64),
        .consecutive_failures = std.math.maxInt(u32),
        .idle_cadence_s = std.math.maxInt(u32),
    });
    const marker_bytes: [64]u8 = @splat('a');
    const json = try cli.formatStatusJson(t.allocator, .{ .last_error = &marker_bytes });
    defer t.allocator.free(json);
    try t.expect(std.mem.indexOf(u8, json, "aaaaaaaaaaaaaaaa") == null);
}

fn allocationScenario(a: std.mem.Allocator) !void {
    const statuses = [_]cli.Status{ .{}, .{
        .registry_url = "https://alice:opaque-value\x40registry.example/path?x=opaque-value",
        .last_error = "Authorization: Basic opaque-value",
        .ticks = std.math.maxInt(u64),
    }, .{ .registry_url = "http://localhost/path", .last_error = "SignatureInvalid" } };
    for (statuses) |status| {
        const human = try cli.formatStatusHuman(a, status);
        defer a.free(human);
        const json = try cli.formatStatusJson(a, status);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(cli.Status, a, json, .{});
        defer parsed.deinit();
    }
}

test "hive CLI security: every status allocation failure frees all partial output" {
    try t.checkAllAllocationFailures(t.allocator, allocationScenario, .{});
}

test "hive CLI security: help and static errors never reflect hostile argument bytes" {
    const payload = "opaque-value\x1b]0;title\x07\r\nAuthorization";
    const args = [_][]const u8{payload};
    if (cli.parse(&args)) |_| return error.ExpectedFailure else |err| {
        const text = cli.formatError(err);
        try t.expect(std.mem.indexOf(u8, text, "opaque-value") == null);
        try t.expect(std.mem.indexOf(u8, text, "Authorization") == null);
    }
    try t.expectEqualStrings("error: invalid command line", cli.formatError(error.OpaqueCallerInput));
    try t.expect(std.mem.indexOf(u8, cli.formatHelp(), "opaque-value") == null);
}
