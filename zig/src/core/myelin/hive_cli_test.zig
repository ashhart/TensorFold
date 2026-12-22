const std = @import("std");
const hive_cli = @import("hive_cli.zig");
const Command = hive_cli.Command;

fn expectTag(cmd: Command, tag: std.meta.Tag(Command)) !void {
    try std.testing.expectEqual(tag, std.meta.activeTag(cmd));
}

test "parses every subcommand, option and positional id" {
    const st = try hive_cli.parse(&.{ "status", "--json" });
    try expectTag(st, .status);
    try std.testing.expect(st.status.json);

    const st_plain = try hive_cli.parse(&.{"status"});
    try expectTag(st_plain, .status);
    try std.testing.expect(!st_plain.status.json);

    try expectTag(try hive_cli.parse(&.{"enable"}), .enable);
    try expectTag(try hive_cli.parse(&.{"disable"}), .disable);
    try expectTag(try hive_cli.parse(&.{"help"}), .help);

    const cfg = try hive_cli.parse(&.{
        "config",
        "--registry-url",
        "https://hive.tensorfold.example/v1",
        "--idle-cadence-s",
        "30",
        "--thermal-budget-ms",
        "1500",
        "--publish",
        "on",
        "--verify",
        "off",
    });
    try expectTag(cfg, .config);
    try std.testing.expectEqualStrings("https://hive.tensorfold.example/v1", cfg.config.registry_url.?);
    try std.testing.expectEqual(@as(u32, 30), cfg.config.idle_cadence_s.?);
    try std.testing.expectEqual(@as(u32, 1500), cfg.config.thermal_budget_ms_per_min.?);
    try std.testing.expectEqual(true, cfg.config.publish.?);
    try std.testing.expectEqual(false, cfg.config.verify.?);

    const empty_cfg = try hive_cli.parse(&.{"config"});
    try expectTag(empty_cfg, .config);
    try std.testing.expect(empty_cfg.config.registry_url == null);
    try std.testing.expect(empty_cfg.config.idle_cadence_s == null);
    try std.testing.expect(empty_cfg.config.thermal_budget_ms_per_min == null);
    try std.testing.expect(empty_cfg.config.publish == null);
    try std.testing.expect(empty_cfg.config.verify == null);

    const synced = try hive_cli.parse(&.{ "sync", "--chip", "apple-m5-max", "--arch", "arm64", "--backend", "metal" });
    try expectTag(synced, .sync);
    try std.testing.expectEqualStrings("apple-m5-max", synced.sync.chip.?);
    try std.testing.expectEqualStrings("arm64", synced.sync.arch.?);
    try std.testing.expectEqualStrings("metal", synced.sync.backend.?);

    const verify = try hive_cli.parse(&.{ "verify", "genome_Abc-09" });
    try expectTag(verify, .verify);
    try std.testing.expectEqualStrings("genome_Abc-09", verify.verify);

    const publish = try hive_cli.parse(&.{ "publish", "genome_Abc-09" });
    try expectTag(publish, .publish);
    try std.testing.expectEqualStrings("genome_Abc-09", publish.publish);

    const argv = try hive_cli.parseArgv(&.{ "myelin-hive", "status" });
    try expectTag(argv, .status);
    try std.testing.expectError(error.MissingCommand, hive_cli.parseArgv(&.{}));
}

test "enforces config numeric bounds and on/off toggles" {
    for ([_][]const u8{ "2", "600" }) |value| {
        const args = [_][]const u8{ "config", "--idle-cadence-s", value };
        const cmd = try hive_cli.parse(&args);
        try std.testing.expectEqual(@as(u32, try std.fmt.parseInt(u32, value, 10)), cmd.config.idle_cadence_s.?);
    }
    for ([_][]const u8{ "200", "60000" }) |value| {
        const args = [_][]const u8{ "config", "--thermal-budget-ms", value };
        const cmd = try hive_cli.parse(&args);
        try std.testing.expectEqual(@as(u32, try std.fmt.parseInt(u32, value, 10)), cmd.config.thermal_budget_ms_per_min.?);
    }
    for ([_][]const u8{ "1", "601", "0", "999999", "-2", "2.5", "+2", "abc", "" }) |value| {
        const args = [_][]const u8{ "config", "--idle-cadence-s", value };
        try std.testing.expectError(error.InvalidCadence, hive_cli.parse(&args));
    }
    for ([_][]const u8{ "199", "60001", "0", "999999", "-1", "60000.0", "+200", "abc", "" }) |value| {
        const args = [_][]const u8{ "config", "--thermal-budget-ms", value };
        try std.testing.expectError(error.InvalidThermalBudget, hive_cli.parse(&args));
    }
    const on = try hive_cli.parse(&.{ "config", "--publish", "on", "--verify", "on" });
    try std.testing.expectEqual(true, on.config.publish.?);
    try std.testing.expectEqual(true, on.config.verify.?);
    const off = try hive_cli.parse(&.{ "config", "--publish", "off", "--verify", "off" });
    try std.testing.expectEqual(false, off.config.publish.?);
    try std.testing.expectEqual(false, off.config.verify.?);
    for ([_][]const u8{ "yes", "no", "ON", "Off", "1", "" }) |value| {
        const args = [_][]const u8{ "config", "--publish", value };
        try std.testing.expectError(error.InvalidToggle, hive_cli.parse(&args));
    }
}

test "rejects unknown flags, missing values and stray arguments" {
    try std.testing.expectError(error.MissingCommand, hive_cli.parse(&.{}));
    try std.testing.expectError(error.UnknownCommand, hive_cli.parse(&.{"bogus"}));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "status", "--xml" }));
    try std.testing.expectError(error.DuplicateFlag, hive_cli.parse(&.{ "status", "--json", "--json" }));
    try std.testing.expectError(error.UnexpectedArgument, hive_cli.parse(&.{ "status", "extra" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "enable", "--json" }));
    try std.testing.expectError(error.UnexpectedArgument, hive_cli.parse(&.{ "disable", "extra" }));
    try std.testing.expectError(error.UnexpectedArgument, hive_cli.parse(&.{ "help", "extra" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "config", "--bogus" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "config", "--bogus", "x" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "config", "--" }));
    try std.testing.expectError(error.MissingFlagValue, hive_cli.parse(&.{ "config", "--registry-url" }));
    try std.testing.expectError(error.MissingFlagValue, hive_cli.parse(&.{ "config", "--registry-url", "--publish", "on" }));
    try std.testing.expectError(error.DuplicateFlag, hive_cli.parse(&.{ "config", "--idle-cadence-s", "5", "--idle-cadence-s", "6" }));
    try std.testing.expectError(error.UnexpectedArgument, hive_cli.parse(&.{ "config", "value" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "sync", "--bogus", "x" }));
    try std.testing.expectError(error.MissingFlagValue, hive_cli.parse(&.{ "sync", "--chip" }));
    try std.testing.expectError(error.DuplicateFlag, hive_cli.parse(&.{ "sync", "--chip", "a", "--chip", "b" }));
    try std.testing.expectError(error.MissingArgument, hive_cli.parse(&.{"verify"}));
    try std.testing.expectError(error.MissingArgument, hive_cli.parse(&.{"publish"}));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "verify", "--json" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "publish", "--json" }));
    try std.testing.expectError(error.UnexpectedArgument, hive_cli.parse(&.{ "verify", "a", "b" }));
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&.{ "verify", "a", "--json" }));
}

test "validates genome ids strictly without traversal or control bytes" {
    try std.testing.expect(hive_cli.validGenomeId("a"));
    try std.testing.expect(hive_cli.validGenomeId("Abc_09-z"));
    var id64: [64]u8 = undefined;
    @memset(&id64, 'a');
    try std.testing.expect(hive_cli.validGenomeId(&id64));
    try std.testing.expect(!hive_cli.validGenomeId(""));
    var id65: [65]u8 = undefined;
    @memset(&id65, 'a');
    try std.testing.expect(!hive_cli.validGenomeId(&id65));
    try std.testing.expect(!hive_cli.validGenomeId("a/b"));
    try std.testing.expect(!hive_cli.validGenomeId(".."));
    try std.testing.expect(!hive_cli.validGenomeId("a.b"));
    try std.testing.expect(!hive_cli.validGenomeId("a b"));
    try std.testing.expect(!hive_cli.validGenomeId("a\x00b"));
    try std.testing.expect(!hive_cli.validGenomeId("a\nb"));
    try std.testing.expect(!hive_cli.validGenomeId("a\x40b"));
    const bad = [_][]const u8{ "..", "bad/id", "bad.id", "bad\x7f" };
    for (bad) |id| {
        try std.testing.expectError(error.InvalidGenomeId, hive_cli.parse(&.{ "verify", id }));
        try std.testing.expectError(error.InvalidGenomeId, hive_cli.parse(&.{ "publish", id }));
    }
}

test "validates registry urls and refuses traversal and credentials" {
    const good = [_][]const u8{
        "https://hive.tensorfold.example",
        "https://hive.tensorfold.example/v1",
        "https://hive.tensorfold.example:8443/a/b_c-d~e",
        "https://[2001:4860::1]/v1",
        "http://localhost:8080/v1",
        "http://[::1]/v1",
    };
    for (good) |url| {
        const args = [_][]const u8{ "config", "--registry-url", url };
        try std.testing.expect((try hive_cli.parse(&args)).config.registry_url != null);
    }
    const bad = [_][]const u8{
        "",
        "http://hive.tensorfold.example/v1",
        "ftp://hive.tensorfold.example",
        "https://",
        "https://hive.tensorfold.example/\x01",
        "https://hive.tensorfold.example/a\\b",
        "https://user\x40hive.tensorfold.example/v1",
        "https://hive.tensorfold.example/?token=abc",
        "https://hive.tensorfold.example/#frag",
        "https://hive.tensorfold.example/../etc",
        "https://hive.tensorfold.example/a/..",
        "https://hive.tensorfold.example/./a",
        "https://hive.tensorfold.example/%2e%2e/etc",
        "https://-bad.example/v1",
        "https://bad-.example/v1",
        "https://a..b.example/v1",
        "https://hive.tensorfold.example:99999/v1",
        "https://hive.tensorfold.example:0/v1",
    };
    for (bad) |url| {
        const args = [_][]const u8{ "config", "--registry-url", url };
        try std.testing.expectError(error.InvalidRegistryUrl, hive_cli.parse(&args));
    }
    var long_url: [513]u8 = undefined;
    const prefix = "https://hive.tensorfold.example/";
    @memcpy(long_url[0..prefix.len], prefix);
    @memset(long_url[prefix.len..], 'a');
    const long_args = [_][]const u8{ "config", "--registry-url", long_url[0..] };
    try std.testing.expectError(error.InvalidRegistryUrl, hive_cli.parse(&long_args));
}

test "validates sync filter values" {
    const good = [_][]const u8{ "apple-m5-max", "x86_64", "arm64+v8", "gpu.v1", "metal" };
    for (good) |value| {
        const args = [_][]const u8{ "sync", "--chip", value };
        try std.testing.expect((try hive_cli.parse(&args)).sync.chip != null);
    }
    const bad = [_][]const u8{ "", "../x", "a/b", "a..b", "a b", "a\x00b", "a\x40b" };
    for (bad) |value| {
        const args = [_][]const u8{ "sync", "--arch", value };
        try std.testing.expectError(error.InvalidFilter, hive_cli.parse(&args));
    }
    var long_filter: [65]u8 = undefined;
    @memset(&long_filter, 'a');
    const long_args = [_][]const u8{ "sync", "--backend", &long_filter };
    try std.testing.expectError(error.InvalidFilter, hive_cli.parse(&long_args));
}

test "human status renders state and redacts credentials and tokens" {
    const default_text = try hive_cli.formatStatusHuman(std.testing.allocator, .{});
    defer std.testing.allocator.free(default_text);
    try std.testing.expect(std.mem.indexOf(u8, default_text, "enabled: off") != null);
    try std.testing.expect(std.mem.indexOf(u8, default_text, "verify: on") != null);
    try std.testing.expect(std.mem.indexOf(u8, default_text, "registry_url: (none)") != null);
    try std.testing.expect(std.mem.indexOf(u8, default_text, "last_error: (none)") != null);

    const status: hive_cli.Status = .{
        .enabled = true,
        .publish_enabled = true,
        .verify_enabled = false,
        .registry_url = "https://user:secret-pass\x40hive.tensorfold.example/v1?token=topsecret",
        .idle_cadence_s = 45,
        .thermal_budget_ms_per_min = 2500,
        .spent_ms_this_window = 400,
        .consecutive_failures = 2,
        .next_backoff_s = 8,
        .ticks = 10,
        .syncs = 4,
        .verifications = 7,
        .votes = 3,
        .promotions = 2,
        .publications = 1,
        .last_error = "sync failed Authorization: Bearer tok-123\x01",
    };
    const text = try hive_cli.formatStatusHuman(std.testing.allocator, status);
    defer std.testing.allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "enabled: on") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "publish: on") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "verify: off") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "registry_url: https://hive.tensorfold.example\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "idle_cadence_s: 45") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "thermal_budget_ms_per_min: 2500") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "last_error: [redacted]\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "secret-pass") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "topsecret") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "tok-123") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "user") == null);
}

test "JSON status escapes strings, redacts secrets and round-trips" {
    const status: hive_cli.Status = .{
        .enabled = true,
        .publish_enabled = false,
        .verify_enabled = true,
        .registry_url = "https://user:secret-pass\x40hive.tensorfold.example/v1?token=topsecret",
        .idle_cadence_s = 45,
        .thermal_budget_ms_per_min = 2500,
        .spent_ms_this_window = 400,
        .consecutive_failures = 2,
        .next_backoff_s = 8,
        .ticks = 10,
        .syncs = 4,
        .verifications = 7,
        .votes = 3,
        .promotions = 2,
        .publications = 1,
        .last_error = "bad \"quote\" and \\slash\x0aline\xff",
    };
    const json = try hive_cli.formatStatusJson(std.testing.allocator, status);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "quote") == null);
    try std.testing.expect(std.mem.indexOf(u8, json, "slash") == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, json, '\n') == null);
    try std.testing.expect(std.mem.indexOf(u8, json, "secret-pass") == null);
    try std.testing.expect(std.mem.indexOf(u8, json, "topsecret") == null);

    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("enabled").?.bool);
    try std.testing.expect(!obj.get("publish_enabled").?.bool);
    try std.testing.expect(obj.get("verify_enabled").?.bool);
    try std.testing.expectEqualStrings("https://hive.tensorfold.example", obj.get("registry_url").?.string);
    try std.testing.expectEqual(@as(i64, 45), obj.get("idle_cadence_s").?.integer);
    try std.testing.expectEqual(@as(i64, 2500), obj.get("thermal_budget_ms_per_min").?.integer);
    try std.testing.expectEqual(@as(i64, 400), obj.get("spent_ms_this_window").?.integer);
    try std.testing.expectEqual(@as(i64, 2), obj.get("consecutive_failures").?.integer);
    try std.testing.expectEqual(@as(i64, 8), obj.get("next_backoff_s").?.integer);
    try std.testing.expectEqual(@as(i64, 10), obj.get("ticks").?.integer);
    try std.testing.expectEqual(@as(i64, 4), obj.get("syncs").?.integer);
    try std.testing.expectEqual(@as(i64, 7), obj.get("verifications").?.integer);
    try std.testing.expectEqual(@as(i64, 3), obj.get("votes").?.integer);
    try std.testing.expectEqual(@as(i64, 2), obj.get("promotions").?.integer);
    try std.testing.expectEqual(@as(i64, 1), obj.get("publications").?.integer);
    try std.testing.expectEqualStrings("[redacted]", obj.get("last_error").?.string);

    const default_json = try hive_cli.formatStatusJson(std.testing.allocator, .{});
    defer std.testing.allocator.free(default_json);
    const default_parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, default_json, .{});
    defer default_parsed.deinit();
    try std.testing.expectEqualStrings("", default_parsed.value.object.get("registry_url").?.string);
    try std.testing.expectEqualStrings("", default_parsed.value.object.get("last_error").?.string);
}

test "help and formatted errors never echo supplied secrets" {
    const help = hive_cli.formatHelp();
    try std.testing.expect(std.mem.indexOf(u8, help, "status [--json]") != null);
    try std.testing.expect(std.mem.indexOf(u8, help, "verify GENOME_ID") != null);
    try std.testing.expect(std.mem.indexOf(u8, help, "2..600") != null);
    try std.testing.expect(std.mem.indexOf(u8, help, "200..60000") != null);
    try std.testing.expect(std.mem.indexOfScalar(u8, help, 0x40) == null);

    const secret = "sk-live-secret-value";
    const args = [_][]const u8{ "status", "--token=sk-live-secret-value" };
    try std.testing.expectError(error.UnknownFlag, hive_cli.parse(&args));
    const msg = hive_cli.formatError(error.UnknownFlag);
    try std.testing.expect(std.mem.indexOf(u8, msg, secret) == null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "token") == null);

    const errors = [_]anyerror{
        error.MissingCommand,   error.UnknownCommand,  error.UnknownFlag,
        error.MissingFlagValue, error.MissingArgument, error.UnexpectedArgument,
        error.DuplicateFlag,    error.InvalidGenomeId, error.InvalidRegistryUrl,
        error.InvalidFilter,    error.InvalidCadence,  error.InvalidThermalBudget,
        error.InvalidToggle,
    };
    for (errors) |err| {
        const text = hive_cli.formatError(err);
        try std.testing.expect(text.len > 0);
        try std.testing.expect(std.mem.indexOf(u8, text, secret) == null);
        try std.testing.expect(std.mem.indexOf(u8, text, "sk-live") == null);
    }
}

test {
    _ = @import("hive_cli_security_test.zig");
}
