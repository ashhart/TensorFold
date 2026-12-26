//! Myelin's server side: every switch off by default, Day-0 only on its own flag, install only for an admin key.
const std = @import("std");
const builtin = @import("builtin");
const cli = @import("cli.zig");
const api = @import("engine_api");
const myelin_opts = @import("myelin_build_options");
const t = std.testing;

test "myelin server: Mode A refuses all five extension-only CLI switches; Mode B parses them off by default" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const parsed_plain = try cli.parse(a, &.{"m"}, &u);
    try t.expect(!parsed_plain.allow_myelin_install);
    const plain = try cli.request(a, "d", "gemma2", parsed_plain);
    try t.expect(!plain.myelin and !plain.myelin_day0 and plain.myelin_cache_dir == null and !plain.myelin_no_cache);

    if (comptime !myelin_opts.enabled) {
        const refused_cases = [_][]const []const u8{
            &.{ "m", "--myelin" },
            &.{ "m", "--myelin-no-cache" },
            &.{ "m", "--myelin-cache-dir", "/tmp/myelin" },
            &.{ "m", "--myelin-day0" },
            &.{ "m", "--allow-myelin-install" },
        };
        for (refused_cases) |argv| {
            u = .{};
            try t.expectError(error.Usage, cli.parse(a, argv, &u));
            try t.expect(std.mem.indexOf(u8, u.message, "-Dmyelin=true") != null);
            try t.expect(std.mem.indexOf(u8, u.message, "--with-myelin") != null);
        }
        return;
    }

    if (builtin.os.tag != .macos and builtin.os.tag != .linux) {
        try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--allow-myelin-install" }, &u));
        return t.expectError(error.Usage, cli.parse(a, &.{ "m", "--myelin-day0" }, &u));
    }
    const myelin_only = try cli.parse(a, &.{ "m", "--myelin" }, &u);
    try t.expect(myelin_only.myelin and !myelin_only.allow_myelin_install);
    const allow_install = try cli.parse(a, &.{ "m", "--myelin", "--allow-myelin-install" }, &u);
    try t.expect(allow_install.myelin and allow_install.allow_myelin_install);
    const day0 = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{ "m", "--myelin-day0" }, &u));
    try t.expect(day0.myelin_day0 and !day0.myelin);
    const cache = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{ "m", "--myelin-cache-dir", "/tmp/myelin" }, &u));
    try t.expect(!cache.myelin and std.mem.eql(u8, cache.myelin_cache_dir.?, "/tmp/myelin")); // a cache folder alone turns nothing on
}

test "myelin server: exact only: no split-K flag, and an install names no split-K or tolerance" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var u: cli.Usage = .{};
    try t.expectError(error.Usage, cli.parse(arena.allocator(), &.{ "m", "--myelin-sk" }, &u));
    try t.expect(cli.find("--myelin-sk") == null and cli.find("--myelin") != null);
    try t.expect(!@hasField(api.Open, "myelin_sk"));
    inline for (.{ "allow_sk", "sk_override" }) |field| try t.expect(!@hasField(api.MyelinInstallSpec, field));
}

test "serve CLI: --no-pull opts out of automatic Hugging Face pulls and defaults off" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const plain = try cli.parse(a, &.{"Org/Model"}, &u);
    try t.expect(!plain.no_pull);
    const opt_out = try cli.parse(a, &.{ "Org/Model", "--no-pull" }, &u);
    try t.expect(opt_out.no_pull);
    try t.expectError(error.Usage, cli.parse(a, &.{ "Org/Model", "--no-pull=1" }, &u));
    try t.expect(cli.find("--no-pull") != null);
}
