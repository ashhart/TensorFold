//! Myelin's server side: every switch off by default, Day-0 only on its own flag, install only for an admin key.
const std = @import("std");
const builtin = @import("builtin");
const cli = @import("cli.zig");
const api = @import("engine_api");
const t = std.testing;

test "myelin server: zero-chore opt-outs (--no-myelin, --no-myelin-day0) and mutual-exclusion gates" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const plain = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{"m"}, &u));
    try t.expect(!plain.myelin and !plain.myelin_off and !plain.myelin_day0 and !plain.myelin_no_day0);
    try t.expect(plain.myelin_cache_dir == null and !plain.myelin_no_cache);
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return t.expectError(error.Usage, cli.parse(a, &.{ "m", "--myelin-day0" }, &u));
    const day0 = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{ "m", "--myelin-day0" }, &u));
    try t.expect(day0.myelin_day0 and !day0.myelin and !day0.myelin_off and !day0.myelin_no_day0);
    const opt_out = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{ "m", "--no-myelin", "--no-myelin-day0" }, &u));
    try t.expect(opt_out.myelin_off and opt_out.myelin_no_day0 and !opt_out.myelin and !opt_out.myelin_day0);
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--myelin", "--no-myelin" }, &u));
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--myelin-day0", "--no-myelin-day0" }, &u));
    const cache = try cli.request(a, "d", "gemma2", try cli.parse(a, &.{ "m", "--myelin-cache-dir", "/tmp/myelin" }, &u));
    try t.expect(!cache.myelin and std.mem.eql(u8, cache.myelin_cache_dir.?, "/tmp/myelin"));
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

test "myelin server: --confidential refuses --myelin/--myelin-cache-dir and suppresses Day-0 tuning and disk cache" {
    const confidential = @import("confidential.zig");
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};

    const with_myelin = try cli.parse(a, &.{ "m", "--confidential", "--myelin" }, &u);
    try t.expectEqualStrings("--myelin", confidential.kept(with_myelin).?);
    const with_cache = try cli.parse(a, &.{ "m", "--confidential", "--myelin-cache-dir", "/tmp/myelin" }, &u);
    try t.expectEqualStrings("--myelin-cache-dir", confidential.kept(with_cache).?);

    const conf_only = try cli.parse(a, &.{ "m", "--confidential" }, &u);
    try t.expectEqual(@as(?[]const u8, null), confidential.kept(conf_only));
    const open = try cli.request(a, "d", "deepseek_v42", conf_only);
    try t.expect(!open.myelin);
    try t.expect(open.myelin_off);
    try t.expect(open.myelin_no_cache);
    try t.expectEqual(@as(?[]const u8, null), open.myelin_cache_dir);
}
