//! Execution witness parts: what each one binds, the startup refusal and the flags outside the first path.
const std = @import("std");
const cli = @import("cli.zig");
const witness = @import("witness.zig");
const parts = @import("witness_parts.zig");
const fixture = @import("witness_fixture.zig");
const ByteText = @import("embedding_protocol_test.zig").ByteText;
const t = std.testing;

fn parse(a: std.mem.Allocator, argv: []const []const u8) !cli.Args {
    var u: cli.Usage = .{};
    return cli.parse(a, argv, &u) catch |e| {
        std.debug.print("{s}\n", .{u.message});
        return e;
    };
}

test "execution witness: the flag is off by default and needs a key or the owner-only Unix socket" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const off = try parse(a, &.{"m"});
    try t.expect(!off.execution_witness);
    try t.expectEqual(@as(?[]const u8, null), witness.refusal(off, false));
    const on = try parse(a, &.{ "m", "--execution-witness" });
    try t.expect(on.execution_witness);
    try t.expect(std.mem.indexOf(u8, witness.refusal(on, false).?, "--unix-socket") != null);
    try t.expectEqual(@as(?[]const u8, null), witness.refusal(on, true));
    try t.expect(!witness.keysNamed(a, on, "") and !witness.keysNamed(a, on, " , "));
    try t.expect(witness.keysNamed(a, on, "sk-env") and witness.keysNamed(a, try parse(a, &.{ "m", "--api-key", "sk-flag" }), ""));
    try t.expect(witness.keysNamed(a, try parse(a, &.{ "m", "--api-key-file", "/tmp/keys" }), ""));
    if (@import("builtin").os.tag != .windows) {
        const socket = try parse(a, &.{ "m", "--execution-witness", "--unix-socket", "/tmp/tf.sock" });
        try t.expectEqual(@as(?[]const u8, null), witness.refusal(socket, false));
    }
}

test "execution witness: each flag outside the first path names itself, and the plain serve has none" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqual(@as(?[]const u8, null), witness.excluded(try parse(a, &.{ "m", "--execution-witness" })));
    const cases = [_]struct { flag: []const u8, argv: []const []const u8 }{
        .{ .flag = "--slide", .argv = &.{"--slide"} },
        .{ .flag = "--learn-conversations", .argv = &.{"--learn-conversations"} },
        .{ .flag = "--learn-conversations", .argv = &.{ "--prompt-cache-disk", "/tmp/kept" } },
        .{ .flag = "--learn", .argv = &.{"--learn"} },
        .{ .flag = "--learn", .argv = &.{ "--learn-dir", "/tmp/kept" } },
        .{ .flag = "--compact-at", .argv = &.{ "--compact-at", "auto" } },
        .{ .flag = "--compact-memory", .argv = &.{ "--compact-memory", "/tmp/notes" } },
        .{ .flag = "--cortheon", .argv = &.{"--cortheon"} },
        .{ .flag = "--recall", .argv = &.{"--recall"} },
        .{ .flag = "--drafter", .argv = &.{ "--drafter", "/tmp/drafter" } },
        .{ .flag = "--record", .argv = &.{ "--record", "/tmp/rows" } },
        .{ .flag = "--vision", .argv = &.{"--vision"} },
        .{ .flag = "--kv-cache", .argv = &.{ "--kv-cache", "fp8" } },
        .{ .flag = "--prompt-precision", .argv = &.{ "--prompt-precision", "int8" } },
        .{ .flag = "--variant", .argv = &.{ "--variant", "k2" } },
    };
    for (cases) |c| {
        const argv = try std.mem.concat(a, []const u8, &.{ &.{ "m", "--execution-witness" }, c.argv });
        try t.expectEqualStrings(c.flag, witness.excluded(try parse(a, argv)).?);
    }
    // the build-gated flags: set as their parsers set them
    for ([_]struct { []const u8, cli.Args }{ .{ "--spill-gib", .{ .spill_gib = 1 } }, .{ "--mtp-drafts", .{ .mtp_drafts = 2 } }, .{ "--speed-up", .{ .speed_up = "a" } }, .{ "--rope-yarn", .{ .rope_yarn = 4 } } }) |c|
        try t.expectEqualStrings(c[0], witness.excluded(c[1]).?);
    try t.expectEqualStrings("--embedding-residency", witness.excluded(.{ .embedding_residency = .host }).?);
    try t.expectEqual(@as(?[]const u8, null), witness.excluded(.{ .mtp_drafts = 0, .spill_gib = 0 }));
    const drafted = try parse(a, &.{ "m", "--execution-witness", "--drafter", "/tmp/drafter" });
    try t.expectEqualStrings("--drafter", witness.excludedFor(drafted, false).?);
    try t.expectEqual(@as(?[]const u8, null), witness.excludedFor(drafted, true));
    const drafted_mtp: cli.Args = .{ .drafter = "/tmp/drafter", .mtp_drafts = 2 };
    try t.expectEqualStrings("--mtp-drafts", witness.excludedFor(drafted_mtp, true).?);
    const drafted_glp: cli.Args = .{ .drafter = "/tmp/drafter", .glp = .{ .path = "v.glp" } };
    const drafted_slide = try parse(a, &.{ "m", "--execution-witness", "--drafter", "/tmp/drafter", "--slide" });
    try t.expectEqualStrings("--slide", witness.excludedFor(drafted_slide, true).?);
    try t.expectEqualStrings("--glp", witness.excludedFor(drafted_glp, true).?);
}

test "execution witness: --variant reaches the engine request for qwen3_5; unset is null" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for ([_][]const u8{ "k2", "k3", "k4" }) |v| {
        const args = try parse(arena.allocator(), &.{ "m", "--variant", v });
        try t.expectEqualStrings(v, (try cli.request(arena.allocator(), "d", "qwen3_5", args)).variant.?);
    }
    try t.expectEqual(@as(?[]const u8, null), (try cli.request(arena.allocator(), "d", "qwen3_5", try parse(arena.allocator(), &.{"m"}))).variant);
}

test "execution witness: a changed template or tokenizer file changes the text part, a change after loading is unknown" {
    var c = try fixture.Checkpoint.init();
    defer c.deinit();
    const io = t.io;
    const first = try parts.Text.stamp(t.allocator, io, c.path, null);
    defer first.deinit();
    const base = try first.digest(io, null);
    try t.expectEqualSlices(u8, &base, &try first.digest(io, null));
    try c.rewrite("chat_template.jinja", "{{ messages }}!");
    try t.expectError(error.FilesChanged, first.digest(io, null)); // the bytes loaded are not the bytes now on disk
    const template = try parts.Text.stamp(t.allocator, io, c.path, null);
    defer template.deinit();
    const changed = try template.digest(io, null);
    try t.expect(!std.mem.eql(u8, &base, &changed));
    try c.rewrite("tokenizer.json", "{\"model\":{\"vocab\":{\"b\":0}}}");
    const tokenizer = try parts.Text.stamp(t.allocator, io, c.path, null);
    defer tokenizer.deinit();
    try t.expect(!std.mem.eql(u8, &changed, &try tokenizer.digest(io, null)));
    // a file that appears after the load (an absent sidecar) is a change too
    try c.write("special_tokens_map.json", "{}");
    try t.expectError(error.FilesChanged, tokenizer.digest(io, null));
    // --chat-template's file counts under its flag
    try c.write("override.jinja", "{{ other }}");
    const override_path = try std.fs.path.join(t.allocator, &.{ c.path, "override.jinja" });
    defer t.allocator.free(override_path);
    const overridden = try parts.Text.stamp(t.allocator, io, c.path, override_path);
    defer overridden.deinit();
    const with_override = try overridden.digest(io, null);
    try c.rewrite("override.jinja", "{{ another }}");
    const again = try parts.Text.stamp(t.allocator, io, c.path, override_path);
    defer again.deinit();
    try t.expect(!std.mem.eql(u8, &with_override, &try again.digest(io, null)));
}

test "execution witness: the binary part is the open file's SHA-256, and a rewrite after opening is unknown" {
    var c = try fixture.Checkpoint.init();
    defer c.deinit();
    const io = t.io;
    try c.write("bin", "first build");
    try c.write("other", "second build");
    const bin = try std.fs.path.join(t.allocator, &.{ c.path, "bin" });
    defer t.allocator.free(bin);
    const other = try std.fs.path.join(t.allocator, &.{ c.path, "other" });
    defer t.allocator.free(other);
    const running = try parts.Binary.openPath(io, bin);
    defer running.close(io);
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("first build", &want, .{});
    try t.expectEqualSlices(u8, &want, &try running.digest(io, null));
    var stopped: parts.Stop = .init(true);
    try t.expectError(error.Stopped, running.digest(io, &stopped)); // a shutdown ends the hash at its next block
    try t.expectError(error.Stopped, textDigest(io, c.path, &stopped));
    const second = try parts.Binary.openPath(io, other);
    defer second.close(io);
    try t.expect(!std.mem.eql(u8, &want, &try second.digest(io, null)));
    // an in-place rewrite of the open file is not the code that started
    try c.rewrite("other", "patched build");
    try t.expectError(error.FilesChanged, second.digest(io, null));
    // a path replaced by rename never reads as the new file: the open inode's bytes, or unknown if unlinking stamps it
    try c.write("next", "next build");
    try c.tmp.dir.rename("next", c.tmp.dir, "bin", io);
    if (running.digest(io, null)) |got| try t.expectEqualSlices(u8, &want, &got) else |e| try t.expectEqual(error.FilesChanged, e);
    const self = try parts.Binary.openRunning(t.allocator, io);
    defer self.close(io);
    _ = try self.digest(io, null);
}

test "execution witness: preparation follows the serving defaults, environment the settings but not secrets" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = ByteText.model();
    const base: @import("server.zig").Config = .{ .served_name = "m", .model_ids = &.{"m"} };
    const first = try parts.preparation(a, base, text);
    try t.expectEqualSlices(u8, &first, &try parts.preparation(a, base, text));
    var low = base;
    low.thinking_budget_low = 256;
    var medium = base;
    medium.thinking_budget_medium = 256;
    const low_digest = try parts.preparation(a, low, text);
    const medium_digest = try parts.preparation(a, medium, text);
    try t.expect(!std.mem.eql(u8, &first, &low_digest) and !std.mem.eql(u8, &first, &medium_digest));
    try t.expect(!std.mem.eql(u8, &low_digest, &medium_digest));
    var longer = base;
    longer.default_max_tokens = 8192;
    try t.expect(!std.mem.eql(u8, &first, &try parts.preparation(a, longer, text)));
    var salted = base;
    salted.seed_salt = 1;
    try t.expect(!std.mem.eql(u8, &first, &try parts.preparation(a, salted, text)));
    var renamed = base;
    renamed.served_name = "another-name";
    try t.expectEqualSlices(u8, &first, &try parts.preparation(a, renamed, text));
    var confidential = base;
    confidential.confidential = true;
    try t.expect(!std.mem.eql(u8, &first, &try parts.preparation(a, confidential, text)));
    // DeepSeek's start-up flags bind each its own value, and the same value under another flag differs
    var assets = base;
    assets.dsv41_assets = "/srv/dsv41";
    const with_assets = try parts.preparation(a, assets, text);
    try t.expect(!std.mem.eql(u8, &first, &with_assets));
    var moved = base;
    moved.dsv41_assets = "/srv/other";
    try t.expect(!std.mem.eql(u8, &with_assets, &try parts.preparation(a, moved, text)));
    var engram = base;
    engram.dsv41_engram_dir = "/srv/dsv41";
    try t.expect(!std.mem.eql(u8, &with_assets, &try parts.preparation(a, engram, text)));
    var opted = base;
    opted.experimental = "deepseek";
    try t.expect(!std.mem.eql(u8, &first, &try parts.preparation(a, opted, text)));
    var env: std.process.Environ.Map = .init(a);
    try env.put("PATH", "/bin");
    try env.put("TF_QWEN_KV_PAGES", "1");
    try env.put("TENSORFOLD_API_KEY", "secret-one");
    const settings = try parts.environment(a, &env);
    try env.put("PATH", "/usr/bin");
    try env.put("TENSORFOLD_API_KEY", "secret-two");
    try env.put("BRAVE_SEARCH_API_KEY", "other");
    try env.put("TENSORFOLD_BENCHMARK_TOKEN", "upload");
    try env.put("TF_RUNTIME_SIGNING_KEY", "feed");
    try env.put("TF_STAGE_SECRET_FILE", "/run/stage");
    try env.put("TENSORFOLD_TOOL_ID_KEY_FILE", "/run/tool");
    try t.expectEqualSlices(u8, &settings, &try parts.environment(a, &env));
    try env.put("TF_QWEN_KV_PAGES", "0");
    try t.expect(!std.mem.eql(u8, &settings, &try parts.environment(a, &env)));
    try env.put("TF_QWEN_KV_PAGES", "1");
    try env.put("TENSORFOLD_PREFILL_TOKENS", "512");
    try t.expect(!std.mem.eql(u8, &settings, &try parts.environment(a, &env)));
    _ = env.orderedRemove("TENSORFOLD_PREFILL_TOKENS");
    try t.expectEqualSlices(u8, &settings, &try parts.environment(a, &env));
    try env.put("TF_SLIDE_POCKET_KEY", "reply");
    try t.expect(!std.mem.eql(u8, &settings, &try parts.environment(a, &env)));
}

test "execution witness: content is restart-stable, the witness binds instance and epoch, and each part moves both" {
    const engine: @import("engine_api").execution_witness.Known = .{ .path = "test/fake", .digest = @splat(1) };
    const server: [witness.components.len - 1][32]u8 = .{ @splat(2), @splat(3), @splat(4), @splat(5) };
    const a = witness.compose(@splat(9), 1, engine, server);
    const restarted = witness.compose(@splat(8), 1, engine, server);
    try t.expectEqualSlices(u8, &a.content, &restarted.content);
    try t.expect(!std.mem.eql(u8, &a.witness, &restarted.witness));
    try t.expect(!std.mem.eql(u8, &a.witness, &witness.compose(@splat(9), 2, engine, server).witness));
    for (0..witness.components.len) |i| {
        var e = engine;
        var s = server;
        if (i == 0) e.digest[0] ^= 1 else s[i - 1][0] ^= 1;
        const moved = witness.compose(@splat(9), 1, e, s);
        try t.expect(!std.mem.eql(u8, &a.content, &moved.content));
        try t.expect(!std.mem.eql(u8, &a.witness, &moved.witness));
    }
    var other = engine;
    other.path = "test/other";
    try t.expect(!std.mem.eql(u8, &a.content, &witness.compose(@splat(9), 1, other, server).content));
}

test "execution witness: the snapshot names --confidential only when it is on, known or unknown" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const engine: @import("engine_api").execution_witness.Known = .{ .path = "test/fake", .digest = @splat(1) };
    const known = witness.compose(@splat(9), 1, engine, .{ @splat(2), @splat(3), @splat(4), @splat(5) });
    for ([_]bool{ false, true }) |on| {
        const shown = [_]witness.Snapshot{
            .{ .instance = @splat(9), .epoch = 1, .confidential = on, .result = .{ .known = known } },
            .{ .instance = @splat(9), .epoch = 1, .confidential = on, .result = .{ .unknown = .{ .reason = .pending } } },
            .{ .instance = @splat(9), .epoch = 1, .confidential = on, .keep_seconds = 60, .result = .{ .unknown = .{ .reason = .pending } } },
        };
        const wants = [_][]const u8{ "\"confidential\":true", "\"confidential\":true", "\"confidential\":{\"keep_seconds\":60}" };
        for (shown, wants) |snap, want| try t.expectEqual(on, std.mem.indexOf(u8, try witness.render(a, snap), want) != null);
    }
}

fn textDigest(io: std.Io, dir: []const u8, stop: *const parts.Stop) ![32]u8 {
    const text = try parts.Text.stamp(t.allocator, io, dir, null);
    defer text.deinit();
    return text.digest(io, stop);
}

test "spill age storage flags: the default is accepted and an explicit override names the age flag" {
    for ([_]f64{ 0, 0.5, 1, 8 }) |days| {
        const flag = witness.excluded(.{ .spill_max_age_days = days }) orelse return error.TestExpectedEqual;
        try std.testing.expectEqualStrings("--spill-max-age", flag);
    }
    try std.testing.expectEqual(@as(?[]const u8, null), witness.excluded(.{}));
    try std.testing.expectEqual(@as(?[]const u8, null), witness.excluded(.{ .spill_max_age_days = 7 }));
}
