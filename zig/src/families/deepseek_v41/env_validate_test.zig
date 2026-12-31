//! Refusal text and canonical/legacy forms for every setting validated before DeepSeek startup.
const std = @import("std");
const e = @import("sys").environment;
const env_validate = @import("env_validate.zig");
const t = std.testing;

const Fixture = struct {
    name: []const u8 = "",
    raw: ?[]const u8 = null,
    canonical: ?[]const u8 = null,
    pub fn get(f: Fixture, key: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, key, "TENSORFOLD_TOOL_GRAMMAR")) return f.canonical;
        return if (std.mem.eql(u8, key, f.name)) f.raw else null;
    }
};

const Group = enum { switches, integers, reals, structured };

fn group(r: e.Rule) Group {
    if (r.kind == .flag or r.kind == .toggle) return .switches;
    if (e.isReal(r.kind)) return .reals;
    return if (r.kind == .word or r.kind == .range or r.kind == .pair or r.kind == .word_set or r.kind == .path or r.only.len > 0) .structured else .integers;
}

fn check(name: []const u8, raw: []const u8, valid: bool) !void {
    if (std.mem.eql(u8, name, "TF_EXPERIMENTAL")) {
        if (valid) _ = try e.parse(name, raw) else try t.expectError(error.InvalidEnvironment, e.parse(name, raw));
        return;
    }
    const fx: Fixture = .{ .name = name, .raw = raw };
    const why = try env_validate.refusal(t.allocator, fx);
    defer if (why) |w| t.allocator.free(w);
    if (valid) {
        try env_validate.check(fx);
        return t.expect(why == null);
    }
    try t.expectError(error.InvalidEnvironment, env_validate.check(fx));
    try t.expect(std.mem.startsWith(u8, why.?, name));
    if (e.rule(name).kind != .path) {
        const escaped = try std.fmt.allocPrint(t.allocator, "{f}", .{std.zig.fmtString(raw)});
        defer t.allocator.free(escaped);
        try t.expect(std.mem.indexOf(u8, why.?, escaped) != null);
    } else if (std.mem.trim(u8, raw, " \t\r\n").len != 0) try t.expect(std.mem.indexOf(u8, why.?, raw) == null);
    try t.expect(std.mem.endsWith(u8, why.?, e.rule(name).forms));
}

test "DeepSeek strict env: the shared table holds every runtime setting in its family scope" {
    var counts: [4]usize = @splat(0);
    for (e.rules) |r| if (r.scope == .dsv41) {
        try t.expect(std.mem.startsWith(u8, r.name, "TF_DSV41_") or std.mem.eql(u8, r.name, "TF_DS_NON_BOS_GUARD") or std.mem.eql(u8, r.name, "TF_EXPERIMENTAL") or std.mem.eql(u8, r.name, "TF_TP_KERNEL_IMAGE") or std.mem.eql(u8, r.name, "TF_SESSIONS_DISK_URING"));
        counts[@backingInt(group(r))] += 1;
    };
    try t.expectEqual([4]usize{ 103, 52, 35, 56 }, counts);
    try t.expectEqual(e.Kind.path, e.rule("TF_DSV41_LAYER_HASH").kind);
}

test "DeepSeek strict env: unset and each rule's permitted blank settings read as the caller's default" {
    for (e.rules) |r| if (r.scope == .dsv41) for ([_]?[]const u8{ null, "", " ", "\t", " \t\r\n" }) |raw| {
        if (raw) |v| {
            const valid_blank = r.blank_default and (!r.empty_default_only or v.len == 0);
            try check(r.name, v, valid_blank);
            if (!valid_blank) continue;
        }
        switch (group(r)) {
            .switches => for ([_]bool{ false, true }) |d| try t.expectEqual(d, try e.value(bool, r.name, raw, d)),
            .reals => try t.expectEqual(@as(f64, 2), try e.value(f64, r.name, raw, 2)),
            else => if (r.kind == .range) try t.expect(try e.range(r.name, raw) == null) else if (r.kind == .pair) try t.expect(try e.pair(r.name, raw) == null) else if (r.kind == .path) try t.expect(try e.path(r.name, raw) == null) else try t.expectEqual(@as(u64, 2), try e.value(u64, r.name, raw, 2)),
        }
    };
}

test "DeepSeek strict env: profiling rows preserve legacy whitespace-only refusals" {
    for ([_][]const u8{ "\t", "\r", "\n", " \t " }) |raw| try t.expectError(error.InvalidCharacter, env_validate.profilingRows(raw));
    for ([_][]const u8{ "", " ", "   " }) |raw| try t.expect((try env_validate.profilingRows(raw)) == null);
    const rows = (try env_validate.profilingRows("1 4 8")) orelse return error.TestUnexpectedResult;
    try t.expectEqualSlices(u8, "1 4 8", rows);
}

test "DeepSeek strict env: the trace path keeps text and refuses controls by name without echoing it" {
    const name = "TF_DSV41_LAYER_HASH";
    for ([_][]const u8{ "relative/layer-hashes", " nan ", "mistyped value" }) |raw| {
        try check(name, raw, true);
        try t.expectEqualStrings(raw, (try e.path(name, raw)).?);
    }
    for ([_][]const u8{ "private\npath", "private\x00path", "private\x1bpath", "private\x7fpath" }) |raw| {
        try check(name, raw, false);
        try t.expectError(error.InvalidEnvironment, e.path(name, raw));
    }
}

test "DeepSeek strict env: every switch refuses garbage and keeps 0, 1 and its existing word forms" {
    for (e.rules) |r| if (r.scope == .dsv41 and group(r) == .switches) {
        try t.expect(!try e.value(bool, r.name, "0", true));
        try t.expect(try e.value(bool, r.name, "1", false));
        for ([_][]const u8{ "bad", "2", "00", "0 trailing", "truee", "-1" }) |raw| try check(r.name, raw, false);
        for ([_][]const u8{ "true", "on", "yes", "TRUE", "On", "YES" }) |raw| {
            const on = r.kind == .toggle and (r.yes_word or !std.ascii.eqlIgnoreCase(raw, "yes"));
            try check(r.name, raw, on);
            if (on) try t.expect(try e.value(bool, r.name, raw, false));
        }
        for ([_][]const u8{ "false", "off", "no", "FALSE", "Off", "NO" }) |raw| {
            const off = r.kind == .toggle and (r.no_word or !std.ascii.eqlIgnoreCase(raw, "no"));
            try check(r.name, raw, off);
            if (off) try t.expect(!try e.value(bool, r.name, raw, true));
        }
    };
}

test "DeepSeek strict env: the word forms belong to exactly the switches that read words on main" {
    const words = [_][]const u8{ "MHC_DEFER", "COEF_LATE", "LOOKUP", "LOOKUP_PLAN", "CODE_ACCEPT", "DRAFT_SKIP", "SAMPLED_CAL", "HYBRID_SPARK", "C1_CONCAVE_COPY", "COPY_LOGISTIC", "HYBRID_CONTAINS", "SPEC_DRAFT", "SPEC_NUCLEUS", "DRAFT_TEMP_ADAPT" };
    var toggles: usize = 0;
    for (e.rules) |r| if (r.scope == .dsv41 and r.kind == .toggle) {
        toggles += 1;
    };
    try t.expectEqual(words.len, toggles);
    for (words) |suffix| {
        var buf: [64]u8 = undefined;
        try t.expectEqual(e.Kind.toggle, e.rule(try std.fmt.bufPrint(&buf, "TF_DSV41_{s}", .{suffix})).kind);
    }
}

test "DeepSeek strict env: every numeric refusal is named, not defaulted or clamped" {
    for (e.rules) |r| if (r.scope == .dsv41) switch (group(r)) {
        .integers => {
            var buf: [32]u8 = undefined;
            try check(r.name, try std.fmt.bufPrint(&buf, "{d}", .{@max(r.min, 1)}), true);
            for ([_][]const u8{ "nan", "inf", "-1", "1.5", "1x", "18446744073709551616", " bad " }) |raw| try check(r.name, raw, false);
        },
        .reals => {
            try check(r.name, "1", true);
            for ([_][]const u8{ "nan", "-nan", "inf", "-inf", "1e999", "text", " bad " }) |raw| try check(r.name, raw, false);
        },
        else => {},
    };
    try check("TF_DSV41_ENGRAM_READERS", "32", true);
    try check("TF_DSV41_ENGRAM_READERS", "33", false);
    try check("TF_DSV41_GEN_STREAMS", "0", false);
    try check("TF_DSV41_FLOOR_HARD_GIB", "0", false);
    try check("TF_DSV41_PF_WS_FLOOR_GIB", "0", true);
    try check("TF_DSV41_GRAPH_COST_MIB", "0", true);
    try check("TF_DSV41_GRAPH_FLOOR_GIB", "3.25", true);
    try check("TF_DSV41_PREFILL_SHARE", "1.1", false);
    try check("TF_DSV41_EXPERT_TOPP", "-0.5", true);
    try check("TF_DSV41_DRAFT_TEMP_SCALE", "0", true);
    try check("TF_DSV41_DRAFT_TEMP_SCALE", "0.7", true);
    try check("TF_DSV41_DRAFT_TEMP_SCALE", "-0.1", false);
    try check("TF_DSV41_DRAFT_TEMP_ADAPT", "1", true);
    try check("TF_DSV41_DRAFT_TEMP_ADAPT", "0", true);
    try check("TF_DSV41_DRAFT_TEMP_ADAPT", "2", false);
    for ([_][]const u8{ "0", "false", "off", "1", "true", "on", "auto", "2", "always", "plain" }) |raw| try check("TF_DSV41_DRAFT_AUTOSKIP", raw, true);
    for ([_][]const u8{ "", "3", "yes", "auto " }) |raw| try check("TF_DSV41_DRAFT_AUTOSKIP", raw, false);
    try check("TF_DSV41_FORESPARK", "1", true);
    try check("TF_DSV41_FORESPARK", "0", true);
    try check("TF_DSV41_FORESPARK", "2", false);
}

test "DeepSeek strict env: layer ranges, row buckets and image modes refuse ignored tails" {
    for ([_][]const u8{ "0-0", "0-24", "1-2" }) |raw| try check("TF_DSV41_LAYERS", raw, true);
    for ([_][]const u8{ "0", "0-1-tail", "0--1", "2-1", "a-b" }) |raw| try check("TF_DSV41_LAYERS", raw, false);
    for ([_][]const u8{ "1", "2", "3", "4", "5", "6", "7", "8", "12", "16", "24", "32", "48", "64" }) |raw| try check("TF_DSV41_ROWS_CAP", raw, true);
    for ([_][]const u8{ "0", "9", "11", "17", "25", "49", "65", "bad" }) |raw| try check("TF_DSV41_ROWS_CAP", raw, false);
    for ([_][]const u8{ "native", " native ", "0" }) |raw| try check("TF_DSV41_IMAGES", raw, true);
    for ([_][]const u8{ "nativee", "1" }) |raw| try check("TF_DSV41_IMAGES", raw, false);
}

test "DeepSeek strict env: the row-cap list is exactly the batch's buckets" {
    const only = e.rule("TF_DSV41_ROWS_CAP").only;
    for (1..65) |n| {
        const rows: u32 = @intCast(n);
        try t.expectEqual(@import("rowtab.zig").bucketRows(rows, 64) == rows, std.mem.indexOfScalar(u64, only, n) != null);
    }
}

test "DeepSeek strict env: the canonical tool grammar masks its legacy alias" {
    const fx: Fixture = .{ .name = "TF_DSV41_TOOL_GRAMMAR", .raw = "garbage", .canonical = "0" };
    try e.checkScope(.dsv41, fx);
    try t.expect(try e.refusal(t.allocator, fx, .{ .dsv41 = true }) == null);
    try t.expectError(error.InvalidEnvironment, e.checkScope(.dsv41, Fixture{ .name = fx.name, .raw = fx.raw }));
}

test "DeepSeek strict env: copy-drafter lookup-off refusal names TF_DSV41_COPY_DRAFTER and TF_DSV41_LOOKUP" {
    const Pair = struct {
        lookup: []const u8,
        pub fn get(p: @This(), key: []const u8) ?[]const u8 {
            if (std.mem.eql(u8, key, "TF_DSV41_COPY_DRAFTER")) return "1";
            if (std.mem.eql(u8, key, "TF_DSV41_LOOKUP")) return p.lookup;
            return null;
        }
    };
    for ([_][]const u8{ "0", "off", "false", "", " " }) |off| {
        const pair: Pair = .{ .lookup = off };
        try t.expectError(error.InvalidEnvironment, env_validate.check(pair));
        const why = (try env_validate.refusal(t.allocator, pair)).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_DSV41_COPY_DRAFTER") != null);
        try t.expect(std.mem.indexOf(u8, why, "TF_DSV41_LOOKUP") != null);
    }
    try env_validate.check(Pair{ .lookup = "1" });
    try t.expect(try env_validate.refusal(t.allocator, Pair{ .lookup = "1" }) == null);
}

test "DeepSeek strict env: the split registry admits lane allocation once and defaults it off" {
    const name = "TF_DSV41_LANE_ALLOC";
    var matches: usize = 0;
    for (e.rules) |r| if (std.mem.eql(u8, name, r.name)) {
        matches += 1;
    };
    try t.expectEqual(@as(usize, 1), matches);
    try t.expect(!(try e.value(bool, name, null, false)));
    try t.expect(!(try e.value(bool, name, "0", false)));
    try t.expect(try e.value(bool, name, "1", false));
    try check(name, "2", false);
}

test "DeepSeek strict env: exact-empty readers reject nonempty whitespace but retain their defaults" {
    for ([_][:0]const u8{ "TF_DSV41_LOOKUP_MIN", "TF_DSV41_MAX_ROWS", "TF_DSV41_SESSION_DISK_GIB", "TF_DSV41_SESSION_DISK_MIN", "TF_DSV41_SESSION_RAM_MIB" }) |name| {
        try t.expectEqual(@as(?u64, null), try e.parse(name, null));
        try check(name, "", true);
        for ([_][]const u8{ " ", "\t", " \t\r\n" }) |raw| try check(name, raw, false);
    }
}

test "DeepSeek strict env: ForeSpark refuses blanks, word aliases and padding by name" {
    for ([_][]const u8{ "", " ", "\t", "\r", "\n", " \t\r\n", "on", "off", "true", "false", "YES", "no", "2", "-1", "00", "maybe", " 0 ", "1\n" }) |raw|
        try check("TF_DSV41_FORESPARK", raw, false);
}

test "DeepSeek strict env: opening an Engram directory rejects a present blank cache count only" {
    try t.expectEqual(@as(u32, 65536), try env_validate.engramCache(null));
    try t.expectEqual(@as(u32, 4096), try env_validate.engramCache("4096"));
    for ([_][]const u8{ "", " ", "\t", " \t\r\n" }) |raw| try t.expectError(error.InvalidEnvironment, env_validate.engramCache(raw));
    // Without ENGRAM_DIR the cache reader is not called and the shared startup blank default remains unchanged.
    try t.expectEqual(@as(?u64, null), try e.parse("TF_DSV41_ENGRAM_CACHE", ""));
}

test "DeepSeek strict env: TF_DSV41_DENSE_MXFP4 and TF_DSV41_HEAD_FP8 are opt-in default-off and refuse invalid text" {
    try t.expectEqual(@as(?u64, null), try e.parse("TF_DSV41_DENSE_MXFP4", null));
    try t.expectEqual(@as(u8, 0), try e.value(u8, "TF_DSV41_DENSE_MXFP4", null, 0));
    for ([_]struct { raw: []const u8, want: u64 }{
        .{ .raw = "0", .want = 0 },      .{ .raw = "false", .want = 0 }, .{ .raw = "off", .want = 0 },
        .{ .raw = "shared", .want = 1 }, .{ .raw = "attn", .want = 2 },  .{ .raw = "1", .want = 3 },
        .{ .raw = "true", .want = 3 },   .{ .raw = "on", .want = 3 },    .{ .raw = "all", .want = 3 },
        .{ .raw = "ultra", .want = 4 },
    }) |c| {
        try check("TF_DSV41_DENSE_MXFP4", c.raw, true);
        try t.expectEqual(c.want, (try e.parse("TF_DSV41_DENSE_MXFP4", c.raw)).?);
    }
    for ([_][]const u8{ "", " ", "\t", "2", "mxfp4", "ALL", "all ", "bad" }) |raw|
        try check("TF_DSV41_DENSE_MXFP4", raw, false);

    try t.expectEqual(@as(?u64, null), try e.parse("TF_DSV41_HEAD_FP8", null));
    try t.expectEqual(@as(u8, 0), try e.value(u8, "TF_DSV41_HEAD_FP8", null, 0));
    for ([_]struct { raw: []const u8, want: u64 }{
        .{ .raw = "0", .want = 0 },    .{ .raw = "false", .want = 0 }, .{ .raw = "off", .want = 0 },
        .{ .raw = "bf16", .want = 0 }, .{ .raw = "1", .want = 1 },     .{ .raw = "true", .want = 1 },
        .{ .raw = "on", .want = 1 },   .{ .raw = "fp8", .want = 1 },   .{ .raw = "mxfp4", .want = 2 },
        .{ .raw = "fp4", .want = 2 },  .{ .raw = "4", .want = 2 },
    }) |c| {
        try check("TF_DSV41_HEAD_FP8", c.raw, true);
        try t.expectEqual(c.want, (try e.parse("TF_DSV41_HEAD_FP8", c.raw)).?);
    }
    for ([_][]const u8{ "", " ", "\t", "2", "8", "FP8", "mxfp4 ", "bad" }) |raw|
        try check("TF_DSV41_HEAD_FP8", raw, false);
}

test "DeepSeek strict env: prepared-only is opt-in and its selector accepts a complete hexadecimal key" {
    try t.expect(!try e.value(bool, "TF_DSV41_PREPARED_ONLY", null, false));
    try t.expect(!try e.value(bool, "TF_DSV41_PREPARED_ONLY", "0", false));
    try check("TF_DSV41_PREPARED_ONLY", "1", true);
    try check("TF_DSV41_PREPARED_ONLY", "2", false);
    try check("TF_DSV41_PREPARED_KEY", "00000000000000000000000000000000aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", true);
}

test "DeepSeek strict env: TF_DSV41_CUDA_FUSE_DEC is opt-in default-off and refuses invalid text" {
    try t.expectEqual(@as(?u64, null), try e.parse("TF_DSV41_CUDA_FUSE_DEC", null));
    try t.expectEqual(false, try e.value(bool, "TF_DSV41_CUDA_FUSE_DEC", null, false));
    try check("TF_DSV41_CUDA_FUSE_DEC", "0", true);
    try check("TF_DSV41_CUDA_FUSE_DEC", "1", true);
    for ([_][]const u8{ "", " ", "\t", "2", "true", "on", "bad" }) |raw|
        try check("TF_DSV41_CUDA_FUSE_DEC", raw, false);
}

test "DeepSeek strict env: TF_DSV41_HEAD_K4 is opt-in default-off and refuses invalid text" {
    try t.expectEqual(@as(?u64, null), try e.parse("TF_DSV41_HEAD_K4", null));
    try t.expectEqual(false, try e.value(bool, "TF_DSV41_HEAD_K4", null, false));
    try check("TF_DSV41_HEAD_K4", "0", true);
    try check("TF_DSV41_HEAD_K4", "1", true);
    for ([_][]const u8{ "", " ", "\t", "2", "true", "on", "bad" }) |raw|
        try check("TF_DSV41_HEAD_K4", raw, false);
}

test "DeepSeek strict env: TF_DSV41_DRAFT_FULL_MARKOV is opt-in default-off and refuses invalid text" {
    try t.expectEqual(@as(?u64, null), try e.parse("TF_DSV41_DRAFT_FULL_MARKOV", null));
    try t.expectEqual(false, try e.value(bool, "TF_DSV41_DRAFT_FULL_MARKOV", null, false));
    try check("TF_DSV41_DRAFT_FULL_MARKOV", "0", true);
    try check("TF_DSV41_DRAFT_FULL_MARKOV", "1", true);
    for ([_][]const u8{ "", " ", "\t", "2", "true", "on", "bad" }) |raw|
        try check("TF_DSV41_DRAFT_FULL_MARKOV", raw, false);
}
