//! GLM's TF_GLM_* rows: each reader's name is a glm row; blank, 0 and 1 keep their meaning and other text is refused.
const std = @import("std");
const sys = @import("sys");
const e = sys.environment;
const env = sys.env;
const t = std.testing;

/// The names GLM's CUDA readers pass to the shared parser, and the default each reader keeps.
const Name = struct { name: [:0]const u8, default: bool = false };
const switches = [_]Name{
    .{ .name = "TF_GLM_KEEP_SEQS" },
    .{ .name = "TF_GLM_STARTUP_WARMUP" },
    .{ .name = "TF_GLM_KEPT_SLOT", .default = true },
    .{ .name = "TF_GLM_HOST_CACHE" },
    .{ .name = "TF_GLM_VISION_HOST" },
    .{ .name = "TF_GLM_VISION_FUSED" },
    .{ .name = "TF_GLM_PROF" },
    .{ .name = "TF_GLM_LINK_WAIT" },
    .{ .name = "TF_GLM_METAL_EARLY_DRAFT" },
    .{ .name = "TF_GLM_COPY_SHARE" },
    .{ .name = "TF_GLM_PREFILL_OVERLAP" },
    .{ .name = "TF_GLM_PDL", .default = true },
    .{ .name = "TF_GLM_PROMPT_STEPS", .default = true },
    .{ .name = "TF_GLM_PROMPT_MANY" },
    .{ .name = "TF_GLM_MULTI_FILL", .default = true },
    .{ .name = "TF_GLM_SHARED", .default = true },
    .{ .name = "TF_GLM_DSEL", .default = true },
    .{ .name = "TF_GLM_GRAPHS" },
    .{ .name = "TF_GLM_INDEX_SHARE", .default = true },
    .{ .name = "TF_GLM_INDEX_NAN" },
    .{ .name = "TF_GLM_DSCORES", .default = true },
    .{ .name = "TF_GLM_GATHER_POST", .default = true },
    .{ .name = "TF_GLM_SHARED_EXPERT", .default = true },
    .{ .name = "TF_GLM_MOE_DIRECT" },
    .{ .name = "TF_GLM_DFLASH2_ONE_SYNC" },
    .{ .name = "TF_GLM_WIDE_EXPERT_TILE" },
    .{ .name = "TF_GLM_PRICED_WINDOWS" },
    .{ .name = "TF_GLM_MTP_CHAIN" },
    .{ .name = "TF_GLM_DSA_COLUMNS" },
    .{ .name = "TF_GLM_EMBED_FILE", .default = true },
    .{ .name = "TF_GLM_KV_RANKS" },
    .{ .name = "TF_GLM_TFQ3_GROUPED_MOE" },
};
const counts = [_][:0]const u8{ "TF_GLM_DFLASH2_LOG", "TF_GLM_DFLASH_MAX_CTX", "TF_GLM_OVN_MLA_FUSEMERGE" };
const reals = [_][:0]const u8{"TF_GLM_DRAFT_CONFIDENCE"};
/// The drafter's opt-in knobs: a weight from 0, a signed weight, a temperature above 0 and a table of chain cuts.
const draft_knobs = [_][:0]const u8{ "TF_GLM_DRAFT_NOISE", "TF_GLM_DRAFT_EDGE", "TF_GLM_DRAFT_BETA", "TF_GLM_DRAFT_CUTS" };
/// The rank variables, aliases of --rank and --tp (fabric/mesh/launch.zig reads them).
const ranks = [_][:0]const u8{ "TF_GLM_RANK", "TF_GLM_WORLD" };
/// The window GLM may serve past config.json's: GLM's raisedCeiling reads it at the open, after these rows' check.
const windows = [_][:0]const u8{"TF_GLM_CONTEXT_CEILING"};
const words = [_][:0]const u8{"TF_GLM_EXPERT_FORM"};
const added = [_][:0]const u8{ "TF_GLM_INDEX_CUDA", "TF_GLM_INDEX_SPLIT", "TF_GLM_KV_HOST_GIB", "TF_GLM_PREFILL_TRACE" };
/// The per-rank KV split switch (its own word list, beside the expert form).
const splits = [_][:0]const u8{"TF_GLM_KV_SPLIT"};

/// The row by name without `rule`, so a missing row fails an assertion instead of panicking.
fn row(name: []const u8) !e.Rule {
    for (e.rules) |r| if (std.mem.eql(u8, r.name, name)) return r;
    std.debug.print("{s} has no row in platform/environment.zig\n", .{name});
    return error.TestUnexpectedResult;
}

const Fixture = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(f: Fixture, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, f.name)) f.raw else null;
    }
};

fn check(name: []const u8, raw: []const u8, valid: bool) !void {
    const fx: Fixture = .{ .name = name, .raw = raw };
    const why = try e.refusal(t.allocator, fx, .{ .glm = true });
    defer if (why) |w| t.allocator.free(w);
    // a non-GLM CUDA start checks the cuda scope only, so a GLM typo never stops it
    try t.expect(try e.refusal(t.allocator, fx, .{ .cuda = true, .dsv41 = true }) == null);
    if (valid) {
        try e.checkScope(.glm, fx);
        return t.expect(why == null);
    }
    try t.expectError(error.InvalidEnvironment, e.checkScope(.glm, fx));
    try t.expect(std.mem.startsWith(u8, why.?, name));
    if (std.mem.indexOfAny(u8, raw, "\t\r\n") == null) try t.expect(std.mem.indexOf(u8, why.?, raw) != null);
    try t.expect(std.mem.endsWith(u8, why.?, (try row(name)).forms));
}

test "GLM strict env: every GLM reader's name is a glm row, and the glm scope holds nothing else" {
    for (switches) |s| try t.expectEqual(e.Kind.flag, (try row(s.name)).kind);
    for (counts) |name| try t.expectEqual(e.Kind.u64, (try row(name)).kind);
    for (reals) |name| try t.expectEqual(e.Kind.real, (try row(name)).kind);
    for ([_]e.Kind{ .real, .signed_real, .positive_real, .pairs }, draft_knobs) |kind, name| try t.expectEqual(kind, (try row(name)).kind);
    for (windows) |name| try t.expectEqual(e.Kind.u64, (try row(name)).kind);
    for (words) |name| try t.expectEqual(e.Kind.word, (try row(name)).kind);
    for (added) |name| try t.expect((try row(name)).kind != .flag);
    for (ranks) |name| try t.expectEqual(e.Kind.u32, (try row(name)).kind);
    for (splits) |name| try t.expectEqual(e.Kind.word, (try row(name)).kind);
    var n: usize = 0;
    for (e.rules) |r| if (r.scope == .glm) {
        try t.expect(std.mem.startsWith(u8, r.name, "TF_GLM_"));
        n += 1;
    };
    try t.expectEqual(switches.len + counts.len + reals.len + draft_knobs.len + windows.len + words.len + splits.len + added.len + ranks.len, n);
}
test "GLM strict env: INDEX_SPLIT accepts the 32K local-indexer opt-in and refuses malformed positions" {
    const name = "TF_GLM_INDEX_SPLIT";
    try t.expectEqual(e.Kind.u32, (try row(name)).kind);
    for ([_]?[]const u8{ null, "", " \t\r\n" }) |raw| {
        try t.expectEqual(@as(?u32, null), try e.value(?u32, name, raw, null));
        if (raw) |v| try check(name, v, true);
    }
    for ([_][]const u8{ "0", "2048", "32768", "4294967295" }) |raw| {
        try t.expectEqual(@as(?u32, try std.fmt.parseInt(u32, raw, 10)), try e.value(?u32, name, raw, null));
        try check(name, raw, true);
    }
    for ([_][]const u8{ "64k", "-1", "4294967296", " 2048", "2048 " }) |raw| try check(name, raw, false);
}

test "GLM strict env: the expert form takes classic or factored, leaves blank to the race, and refuses the rest by name" {
    for ([_]?[]const u8{ null, "", " ", " \t\r\n" }) |raw| {
        try t.expectEqual(@as(?u64, null), try e.value(?u64, words[0], raw, null));
        if (raw) |v| try check(words[0], v, true);
    }
    try t.expectEqual(@as(?u64, 0), try e.value(?u64, words[0], "classic", null));
    try t.expectEqual(@as(?u64, 1), try e.value(?u64, words[0], "factored", null));
    for ([_][]const u8{ "Classic", "FACTORED", "0", "1", "race", "auto", " classic", "factored " }) |raw| try check(words[0], raw, false);
}

test "GLM strict env: switches keep unset, blank, 0 and 1, and refuse words and padded digits by name" {
    for (switches) |s| {
        _ = try row(s.name);
        for ([_]?[]const u8{ null, "", " ", " \t\r\n" }) |raw| {
            try t.expectEqual(s.default, try e.value(bool, s.name, raw, s.default));
            if (raw) |v| try check(s.name, v, true);
        }
        try t.expect(!try e.value(bool, s.name, "0", true));
        try t.expect(try e.value(bool, s.name, "1", false));
        for ([_][]const u8{ "yes", "true", "on", "off", "2", "01", "-1", " 1", "1 ", "0\t", "bad" }) |raw| try check(s.name, raw, false);
    }
}

test "GLM strict env: the DFlash2 log takes a whole count, as its old parseInt did, and refuses the rest by name" {
    for (counts) |name| {
        _ = try row(name);
        try t.expectEqual(@as(u64, 0), try e.value(u64, name, null, 0));
        try t.expectEqual(@as(u64, 0), try e.value(u64, name, " ", 0));
        try t.expectEqual(@as(u64, 4), try e.value(u64, name, "+4", 0));
        try t.expectEqual(@as(u64, std.math.maxInt(u64)), try e.value(u64, name, "18446744073709551615", 0));
        for ([_][]const u8{ "0", "16" }) |raw| try check(name, raw, true);
        for ([_][]const u8{ "all", "-1", "1.5", " 4", "0x10", "18446744073709551616" }) |raw| try check(name, raw, false);
    }
}

test "GLM strict env: the actual readers and the open's check keep defaults, 0 and 1, and refuse a typo" {
    const Case = struct { name: [:0]const u8, read: *const fn () anyerror!bool };
    const cases = [_]Case{
        .{ .name = "TF_GLM_HOST_CACHE", .read = @import("cuda_snapshot_pages.zig").onHost },
        .{ .name = "TF_GLM_VISION_HOST", .read = @import("cuda_vision_weights.zig").onHost },
        .{ .name = "TF_GLM_VISION_FUSED", .read = @import("cuda_vision_attn.zig").wanted },
        .{ .name = "TF_GLM_PROF", .read = @import("cuda_prof.zig").Prof.wanted },
        .{ .name = "TF_GLM_WIDE_EXPERT_TILE", .read = @import("cuda_experts.zig").wideExpertTile },
        .{ .name = "TF_GLM_PRICED_WINDOWS", .read = @import("cuda_lane_costs.zig").pricedWindows },
    };
    const startup = @import("cuda_env.zig").startup;
    for (cases) |c| {
        _ = try row(c.name);
        _ = env.unsetenv(c.name);
        defer _ = env.unsetenv(c.name);
        try t.expect(!try c.read());
        _ = env.setenv(c.name, "0", 1);
        try t.expect(!try c.read());
        _ = env.setenv(c.name, "1", 1);
        try t.expect(try c.read());
        try startup();
        _ = env.setenv(c.name, "\t", 1);
        try t.expect(!try c.read());
        try startup();
        _ = env.setenv(c.name, "yes", 1);
        try t.expectError(error.InvalidEnvironment, c.read());
        try t.expectError(error.InvalidEnvironment, startup());
    }
    // the open's refusal reaches the server in GLM's words, not as a failed kernel load
    try t.expect(@import("cuda_native.zig").explain(null, error.InvalidEnvironment) != null);
}

test "GLM strict env: the DFlash2 cut is a finite chance from 0 to 1, read as a float by the actual reader" {
    for (reals) |name| {
        _ = try row(name);
        try t.expectEqual(@as(f64, 0.7), try e.value(f64, name, null, 0.7));
        try t.expectEqual(@as(f64, 0.7), try e.value(f64, name, " \t", 0.7));
        for ([_][]const u8{ "0", "0.25", "0.7", "1", "1e-3" }) |raw| {
            try t.expectEqual(try std.fmt.parseFloat(f64, raw), try e.value(f64, name, raw, 0.7));
            try check(name, raw, true);
        }
        for ([_][]const u8{ "nan", "-nan", "inf", "-inf", "1e999", "-0.1", "-1", "1.01", "2", "text", " 0.5", "0.5 " }) |raw| try check(name, raw, false);
    }
    const confidence = @import("dflash.zig").confidence;
    _ = env.unsetenv("TF_GLM_DRAFT_CONFIDENCE");
    defer _ = env.unsetenv("TF_GLM_DRAFT_CONFIDENCE");
    try t.expectEqual(@as(f64, 0.7), try confidence());
    _ = env.setenv("TF_GLM_DRAFT_CONFIDENCE", "0.5", 1);
    try t.expectEqual(@as(f64, 0.5), try confidence());
    _ = env.setenv("TF_GLM_DRAFT_CONFIDENCE", "1.5", 1);
    try t.expectError(error.InvalidEnvironment, confidence());
    try t.expectError(error.InvalidEnvironment, @import("cuda_env.zig").startup());
}

test "GLM strict env: the draft knobs take their accepted forms, refuse the rest by name, and keep their defaults unset" {
    const dd = @import("dflash_draw.zig");
    // NOISE: a finite weight of at least 0 (no cap); EDGE: any finite number; BETA: finite above 0
    for ([_][]const u8{ "0", "1", "0.5", "2.5", "1e300" }) |raw| try check("TF_GLM_DRAFT_NOISE", raw, true);
    for ([_][]const u8{ "-0.1", "-1", "nan", "inf", "-inf", "1e999", "text", " 1", "1 " }) |raw| try check("TF_GLM_DRAFT_NOISE", raw, false);
    for ([_][]const u8{ "0", "1", "0.6", "-0.6", "-3", "1e300" }) |raw| try check("TF_GLM_DRAFT_EDGE", raw, true);
    for ([_][]const u8{ "nan", "inf", "-inf", "1e999", "text" }) |raw| try check("TF_GLM_DRAFT_EDGE", raw, false);
    for ([_][]const u8{ "2", "0.5", "1e-9", "1e300" }) |raw| try check("TF_GLM_DRAFT_BETA", raw, true);
    for ([_][]const u8{ "0", "-0", "-1", "nan", "inf", "1e999", "text" }) |raw| try check("TF_GLM_DRAFT_BETA", raw, false);
    // CUTS: the text's shape at startup (colons, 16 pairs at most, no blank), the pairs when the drafter loads
    for ([_][]const u8{ "1:0.3", "1:0.3,4:0.5", " 1 : 0.3 , 4 : 0.5 ", "1:0", "2:1", "1:2", "0:0.3", "1:0.3,1:0.4", "a:b" }) |raw| try check("TF_GLM_DRAFT_CUTS", raw, true);
    for ([_][]const u8{ "", " ", "1", "1:", ":0.3", "1:0.3,", ",1:0.3", "1:0.3:0.4", "1-0.3", "1:0.3\n", "1:0.3,2:0.4,3:0.5,4:0.5,5:0.5,6:0.5,7:0.5,8:0.5,9:0.5,10:0.5,11:0.5,12:0.5,13:0.5,14:0.5,15:0.5,16:0.5,17:0.5" }) |raw| try check("TF_GLM_DRAFT_CUTS", raw, false);
    // the reader: unset or blank keeps main's defaults; the loader refuses a pair the shape check let through
    const unset = try dd.Knobs.parse(null, null, null, null);
    try t.expectEqual(@as(f64, 0), unset.noise);
    try t.expectEqual(@as(f64, 1), unset.edge);
    try t.expectEqual(@as(?f64, null), unset.beta);
    try t.expectEqual(@as(usize, 0), unset.n_cuts);
    const blank = try dd.Knobs.parse(" ", " ", " ", null);
    try t.expectEqual(@as(f64, 0), blank.noise);
    try t.expectEqual(@as(?f64, null), blank.beta);
    for ([_][]const u8{ "0:0.3", "1:2", "1:0.3,1:0.4", "a:b", "1:nan" }) |raw| try t.expectError(error.InvalidEnvironment, dd.Knobs.parse(null, null, null, raw));
    // the process's own text through the open's check, on every rank
    for (draft_knobs) |name| _ = env.unsetenv(name);
    defer for (draft_knobs) |name| {
        _ = env.unsetenv(name);
    };
    try @import("cuda_env.zig").startup();
    _ = env.setenv("TF_GLM_DRAFT_CUTS", "1:0.3", 1);
    try @import("cuda_env.zig").startup();
    _ = env.setenv("TF_GLM_DRAFT_CUTS", "1", 1);
    try t.expectError(error.InvalidEnvironment, @import("cuda_env.zig").startup());
    _ = env.setenv("TF_GLM_DRAFT_CUTS", " ", 1); // blank, not empty: Windows removes a variable set to ""
    try t.expectError(error.InvalidEnvironment, @import("cuda_env.zig").startup());
    _ = env.unsetenv("TF_GLM_DRAFT_CUTS");
    _ = env.setenv("TF_GLM_DRAFT_BETA", "0", 1);
    try t.expectError(error.InvalidEnvironment, @import("cuda_env.zig").startup());
}

test "GLM strict env: the context ceiling is a whole token count from 1 to 2147483616; unset or blank keeps config.json's" {
    for (windows) |name| {
        _ = try row(name);
        for ([_]?[]const u8{ null, "", " \t" }) |raw| {
            try t.expectEqual(@as(?u64, null), try e.value(?u64, name, raw, null));
            if (raw) |v| try check(name, v, true);
        }
        for ([_][]const u8{ "1", "2097152", "2147483616" }) |raw| {
            try t.expectEqual(@as(?u64, try std.fmt.parseInt(u64, raw, 10)), try e.value(?u64, name, raw, null));
            try check(name, raw, true);
        }
        for ([_][]const u8{ "0", "2147483617", "+2097152", " 2097152", "2097152 ", "2M", "0x200000", "2097152.0" }) |raw| try check(name, raw, false);
    }
}

test "GLM strict env: the open's check refuses a malformed ceiling before ranks, NCCL or weights" {
    const startup = @import("cuda_env.zig").startup;
    const name = "TF_GLM_CONTEXT_CEILING";
    _ = try row(name);
    _ = env.unsetenv(name);
    defer _ = env.unsetenv(name);
    try startup();
    _ = env.setenv(name, "2097152", 1);
    try startup();
    _ = env.setenv(name, "2M", 1);
    try t.expectError(error.InvalidEnvironment, startup());
}

test "TF_GLM_CONTEXT_CEILING's largest window is the last whose slots, verify rows included, keep i32 positions" {
    const capacity = @import("cuda_native.zig").capacity;
    const most = e.rule(@import("cuda_env.zig").ceiling_switch).max;
    try t.expect(capacity(@intCast(most)) <= @as(usize, std.math.maxInt(i32)) + 1);
    try t.expect(capacity(@intCast(most + 1)) > @as(usize, std.math.maxInt(i32)) + 1);
}
test "GLM strict env: TF_GLM_KV_SPLIT takes 0, off, 1 or on at GLM's open, and refuses the rest by name" {
    for (splits) |name| {
        for ([_][]const u8{ "0", "off", "1", "on" }) |raw| try check(name, raw, true);
        for ([_][]const u8{ "ON", "true", "yes", "2", " 1", "on " }) |raw| try check(name, raw, false);
    }
}

test "GLM strict env: TF_GLM_COPY_SHARE=1 widens TF_GLM_COPIES=1's copies and is refused without them" {
    const cp = @import("cuda_copy_policy.zig");
    for ([_]bool{ false, true }) |drafts| {
        for ([_]?[]const u8{ null, "", " ", "0" }) |raw| for ([_]bool{ false, true }) |asked| {
            try t.expectEqual(cp.Policy{ .copies = asked and drafts }, try cp.policy(drafts, asked, raw));
        };
        try t.expectEqual(cp.Policy{ .copies = drafts, .share = drafts }, try cp.policy(drafts, true, "1"));
        try t.expectError(error.GlmCopyShareWithoutCopies, cp.policy(drafts, false, "1"));
        for ([_][]const u8{ "2", "yes", " 1" }) |raw| try t.expectError(error.InvalidEnvironment, cp.policy(drafts, true, raw));
    }
    _ = env.unsetenv("TF_GLM_COPIES");
    _ = env.setenv(cp.share_switch, "1", 1);
    defer _ = env.unsetenv(cp.share_switch);
    try t.expectError(error.GlmCopyShareWithoutCopies, cp.read(true));
    _ = env.setenv("TF_GLM_COPIES", "1", 1);
    defer _ = env.unsetenv("TF_GLM_COPIES");
    try t.expectEqual(cp.Policy{ .copies = true, .share = true }, try cp.read(true));
    try t.expectEqual(cp.Policy{}, try cp.read(false));
    // the open's refusal reaches the server in GLM's words
    try t.expect(@import("cuda_native.zig").explain(null, error.GlmCopyShareWithoutCopies) != null);
}
